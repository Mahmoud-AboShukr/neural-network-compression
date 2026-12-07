"""Resumable training and top-1/top-5 evaluation."""
from __future__ import annotations

import math
import random
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .checkpoints import restore_model, model_payload, load_model
from .distillation import kd_loss
from .pruning import mask_snapshot, check_masks, prune_to
from .utils import seed_all, torch_save, write_json


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    loss, n, top1, top5 = 0., 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        z = model(x)
        loss += F.cross_entropy(z, y, reduction="sum").item()
        n += len(y)
        predictions = z.topk(5, dim=1).indices
        top1 += (predictions[:, 0] == y).sum().item()
        top5 += (predictions == y[:, None]).any(dim=1).sum().item()
    return dict(loss=loss / n, top1=100 * top1 / n, top5=100 * top5 / n)


def lr_for_epoch(epoch, epochs, base, warmup=0):
    if epoch < warmup:
        return base * (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, epochs - warmup - 1)
    return base * .5 * (1 + math.cos(math.pi * progress))


def optimizer_parameters(model):
    # Pruning re-registers weight as weight_orig, which changes module traversal
    # order (notably Linear's weight/bias). Canonical names keep momentum attached
    # to the same tensors when resuming an initially dense iterative-pruning run.
    def canonical(item):
        name, _ = item
        return name.removesuffix("_orig")
    return [p for _, p in sorted(model.named_parameters(), key=canonical)]


def fit(model, data, cfg, directory, spec, epochs, base_lr, teacher=None, iterative_target=None, warmup=0):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    device = cfg.torch_device
    start_epoch, history, best, elapsed = 0, [], -math.inf, 0.
    peak_training = 0
    last_path = directory / "last.pt"
    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        model = restore_model(saved)
        start_epoch, history, best = saved["epoch"] + 1, saved["history"], saved["best"]
        elapsed, peak_training = saved["elapsed_seconds"], saved.get("peak_training_bytes", 0)
    model.to(device)
    optimizer = torch.optim.SGD(optimizer_parameters(model), lr=base_lr, momentum=.9, weight_decay=5e-4)
    if last_path.exists():
        optimizer.load_state_dict(saved["optimizer"])
    if teacher is not None:
        teacher.to(device).eval().requires_grad_(False)
        teacher_bn = {n: b.detach().clone() for n, b in teacher.named_buffers()}
    previous_masks = mask_snapshot(model)
    per_round = epochs // 5 if iterative_target is not None else None
    for epoch in range(start_epoch, epochs):
        # Epoch reseeding makes data order, random augmentation and resume reproducible.
        seed_all(cfg.seed + epoch)
        if iterative_target is not None and epoch % per_round == 0:
            k = epoch // per_round + 1
            cumulative = 1 - (1 - iterative_target) ** (k / 5)
            prune_to(model, cumulative)
            check_masks(model, previous_masks, unchanged=False)
            previous_masks = mask_snapshot(model)
            immediate = evaluate(model, data.loader(), device)
            history.append(dict(event="prune", epoch=epoch, target=cumulative, val_top1=immediate["top1"]))
        lr = lr_for_epoch(epoch, epochs, base_lr, warmup)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if device.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        model.train()
        total_loss, total_correct, n = 0., 0, 0
        for x, y in data.loader(train=True, epoch=epoch, seed=cfg.seed):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            z = model(x)
            if teacher is None:
                loss = F.cross_entropy(z, y)
            else:
                with torch.no_grad():
                    zt = teacher(x)
                loss = kd_loss(z, zt, y, spec.get("T", 4.), spec.get("alpha", .5))
            loss.backward()
            optimizer.step()
            check_masks(model, previous_masks)
            total_loss += loss.item() * len(y)
            total_correct += (z.argmax(1) == y).sum().item()
            n += len(y)
        validation = evaluate(model, data.loader(), device)
        if teacher is not None:
            assert all(p.grad is None for p in teacher.parameters())
            assert all(torch.equal(b, teacher_bn[name]) for name, b in teacher.named_buffers())
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_training = max(peak_training, torch.cuda.max_memory_allocated())
        elapsed += time.perf_counter() - started
        history.append(dict(event="epoch", epoch=epoch + 1, lr=lr, train_loss=total_loss / n,
                            train_top1=100 * total_correct / n, val_loss=validation["loss"],
                            val_top1=validation["top1"], val_top5=validation["top5"]))
        # Iterative best checkpoint must have the FINAL target mask, not an earlier, denser mask.
        selectable = iterative_target is None or epoch >= 4 * per_round
        improved = selectable and validation["top1"] > best
        if improved:
            best = validation["top1"]
        payload = dict(**model_payload(model), epoch=epoch, optimizer=optimizer.state_dict(),
                       best=best, history=history, config=asdict(cfg), spec=spec,
                       split_id=data.split_id, elapsed_seconds=elapsed, peak_training_bytes=peak_training,
                       rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state()))
        if improved:
            torch_save(directory / "best.pt", payload)
        # Commit last only after best, so an interruption cannot claim a best score
        # whose checkpoint has not yet been written.
        torch_save(last_path, payload)
        write_json(directory / "history.json", history)
        print(f"{directory.name} seed={cfg.seed} epoch={epoch+1}/{epochs} val={validation['top1']:.2f} lr={lr:.5f}", flush=True)
    if teacher is not None:
        teacher.cpu()
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return load_model(directory / "best.pt"), dict(training_seconds=elapsed,
        training_gpu_hours=elapsed / 3600 if device.type == "cuda" else None,
        peak_training_bytes=peak_training)
