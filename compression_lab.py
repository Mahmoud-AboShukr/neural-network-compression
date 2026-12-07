"""Reproducible CIFAR-100 compression experiments. See compression_lab.ipynb.

Only locally generated checkpoints are loaded (weights_only=False for optimizer/RNG).
Smoke runs use synthetic data and separate output paths; never report them as results.
"""
# %% Imports and reproducibility
from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import io
import json
import math
import os
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import prune
from torch.utils.data import DataLoader, Subset, TensorDataset
import torchvision
from torchvision import datasets, transforms


@dataclass
class Config:
    mode: str = "full"
    output: str = "runs"
    batch_size: int = 64  # Reported deviation from suggested 128 for a 4-GB GPU.
    workers: int = 0  # Reliable on Windows/Jupyter; deterministic augmentation.
    dense_epochs: int = 200
    recovery_epochs: int = 40
    warmup_epochs: int = 5
    seed: int = 11
    device: str = "auto"

    def __post_init__(self):
        if self.mode not in {"full", "smoke"}:
            raise ValueError("mode must be full or smoke")
        if self.mode == "smoke" and Path(self.output).name != "smoke_runs":
            raise ValueError("Synthetic smoke runs must go in smoke_runs")
        if self.recovery_epochs % 5:
            raise ValueError("Recovery epochs must divide into five pruning rounds")
        if self.batch_size < 1 or self.workers != 0:
            raise ValueError("Use batch_size >= 1 and workers=0 for exact epoch resume")

    @property
    def root(self):
        return Path(self.output)

    @property
    def torch_device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else torch.device(self.device)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def environment(cfg):
    cfg.root.mkdir(parents=True, exist_ok=True)
    try:
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        driver = "unavailable"
    info = dict(python=platform.python_version(), platform=platform.platform(),
                torch=torch.__version__, torchvision=torchvision.__version__,
                numpy=np.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu_driver=driver,
                device=str(cfg.torch_device), precision="FP32", execution="eager",
                deterministic_algorithms="warn_only", config=asdict(cfg))
    # Training seeds/output paths are NOT hardware differences.
    hardware = {k: v for k, v in info.items() if k != "config"}
    identity = hashlib.sha256(json.dumps(hardware, sort_keys=True).encode()).hexdigest()[:16]
    info["hardware_id"] = identity
    write_json(cfg.root / f"environment-{identity}.json", info)
    frozen = subprocess.check_output([os.sys.executable, "-m", "pip", "freeze"], text=True)
    (cfg.root / "environment-lock.txt").write_text(frozen, encoding="utf-8")
    return info


# %% CIFAR-100: fixed stratified split and training-only normalization
class Data:
    def __init__(self, cfg, download=True):
        self.cfg = cfg
        if cfg.mode == "smoke":
            g = torch.Generator().manual_seed(42)
            self.train = TensorDataset(torch.randn(16, 3, 32, 32, generator=g), torch.arange(16) % 100)
            self.val = TensorDataset(torch.randn(8, 3, 32, 32, generator=g), torch.arange(8) % 100)
            self.classes = [str(i) for i in range(100)]
            self.split_id = "SYNTHETIC-NOT-CIFAR100"
            return
        raw = datasets.CIFAR100("data", train=True, download=download)
        self.classes = raw.classes
        labels = np.asarray(raw.targets)
        rng = np.random.default_rng(42)
        train_idx, val_idx = [], []
        for c in range(100):
            ids = rng.permutation(np.flatnonzero(labels == c))
            train_idx.extend(ids[:450].tolist())
            val_idx.extend(ids[450:].tolist())
        self.train_idx, self.val_idx = np.sort(train_idx), np.sort(val_idx)
        assert len(set(train_idx) & set(val_idx)) == 0
        assert (len(train_idx), len(val_idx)) == (45000, 5000)
        self.split_id = hashlib.sha256(self.train_idx.tobytes() + self.val_idx.tobytes()).hexdigest()
        # Float64 accumulated moments, without allocating a float64 copy of all images.
        sums, squares, n = np.zeros(3), np.zeros(3), 0
        for ids in np.array_split(self.train_idx, 100):
            x = raw.data[ids].astype(np.float64) / 255.0
            sums += x.sum((0, 1, 2))
            squares += np.square(x).sum((0, 1, 2))
            n += x.shape[0] * 32 * 32
        mean = sums / n
        std = np.sqrt(squares / n - mean ** 2)
        self.normalize = transforms.Normalize(mean.tolist(), std.tolist())
        aug = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), self.normalize])
        clean = transforms.Compose([transforms.ToTensor(), self.normalize])
        self.train = Subset(datasets.CIFAR100("data", train=True, transform=aug), self.train_idx.tolist())
        self.val = Subset(datasets.CIFAR100("data", train=True, transform=clean), self.val_idx.tolist())
        cfg.root.mkdir(parents=True, exist_ok=True)
        np.savez(cfg.root / "split-seed42.npz", train=self.train_idx, val=self.val_idx)
        write_json(cfg.root / "normalization.json", dict(mean=mean.tolist(), std=std.tolist(), split_id=self.split_id))

    def loader(self, train=False, epoch=0, seed=None):
        return DataLoader(self.train if train else self.val, batch_size=self.cfg.batch_size,
                          shuffle=train, num_workers=0, pin_memory=self.cfg.torch_device.type == "cuda",
                          generator=torch.Generator().manual_seed((seed or self.cfg.seed) + epoch))

    def test_loader(self):
        # Called ONLY by final_test after an immutable selection file exists.
        if self.cfg.mode == "smoke":
            raise RuntimeError("Synthetic runs cannot perform final test evaluation")
        ds = datasets.CIFAR100("data", train=False, download=True,
                              transform=transforms.Compose([transforms.ToTensor(), self.normalize]))
        return DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=0)


# %% CIFAR ResNets: explicit BasicBlocks and residual projection shortcuts
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, hidden=None):
        super().__init__()
        hidden = cout if hidden is None else hidden
        self.conv1 = nn.Conv2d(cin, hidden, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(hidden, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(h)) + self.shortcut(x))


class CIFARResNet(nn.Module):
    def __init__(self, arch="teacher", hidden_channels=None):
        super().__init__()
        self.arch = arch
        counts, width = ([3, 4, 6, 3], 64) if arch == "teacher" else ([2, 2, 2, 2], 32)
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        stages, cin, index = [], width, 0
        for stage, count in enumerate(counts):
            cout = width * 2 ** stage
            blocks = []
            for b in range(count):
                hidden = None if hidden_channels is None else hidden_channels[index]
                blocks.append(BasicBlock(cin, cout, 2 if stage and b == 0 else 1, hidden))
                cin, index = cout, index + 1
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, 100)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.fc(self.pool(self.stages(self.stem(x))).flatten(1))

    def description(self):
        return dict(arch=self.arch, hidden_channels=[b.conv1.out_channels for b in self.modules() if isinstance(b, BasicBlock)])


def eligible(model):
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def model_payload(model):
    return dict(model_description=model.description(), model_state=cpu_state(model))


def restore_model(payload):
    model = CIFARResNet(**payload["model_description"])
    state = payload["model_state"]
    for name, m in model.named_modules():
        prefix = name + "." if name else ""
        if prefix + "weight_orig" in state:
            prune.identity(m, "weight")
    model.load_state_dict(state)
    # Pruning hooks refresh on forward, but a resumed pruning round can happen BEFORE
    # a forward. Refresh now so magnitude ranking uses restored effective weights.
    for m, _ in eligible(model):
        if hasattr(m, "weight_orig"):
            m.weight = m.weight_orig * m.weight_mask
    return model


def load_model(path):
    return restore_model(torch.load(path, map_location="cpu", weights_only=False))


def export_copy(model):
    # deepcopy on pruned modules can fail because effective weights are non-leaf tensors.
    result = restore_model(model_payload(model))
    for m, name in eligible(result):
        if hasattr(m, name + "_orig"):
            prune.remove(m, name)
    return result.eval()


# %% Unstructured pruning: exact cumulative budgets and immutable masks
def prune_to(model, target):
    pairs = eligible(model)
    total = sum(getattr(m, name + "_orig", getattr(m, name)).numel() for m, name in pairs)
    already = sum(int((m.weight_mask == 0).sum()) for m, _ in pairs if hasattr(m, "weight_mask"))
    desired = round(target * total)
    if desired < already:
        raise ValueError("A pruning schedule cannot reactivate weights")
    if desired > already:
        prune.global_unstructured(pairs, pruning_method=prune.L1Unstructured, amount=desired - already)
    # Identity masks also make zero-target serialization predictable.
    for m, name in pairs:
        if not hasattr(m, "weight_mask"):
            prune.identity(m, name)
    assert sum(int((m.weight_mask == 0).sum()) for m, _ in pairs) == desired


def mask_snapshot(model):
    return {n: m.weight_mask.detach().clone() for n, m in model.named_modules() if hasattr(m, "weight_mask")}


def check_masks(model, previous, unchanged=True):
    for n, m in model.named_modules():
        if hasattr(m, "weight_mask"):
            mask = m.weight_mask
            if n in previous:
                assert torch.all(mask <= previous[n]), f"Reactivated mask in {n}"
                if unchanged:
                    assert torch.equal(mask, previous[n]), f"Changed fixed mask in {n}"
            # Compute from originals: m.weight can be stale immediately after optimizer.step().
            effective = m.weight_orig.detach() * mask
            assert torch.count_nonzero(effective[mask == 0]) == 0


def layer_sparsity(model):
    rows = []
    for n, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = m.weight_orig.detach() * m.weight_mask if hasattr(m, "weight_orig") else m.weight.detach()
            rows.append(dict(layer=n, eligible=int(w.numel()), nonzero=int(torch.count_nonzero(w)), sparsity=float((w == 0).float().mean())))
    return rows


# %% Structured pruning: physical surgery and equivalence to activation masking
def prune_channels(model, fraction):
    """Modify in place, preserving external block dimensions. Verify every block."""
    model.cpu().eval()
    for block in [m for m in model.modules() if isinstance(m, BasicBlock)]:
        conv1, bn, conv2 = block.conv1, block.bn1, block.conv2
        n_keep = max(1, conv1.out_channels - round(fraction * conv1.out_channels))
        keep = conv1.weight.detach().abs().sum((1, 2, 3)).topk(n_keep).indices.sort().values
        reference = copy.deepcopy(block).eval()
        mask = torch.zeros(conv1.out_channels, dtype=conv1.weight.dtype)
        mask[keep] = 1
        # block.relu is used twice: count calls and mask only its first output (after BN/ReLU).
        calls = [0]
        def hook(_module, _inputs, output):
            calls[0] += 1
            return output * mask[None, :, None, None] if calls[0] == 1 else output
        handle = reference.relu.register_forward_hook(hook)
        c1 = nn.Conv2d(conv1.in_channels, n_keep, conv1.kernel_size, conv1.stride, conv1.padding,
                       dilation=conv1.dilation, bias=conv1.bias is not None, device=conv1.weight.device, dtype=conv1.weight.dtype)
        c2 = nn.Conv2d(n_keep, conv2.out_channels, conv2.kernel_size, conv2.stride, conv2.padding,
                       dilation=conv2.dilation, bias=conv2.bias is not None, device=conv2.weight.device, dtype=conv2.weight.dtype)
        b1 = nn.BatchNorm2d(n_keep, eps=bn.eps, momentum=bn.momentum, affine=bn.affine,
                            track_running_stats=bn.track_running_stats, device=conv1.weight.device, dtype=conv1.weight.dtype)
        with torch.no_grad():
            c1.weight.copy_(conv1.weight[keep])
            c2.weight.copy_(conv2.weight[:, keep])
            if conv1.bias is not None:
                c1.bias.copy_(conv1.bias[keep])
            if conv2.bias is not None:
                c2.bias.copy_(conv2.bias)
            if bn.affine:
                b1.weight.copy_(bn.weight[keep]); b1.bias.copy_(bn.bias[keep])
            if bn.track_running_stats:
                b1.running_mean.copy_(bn.running_mean[keep]); b1.running_var.copy_(bn.running_var[keep])
                b1.num_batches_tracked.copy_(bn.num_batches_tracked)
        block.conv1, block.bn1, block.conv2 = c1, b1, c2
        block.eval()
        x = torch.randn(2, conv1.in_channels, 8, 8, dtype=conv1.weight.dtype)
        with torch.no_grad():
            torch.testing.assert_close(block(x), reference(x), rtol=2e-4, atol=2e-5)
        handle.remove()
    model.train()
    return model


# %% Knowledge distillation and evaluation
def kd_loss(student_logits, teacher_logits, labels, temperature=4., alpha=.5):
    if temperature <= 0 or not 0 <= alpha <= 1:
        raise ValueError("Require T > 0 and alpha in [0,1]")
    hard = F.cross_entropy(student_logits, labels)
    soft = F.kl_div(F.log_softmax(student_logits / temperature, dim=1),
                    F.softmax(teacher_logits.detach() / temperature, dim=1), reduction="batchmean")
    return (1 - alpha) * hard + alpha * temperature ** 2 * soft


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


# %% Training: epoch-level resume, best validation checkpoints, and fixed masks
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


# %% Experiment registry: the 34-run initial matrix and dependency management
def experiment_specs(T=4., alpha=.5):
    specs = [dict(id="teacher", family="dense", arch="teacher"),
             dict(id="student_ce", family="dense", arch="student"),
             dict(id="teacher_control", family="control", arch="teacher", source="teacher")]
    for s in [.3, .5, .7, .9, .95]:
        specs.append(dict(id=f"oneshot_{int(s*100)}", family="oneshot", arch="teacher", source="teacher", sparsity=s))
    for s in [.7, .9, .95]:
        specs.append(dict(id=f"iterative_{int(s*100)}", family="iterative", arch="teacher", source="teacher", sparsity=s))
    for f in [.25, .5, .75]:
        specs.append(dict(id=f"structured_{int(f*100)}", family="structured", arch="teacher", source="teacher", fraction=f))
    for t in [1, 2, 4, 8]:
        for a in [.25, .5, .75]:
            specs.append(dict(id=f"kd_T{t}_a{a:g}", family="kd", arch="student", teacher="teacher", T=t, alpha=a))
    best_id = f"kd_T{T:g}_a{alpha:g}"
    for kind, parent in [("unstructured", "oneshot_70"), ("structured", "structured_50")]:
        specs.append(dict(id=f"hybrid_{kind}", family="hybrid", arch="teacher", initial_from=parent,
                          teacher="teacher", T=T, alpha=alpha))
    for history, parent in [("ce", "student_ce"), ("kd", best_id)]:
        for kind in ["unstructured", "structured", "control"]:
            spec = dict(id=f"student_{history}_{kind}", family="student_prune", arch="student", source=parent)
            if kind == "unstructured":
                spec["sparsity"] = .7
            elif kind == "structured":
                spec["fraction"] = .5
            specs.append(spec)
    assert len(specs) == 34
    return {s["id"]: s for s in specs}


def seed_dir(cfg, run_id):
    return cfg.root / f"seed{cfg.seed}" / run_id


def chosen_kd(cfg):
    path = cfg.root / "kd-selection.json"
    if not path.exists():
        raise RuntimeError("Run the KD sweep and select_kd first")
    return json.loads(path.read_text(encoding="utf-8"))


def current_specs(cfg):
    path = cfg.root / "kd-selection.json"
    return experiment_specs(**{k: v for k, v in chosen_kd(cfg).items() if k in {"T", "alpha"}}) if path.exists() else experiment_specs()


def run_experiment(run_id, cfg, data=None):
    specs = current_specs(cfg)
    if run_id not in specs:
        raise KeyError(f"Unknown experiment {run_id}")
    spec = specs[run_id]
    if (spec["family"] == "hybrid" or spec.get("source", "").startswith("kd_")) and not (cfg.root / "kd-selection.json").exists():
        raise RuntimeError("Select KD hyperparameters before hybrid experiments")
    directory = seed_dir(cfg, run_id)
    cfg.root.mkdir(parents=True, exist_ok=True)
    if (cfg.root / "selection.json").exists() and not (directory / "done.json").exists():
        raise RuntimeError("Selection is frozen; start a new output directory for new experiments")
    manifest = dict(config=asdict(cfg), spec=spec)
    if (directory / "manifest.json").exists():
        old = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if old != manifest:
            raise RuntimeError("Configuration changed; use a different output directory")
    write_json(directory / "manifest.json", manifest)
    if (directory / "done.json").exists():
        return json.loads((directory / "done.json").read_text(encoding="utf-8"))
    data = Data(cfg) if data is None else data
    source = spec.get("source")
    initial_from = spec.get("initial_from")
    # Recursively create missing dependencies in a predictable order.
    for dependency in dict.fromkeys(x for x in [source, initial_from, spec.get("teacher")] if x):
        run_experiment(dependency, cfg, data)
    seed_all(cfg.seed)
    before_parameters = None
    if initial_from:
        model = load_model(seed_dir(cfg, initial_from) / "initial.pt")
    elif source:
        model = load_model(seed_dir(cfg, source) / "best.pt")
    else:
        model = CIFARResNet(spec["arch"])
    if "sparsity" in spec and spec["family"] != "iterative":
        prune_to(model, spec["sparsity"])
    if "fraction" in spec:
        before_parameters = sum(p.numel() for p in model.parameters())
        prune_channels(model, spec["fraction"])
        assert sum(p.numel() for p in model.parameters()) < before_parameters
        model.train()
        model(torch.randn(2, 3, 32, 32)).sum().backward()
        model.zero_grad(set_to_none=True)
        # Restore BN statistics after the forward/backward smoke check via rebuilding surgery.
        seed_all(cfg.seed)
        model = load_model(seed_dir(cfg, source) / "best.pt")
        prune_channels(model, spec["fraction"])
    if not (directory / "initial.pt").exists():
        torch_save(directory / "initial.pt", dict(**model_payload(model), spec=spec, config=asdict(cfg), split_id=data.split_id))
        immediate = evaluate(model.to(cfg.torch_device), data.loader(), cfg.torch_device)
        model.cpu()
        write_json(directory / "immediate.json", immediate)
    else:
        model = load_model(directory / "initial.pt")
    teacher = load_model(seed_dir(cfg, spec["teacher"]) / "best.pt") if spec.get("teacher") else None
    dense = spec["family"] in {"dense", "kd"}
    epochs = cfg.dense_epochs if dense else cfg.recovery_epochs
    recovered, training = fit(model, data, cfg, directory, spec, epochs,
                              .1 * cfg.batch_size / 128 if dense else .01,
                              teacher=teacher, iterative_target=spec.get("sparsity") if spec["family"] == "iterative" else None,
                              warmup=cfg.warmup_epochs if dense else 0)
    del teacher, model
    result = evaluate(recovered.to(cfg.torch_device), data.loader(), cfg.torch_device)
    recovered.cpu()
    write_json(directory / "layers.json", layer_sparsity(recovered))
    exported = export_copy(recovered)
    torch_save(directory / "export-state.pt", cpu_state(exported))
    metrics = dict(id=run_id, seed=cfg.seed, family=spec["family"], mode=cfg.mode,
                   val_top1=result["top1"], val_top5=result["top5"], val_loss=result["loss"],
                   checkpoint=str(directory / "best.pt"), checkpoint_sha256=file_hash(directory / "best.pt"),
                   config_id=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
                   split_id=data.split_id, **training)
    write_json(directory / "done.json", metrics)
    collect_results(cfg)
    return metrics


def select_kd(cfg):
    if cfg.seed != 11:
        raise ValueError("Select KD using initial seed 11 only")
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in (cfg.root / "seed11").glob("kd_*/done.json")]
    if len(rows) != 12:
        raise RuntimeError(f"Need all 12 KD configurations, found {len(rows)}")
    best = sorted(rows, key=lambda x: (-x["val_top1"], x["id"]))[0]
    spec = experiment_specs()[best["id"]]
    selection = dict(id=spec["id"], T=spec["T"], alpha=spec["alpha"], seed=11,
                     rule="highest validation top1; ties by lexicographic run id")
    path = cfg.root / "kd-selection.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != selection:
        raise RuntimeError("KD selection already frozen; use new output directory")
    write_json(path, selection)
    return selection


def run_group(group, cfg):
    data = Data(cfg)
    if group == "all":
        run_group("baselines", cfg)
        run_group("pruning", cfg)
        run_group("kd", cfg)
        select_kd(cfg)
        return run_group("hybrids", cfg)
    families = {"baselines": {"dense", "control"}, "pruning": {"oneshot", "iterative", "structured"},
                "kd": {"kd"}, "hybrids": {"hybrid", "student_prune"}}
    for spec in current_specs(cfg).values():
        if spec["family"] in families[group]:
            run_experiment(spec["id"], cfg, data)


def repeat_selected(cfg):
    best = chosen_kd(cfg)["id"]
    # Include full student-history controls as well as the required teacher recovery controls.
    ids = ["teacher", "student_ce", "teacher_control", best, "oneshot_90", "iterative_90",
           "structured_50", "oneshot_70", "hybrid_unstructured", "hybrid_structured"]
    ids += [f"student_{h}_{k}" for h in ["ce", "kd"] for k in ["unstructured", "structured", "control"]]
    for seed in [11, 22, 33]:
        local = replace(cfg, seed=seed)
        data = Data(local)
        for run_id in ids:
            run_experiment(run_id, local, data)


# %% Controlled FP32 benchmarking: dense MACs, serialization, latency and memory
@torch.inference_mode()
def count_macs(model):
    rows, handles = [], []
    def add(name):
        def hook(m, args, output):
            if isinstance(m, nn.Conv2d):
                macs = output.shape[-2] * output.shape[-1] * m.out_channels * (m.in_channels // m.groups) * math.prod(m.kernel_size)
            else:
                macs = m.in_features * m.out_features
            rows.append(dict(layer=name, shape_in=list(args[0].shape), shape_out=list(output.shape), macs=int(macs)))
        return hook
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            handles.append(module.register_forward_hook(add(name)))
    try:
        model.cpu().eval()(torch.zeros(1, 3, 32, 32))
    finally:
        for h in handles:
            h.remove()
    return sum(r["macs"] for r in rows), rows


@torch.inference_mode()
def timed_inference(model, device, batch, smoke=False):
    x = torch.randn(batch, 3, 32, 32, device=device)
    warmup, repeats = (1, 3) if smoke else (50, 200)
    for _ in range(warmup):
        model(x)
    runs = []
    for _ in range(3):
        times = []
        if device.type == "cuda":
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(repeats):
                start.record(); model(x); end.record(); end.synchronize()
                times.append(start.elapsed_time(end))
        else:
            for _ in range(repeats):
                start = time.perf_counter(); model(x)
                times.append(1000 * (time.perf_counter() - start))
        runs.append(dict(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95))))
    # Separate long loop, no per-iteration synchronization.
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    throughput = repeats * batch / (time.perf_counter() - start)
    baseline, peak = None, None
    if device.type == "cuda":
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        output = model(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        del output
    return dict(median_ms=float(np.median([r["median_ms"] for r in runs])),
                run_medians_ms=[r["median_ms"] for r in runs], run_p95_ms=[r["p95_ms"] for r in runs],
                throughput_images_s=throughput, baseline_bytes=baseline, peak_bytes=peak)


def benchmark(run_id, cfg):
    directory = seed_dir(cfg, run_id)
    if not (directory / "done.json").exists():
        raise RuntimeError("Finish training before benchmarking")
    if (directory / "benchmark.json").exists():
        return json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
    env = environment(cfg)
    model = export_copy(load_model(directory / "best.pt"))
    p = sum(v.numel() for v in model.parameters())
    pnz = sum(int(torch.count_nonzero(v)) for v in model.parameters())
    layers = layer_sparsity(model)
    eligible_count = sum(r["eligible"] for r in layers)
    eligible_nz = sum(r["nonzero"] for r in layers)
    macs, mac_layers = count_macs(model)
    write_json(directory / "mac-layers.json", mac_layers)
    # Identical basename/format/precision for every serialized state dictionary.
    torch_save(directory / "export-state.pt", cpu_state(model))
    metrics = dict(parameters=p, nonzero_parameters=pnz, eligible_sparsity=1 - eligible_nz / eligible_count,
                   total_sparsity=1 - pnz / p, dense_macs=macs,
                   serialized_bytes=(directory / "export-state.pt").stat().st_size,
                   hardware_id=env["hardware_id"], precision="FP32", execution="eager",
                   timing_protocol="smoke" if cfg.mode == "smoke" else "50 warmup, 200 repeats, 3 timing runs",
                   mac_convention="1 multiply-accumulate = 1 MAC; conv/linear only; no BN/ReLU/pooling")
    device = cfg.torch_device
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        if torch.cuda.memory_allocated() > 0:
            raise RuntimeError("Other GPU tensors remain. Restart kernel and benchmark separately.")
    model.to(device).eval()
    try:
        for batch in [1, 128]:
            try:
                metrics[f"batch{batch}"] = timed_inference(model, device, batch, cfg.mode == "smoke")
            except torch.cuda.OutOfMemoryError:
                metrics[f"batch{batch}"] = dict(error="CUDA out of memory; no timing claimed")
                torch.cuda.empty_cache()
    finally:
        model.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_json(directory / "benchmark.json", metrics)
    collect_results(cfg)
    return metrics


def benchmark_all(cfg):
    for path in sorted(cfg.root.glob("seed*/*/done.json")):
        seed = int(path.parent.parent.name.removeprefix("seed"))
        benchmark(path.parent.name, replace(cfg, seed=seed))


def collect_results(cfg):
    rows = []
    for path in sorted(cfg.root.glob("seed*/*/done.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        bp = path.parent / "benchmark.json"
        if bp.exists():
            bm = json.loads(bp.read_text(encoding="utf-8"))
            row.update({k: v for k, v in bm.items() if not isinstance(v, dict)})
            for batch in [1, 128]:
                for k, v in bm.get(f"batch{batch}", {}).items():
                    row[f"b{batch}_{k}"] = json.dumps(v) if isinstance(v, list) else v
        for k, v in row.copy().items():
            if isinstance(v, (list, dict)):
                row[k] = json.dumps(v)
        rows.append(row)
    if rows:
        columns = sorted(set().union(*(r.keys() for r in rows)))
        with open(cfg.root / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader(); writer.writerows(rows)
    return rows


# %% Selection freeze, final test evaluation, uncertainty and Pareto analysis
def pareto_mask(accuracy, cost):
    a, c = np.asarray(accuracy), np.asarray(cost)
    result = np.ones(len(a), dtype=bool)
    for i in range(len(a)):
        dominates = (a >= a[i]) & (c <= c[i]) & ((a > a[i]) | (c < c[i]))
        result[i] = not np.any(dominates)
    return result


def freeze_selection(cfg):
    """Freeze every evaluated checkpoint and two deployment choices using validation ONLY."""
    import pandas as pd
    if cfg.mode != "full":
        raise RuntimeError("Cannot select deployment models from synthetic smoke runs")
    path = cfg.root / "selection.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    frame = pd.DataFrame(collect_results(cfg))
    required = {"dense_macs", "serialized_bytes", "b1_median_ms"}
    if not required <= set(frame.columns) or frame[list(required)].isna().any().any():
        raise RuntimeError("Benchmark every completed run before freezing selection")
    ids = ["teacher", "student_ce", "teacher_control", chosen_kd(cfg)["id"], "oneshot_90", "iterative_90",
           "structured_50", "oneshot_70", "hybrid_unstructured", "hybrid_structured"]
    ids += [f"student_{h}_{k}" for h in ["ce", "kd"] for k in ["unstructured", "structured", "control"]]
    for run_id in ids:
        if set(frame.loc[frame.id == run_id, "seed"]) != {11, 22, 33}:
            raise RuntimeError(f"Missing repeated seeds for {run_id}; run repeat-selected")
    # One common environment/protocol is necessary for defensible runtime comparisons.
    if frame.hardware_id.nunique() != 1:
        raise RuntimeError("Hardware/config environment differs; benchmark again in one common environment")
    seed11 = frame[frame.seed == 11]
    teacher = seed11[seed11.id == "teacher"].iloc[0]
    small = seed11[(seed11.dense_macs <= .5 * teacher.dense_macs) & (seed11.serialized_bytes <= .5 * teacher.serialized_bytes)]
    fast = seed11[seed11.val_top1 >= teacher.val_top1 - 2]
    deployment_small = None if small.empty else small.sort_values(["val_top1", "id"], ascending=[False, True]).iloc[0].id
    deployment_fast = None if fast.empty else fast.sort_values(["b1_median_ms", "id"]).iloc[0].id
    relative_cost = np.maximum(seed11.dense_macs / (.5 * teacher.dense_macs), seed11.serialized_bytes / (.5 * teacher.serialized_bytes))
    nearest = seed11.assign(constraint_ratio=relative_cost).sort_values(["constraint_ratio", "val_top1"], ascending=[True, False]).iloc[0].id
    selection = dict(rule="Deployment choices from seed11 validation; max accuracy under both half-cost bounds; min batch1 latency within 2 percentage points; ties by id",
                     kd=chosen_kd(cfg), deployment_small=deployment_small, deployment_fast=deployment_fast,
                     nearest_half_cost_alternative=nearest, repeated_ids=ids,
                     checkpoints=[dict(id=r["id"], seed=r["seed"], path=r["checkpoint"], sha256=r["checkpoint_sha256"]) for r in frame.to_dict("records")])
    write_json(path, selection)
    return selection


def final_test(cfg):
    selection_path = cfg.root / "selection.json"
    if not selection_path.exists():
        raise RuntimeError("Freeze choices with freeze_selection before accessing test data")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if (cfg.root / "test-metrics.csv").exists():
        raise RuntimeError("Final test results already exist; do not use test results to retune")
    # Validate all hashes BEFORE loading the test dataset.
    for ckpt in selection["checkpoints"]:
        if file_hash(ckpt["path"]) != ckpt["sha256"]:
            raise RuntimeError(f"Frozen checkpoint changed: {ckpt['path']}")
    data = Data(cfg)
    loader = data.test_loader()
    chosen = set(selection["repeated_ids"]) | {selection["deployment_small"], selection["deployment_fast"]}
    rows = []
    for ckpt in selection["checkpoints"]:
        if ckpt["id"] not in chosen:
            continue
        model = load_model(ckpt["path"]).to(cfg.torch_device)
        result = evaluate(model, loader, cfg.torch_device)
        rows.append(dict(id=ckpt["id"], seed=ckpt["seed"], test_top1=result["top1"], test_top5=result["top5"],
                         selection_sha256=file_hash(selection_path)))
        model.cpu(); del model
        if cfg.torch_device.type == "cuda":
            torch.cuda.empty_cache()
    with open(cfg.root / "test-metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return rows


def analyze(cfg):
    import pandas as pd
    import matplotlib.pyplot as plt
    rows = collect_results(cfg)
    if not rows:
        raise RuntimeError("No experiments completed yet")
    frame = pd.DataFrame(rows)
    out = cfg.root / "analysis"
    out.mkdir(exist_ok=True)
    numeric = [c for c in ["val_top1", "val_top5", "parameters", "nonzero_parameters", "dense_macs", "serialized_bytes", "b1_median_ms", "b128_median_ms", "training_seconds"] if c in frame]
    summary = frame.groupby("id")[numeric].agg(["mean", "std", "count"])
    summary.to_csv(out / "summary.csv")  # pandas std uses sample ddof=1; n=1 gives NaN.
    test_path = cfg.root / "test-metrics.csv"
    if test_path.exists():
        tf = pd.read_csv(test_path)
        tf.groupby("id")[["test_top1", "test_top5"]].agg(["mean", "std", "count"]).to_csv(out / "test-summary.csv")
    else:
        tf = None
    accuracy_col = "test_top1" if tf is not None else "val_top1"
    comparison_frame = tf if tf is not None else frame
    pairs = [("student_ce", chosen_kd(cfg)["id"])] if (cfg.root / "kd-selection.json").exists() else []
    pairs += [("oneshot_90", "iterative_90"), ("oneshot_70", "hybrid_unstructured"), ("structured_50", "hybrid_structured"),
              ("teacher", "teacher_control"), ("student_ce_unstructured", "student_kd_unstructured"),
              ("student_ce_structured", "student_kd_structured"), ("student_ce_control", "student_kd_control")]
    pairs += [(f"student_{h}_control", f"student_{h}_{k}") for h in ["ce", "kd"] for k in ["unstructured", "structured"]]
    deltas = []
    for baseline, candidate in pairs:
        a = comparison_frame[comparison_frame.id == baseline].set_index("seed")[accuracy_col]
        b = comparison_frame[comparison_frame.id == candidate].set_index("seed")[accuracy_col]
        delta = (b - a).dropna()
        if len(delta):
            deltas.append(dict(baseline=baseline, candidate=candidate, metric=accuracy_col, n=len(delta),
                               mean_difference_pp=delta.mean(), sample_std_pp=delta.std(ddof=1)))
    pd.DataFrame(deltas).to_csv(out / "paired-differences.csv", index=False)
    tolerance = []
    for kind in ["unstructured", "structured"]:
        series = {}
        for history in ["ce", "kd"]:
            pruned = comparison_frame[comparison_frame.id == f"student_{history}_{kind}"].set_index("seed")[accuracy_col]
            control = comparison_frame[comparison_frame.id == f"student_{history}_control"].set_index("seed")[accuracy_col]
            series[history] = pruned - control
        delta = (series["kd"] - series["ce"]).dropna()
        if len(delta):
            tolerance.append(dict(kind=kind, metric=accuracy_col, n=len(delta), mean_difference_in_differences_pp=delta.mean(), sample_std_pp=delta.std(ddof=1),
                                  interpretation="positive means KD loses less accuracy than CE relative to its own extra-training control"))
    pd.DataFrame(tolerance).to_csv(out / "pruning-tolerance.csv", index=False)
    initial = frame[frame.seed == 11].copy()
    def save(name):
        if cfg.mode == "smoke":
            plt.gcf().suptitle("SYNTHETIC SMOKE TEST - NOT SCIENTIFIC RESULTS", fontsize=9)
        plt.tight_layout(); plt.savefig(out / name, dpi=160, bbox_inches="tight"); plt.close()
    # Accuracy versus eligible sparsity before and after recovery.
    plt.figure(figsize=(7, 4))
    for family in ["oneshot", "iterative"]:
        subset = frame[frame.family == family].copy()
        if not subset.empty:
            subset["target"] = subset.id.str.extract(r"_(\d+)$")[0].astype(int).values / 100
            aggregate = subset.groupby("target").val_top1.agg(["mean", "std"]).sort_index()
            plt.errorbar(aggregate.index, aggregate["mean"], yerr=aggregate["std"].fillna(0), fmt="o-", label=family + " recovered")
            if family == "oneshot":
                subset["immediate"] = [json.loads((cfg.root / f"seed{row.seed}" / row.id / "immediate.json").read_text())["top1"] for row in subset.itertuples()]
                pre = subset.groupby("target").immediate.agg(["mean", "std"]).sort_index()
                plt.errorbar(pre.index, pre["mean"], yerr=pre["std"].fillna(0), fmt="o--", label="one-shot immediate")
    plt.xlabel("Target eligible sparsity"); plt.ylabel("Validation top-1 (%)"); plt.legend()
    save("accuracy-sparsity.png")
    # Pruning round recovery trajectories, with actual pruning events.
    plt.figure(figsize=(7, 4))
    for path in (cfg.root / "seed11").glob("*90/history.json"):
        h = pd.DataFrame(json.loads(path.read_text()))
        epochs = h[h.event == "epoch"]
        plt.plot(epochs.epoch, epochs.val_top1, label=path.parent.name)
        events = h[h.event == "prune"]
        if len(events):
            plt.scatter(events.epoch, events.val_top1, marker="x")
    plt.xlabel("Recovery epoch"); plt.ylabel("Validation top-1 (%)"); plt.legend()
    save("recovery-curves.png")
    for name in ["oneshot_90", "iterative_90"]:
        path = cfg.root / "seed11" / name / "layers.json"
        if path.exists():
            layers = pd.DataFrame(json.loads(path.read_text()))
            plt.figure(figsize=(11, 4)); plt.bar(layers.layer, layers.sparsity)
            plt.xticks(rotation=90, fontsize=6); plt.ylabel("Layer eligible sparsity")
            save(f"layers-{name}.png")
    # KD hyperparameter heatmap (seed11 validation only).
    kd = initial[initial.family == "kd"].copy()
    if not kd.empty:
        kd["T"] = kd.id.str.extract(r"T(\d+)")[0].astype(int).values
        kd["alpha"] = kd.id.str.extract(r"a([\d.]+)")[0].astype(float).values
        grid = kd.pivot(index="alpha", columns="T", values="val_top1")
        plt.figure(figsize=(6, 4)); plt.imshow(grid.values, origin="lower", aspect="auto")
        plt.xticks(range(len(grid.columns)), grid.columns); plt.yticks(range(len(grid.index)), grid.index)
        for i in range(len(grid.index)):
            for j in range(len(grid.columns)):
                plt.text(j, i, f"{grid.iloc[i,j]:.2f}", ha="center", va="center", color="white")
        plt.xlabel("Temperature T"); plt.ylabel("KD weight alpha"); plt.colorbar(label="Validation top-1 (%)")
        save("kd-heatmap.png")
    # Learning curves for all configurations, CE and mixed KD loss labeled as objectives.
    for path in (cfg.root / "seed11").glob("*/history.json"):
        h = pd.DataFrame(json.loads(path.read_text()))
        h = h[h.event == "epoch"]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3))
        ax[0].plot(h.epoch, h.train_loss, label="Training objective (CE or CE+KD)")
        ax[0].plot(h.epoch, h.val_loss, label="Validation CE")
        ax[1].plot(h.epoch, h.train_top1, label="Train"); ax[1].plot(h.epoch, h.val_top1, label="Validation")
        ax[0].set_ylabel("Loss"); ax[1].set_ylabel("Top-1 (%)")
        for a in ax:
            a.set_xlabel("Epoch"); a.legend(fontsize=7)
        save(f"learning-{path.parent.name}.png")
    # Aggregate accuracy uncertainty across seeds; single runs have no error bar.
    if "dense_macs" in frame:
        for cost, xlabel, filename in [("b1_median_ms", "Measured batch-1 latency (ms)", "accuracy-latency.png"),
                                       ("serialized_bytes", "Serialized FP32 state dictionary (MiB)", "accuracy-size.png"),
                                       ("dense_macs", "Dense conv/linear MACs (G/image)", "accuracy-macs.png")]:
            points = frame.groupby("id").agg(accuracy=("val_top1", "mean"), uncertainty=("val_top1", "std"), cost=(cost, "mean"), cost_std=(cost, "std")).dropna(subset=["cost"])
            scale = 2 ** 20 if cost == "serialized_bytes" else 1e9 if cost == "dense_macs" else 1
            points["pareto"] = pareto_mask(points.accuracy, points.cost)
            points.to_csv(out / filename.replace(".png", "-pareto.csv"))
            plt.figure(figsize=(8, 5))
            plt.errorbar(points.cost / scale, points.accuracy, yerr=points.uncertainty.fillna(0), xerr=points.cost_std.fillna(0) / scale, fmt="o", alpha=.7)
            front = points[points.pareto].sort_values("cost")
            plt.plot(front.cost / scale, front.accuracy, "r.-", label="Pareto front")
            for name, r in front.iterrows():
                plt.annotate(name, (r.cost / scale, r.accuracy), fontsize=6)
            plt.xlabel(xlabel); plt.ylabel("Validation top-1 (%), mean +/- sample SD"); plt.legend()
            save(filename)
        # Relative compression and speedup compared with the same-seed teacher.
        ratios = frame.copy()
        for idx, row in ratios.iterrows():
            ref = frame[(frame.seed == row.seed) & (frame.id == "teacher")]
            if len(ref):
                r = ref.iloc[0]
                for dest, col in [("R_P", "parameters"), ("R_nz", "nonzero_parameters"), ("R_size", "serialized_bytes"), ("speedup_b1", "b1_median_ms"), ("speedup_b128", "b128_median_ms")]:
                    if col in frame and pd.notna(row[col]) and row[col] > 0:
                        ratios.loc[idx, dest] = r[col] / row[col]
        ratios.to_csv(out / "metrics-with-ratios.csv", index=False)
    return summary


@torch.inference_mode()
def probability_examples(cfg):
    """Three validation images, including a teacher error if one exists."""
    import matplotlib.pyplot as plt
    data = Data(cfg)
    teacher = load_model(seed_dir(cfg, "teacher") / "best.pt").to(cfg.torch_device).eval()
    student = load_model(seed_dir(cfg, chosen_kd(cfg)["id"]) / "best.pt").to(cfg.torch_device).eval()
    chosen, error_example = [], None
    offset = 0
    for x, y in data.loader():
        pt = teacher(x.to(cfg.torch_device)).softmax(1).cpu()
        ps = student(x.to(cfg.torch_device)).softmax(1).cpu()
        for i in range(len(y)):
            example = (offset + i, x[i], int(y[i]), pt[i], ps[i])
            if len(chosen) < 2:
                chosen.append(example)
            if pt[i].argmax().item() != y[i].item() and error_example is None:
                error_example = example
        offset += len(y)
        if len(chosen) == 2 and error_example is not None and error_example[0] not in [e[0] for e in chosen]:
            break
    if error_example is not None:
        if error_example[0] in [e[0] for e in chosen]:
            for i in range(len(data.val)):
                if i not in [e[0] for e in chosen]:
                    x, y = data.val[i]
                    pt = teacher(x[None].to(cfg.torch_device)).softmax(1)[0].cpu()
                    ps = student(x[None].to(cfg.torch_device)).softmax(1)[0].cpu()
                    chosen.append((i, x, int(y), pt, ps)); break
        else:
            chosen.append(error_example)
    else:
        print("No teacher error found in validation; report this explicitly.")
        x, y = data.val[2]
        chosen.append((2, x, int(y), teacher(x[None].to(cfg.torch_device)).softmax(1)[0].cpu(), student(x[None].to(cfg.torch_device)).softmax(1)[0].cpu()))
    out = cfg.root / "analysis"; out.mkdir(exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(13, 9))
    for row, (idx, x, y, pt, ps) in enumerate(chosen[:3]):
        image = x.permute(1, 2, 0).numpy()
        if cfg.mode == "full":
            stats = json.loads((cfg.root / "normalization.json").read_text())
            image = image * np.array(stats["std"]) + np.array(stats["mean"])
        axes[row, 0].imshow(np.clip(image, 0, 1)); axes[row, 0].axis("off")
        axes[row, 0].set_title(f"Val {idx}: {data.classes[y]}; teacher {'correct' if pt.argmax().item() == y else 'ERROR'}")
        axes[row, 1].plot(pt.numpy(), label="Teacher T=1"); axes[row, 1].plot(ps.numpy(), label="Student KD T=1")
        axes[row, 1].axvline(y, color="k", ls="--", label="True class")
        axes[row, 1].set_xlabel("Class index (all 100)"); axes[row, 1].set_ylabel("Probability"); axes[row, 1].legend()
    fig.tight_layout(); fig.savefig(out / "probability-examples.png", dpi=160); plt.close(fig)
    teacher.cpu(); student.cpu()


# %% Command-line interface
def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["environment", "run", "group", "select-kd", "repeat-selected", "benchmark", "benchmark-all", "analyze", "probabilities", "freeze", "test"])
    parser.add_argument("--config", default="configs/full.json")
    parser.add_argument("--id")
    parser.add_argument("--group", choices=["all", "baselines", "pruning", "kd", "hybrids"])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    cfg = Config(**json.loads(Path(args.config).read_text(encoding="utf-8")))
    if args.seed is not None:
        cfg.seed = args.seed
    seed_all(cfg.seed)
    if args.command == "run":
        if not args.id:
            parser.error("run needs --id")
        run_experiment(args.id, cfg)
    elif args.command == "group":
        if not args.group:
            parser.error("group needs --group")
        run_group(args.group, cfg)
    elif args.command == "benchmark":
        if not args.id:
            parser.error("benchmark needs --id")
        benchmark(args.id, cfg)
    else:
        actions = {"environment": environment, "select-kd": select_kd, "repeat-selected": repeat_selected,
                   "benchmark-all": benchmark_all, "analyze": analyze, "probabilities": probability_examples,
                   "freeze": freeze_selection, "test": final_test}
        result = actions[args.command](cfg)
        if result is not None:
            print(result)


if __name__ == "__main__":
    main()
