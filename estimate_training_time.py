"""Measure this GPU's training throughput; no scientific accuracy claims or downloads."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import compression_lab as lab

ROOT = Path(__file__).resolve().parent
CASES = ["teacher_ce", "teacher_sparse", "teacher_structured", "student_ce", "student_sparse",
         "student_structured", "student_kd", "teacher_sparse_kd", "teacher_structured_kd"]


class CIFARSizedData(Dataset):
    def __init__(self, train):
        rng = np.random.default_rng(42)
        self.images = rng.integers(0, 256, (4096, 32, 32, 3), dtype=np.uint8)
        ops = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if train else []
        self.transform = transforms.Compose(ops + [transforms.ToTensor(), transforms.Normalize([.5]*3, [.25]*3)])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.images[i])), i % 100


def measure(case):
    torch.set_num_threads(4)
    lab.seed_all(11)
    assert torch.cuda.is_available()
    arch = "teacher" if case.startswith("teacher") else "student"
    model = lab.CIFARResNet(arch)
    if "sparse" in case:
        lab.prune_to(model, .9)
    if "structured" in case:
        lab.prune_channels(model, .5)
    teacher = lab.CIFARResNet("teacher").cuda().eval().requires_grad_(False) if case.endswith("_kd") else None
    model.cuda().train()
    optimizer = torch.optim.SGD(lab.optimizer_parameters(model), lr=.01, momentum=.9, weight_decay=5e-4)
    masks = lab.mask_snapshot(model)
    loader = DataLoader(CIFARSizedData(True), batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
    iterator = iter(loader)
    def step():
        x, y = next(iterator)
        x, y = x.cuda(), y.cuda()
        optimizer.zero_grad(set_to_none=True)
        z = model(x)
        if teacher is None:
            loss = F.cross_entropy(z, y)
        else:
            with torch.no_grad():
                zt = teacher(x)
            loss = lab.kd_loss(z, zt, y, 4, .5)
        loss.backward()
        optimizer.step()
        lab.check_masks(model, masks)
        # Match loss/accuracy synchronization in the real training loop.
        loss.item()
        (z.argmax(1) == y).sum().item()
    for _ in range(8):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(12):
            step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) / 12)
    peak = torch.cuda.max_memory_allocated()
    model.eval()
    val_loader = DataLoader(CIFARSizedData(False), batch_size=64, num_workers=0, pin_memory=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        for i, (x, y) in enumerate(val_loader):
            z = model(x.cuda())
            F.cross_entropy(z, y.cuda()).item()
            z.topk(5, 1).indices.cpu()
            if i == 11:
                break
    torch.cuda.synchronize()
    val_step = (time.perf_counter() - start) / 12
    # Include real CPU copying and one optimizer checkpoint write to this OneDrive folder.
    path = ROOT / "tmp" / (case + "-timing.pt")
    path.parent.mkdir(exist_ok=True)
    start = time.perf_counter()
    lab.torch_save(path, dict(**lab.model_payload(model), optimizer=optimizer.state_dict()))
    checkpoint_seconds = time.perf_counter() - start
    path.unlink()
    result = dict(case=case, train_step_seconds=float(np.median(times)), train_step_blocks=times,
                  validation_step_seconds=val_step, checkpoint_seconds=checkpoint_seconds,
                  estimated_epoch_seconds=math.ceil(45000/64)*float(np.median(times))+math.ceil(5000/64)*val_step+1.25*checkpoint_seconds,
                  peak_allocated_MiB=peak/2**20)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    out = ROOT / "tmp" / "training-estimate"
    out.mkdir(parents=True, exist_ok=True)
    if args.case:
        try:
            result = measure(args.case)
        except torch.cuda.OutOfMemoryError:
            result = dict(case=args.case, error="CUDA out of memory at batch 64")
        lab.write_json(out / (args.case + ".json"), result)
        print(json.dumps(result), flush=True)
        return
    for case in CASES:
        subprocess.run([sys.executable, __file__, "--case", case], check=True, cwd=ROOT)
    results = {case: json.loads((out / (case + ".json")).read_text()) for case in CASES}
    # Each figure below is cumulative across all configurations of that workload.
    initial_epochs = dict(teacher_ce=240, teacher_sparse=320, teacher_structured=120, student_ce=280,
                          student_sparse=80, student_structured=80, student_kd=2400,
                          teacher_sparse_kd=40, teacher_structured_kd=40)
    additional_epochs = dict(teacher_ce=480, teacher_sparse=240, teacher_structured=80, student_ce=560,
                             student_sparse=160, student_structured=160, student_kd=400,
                             teacher_sparse_kd=80, teacher_structured_kd=80)
    def hours(counts):
        return sum(count*results[case]["estimated_epoch_seconds"] for case, count in counts.items())/3600
    if any("error" in r for r in results.values()):
        summary = dict(error="At least one workload does not fit batch64", results=results)
    else:
        initial = hours(initial_epochs)
        repeats = hours(additional_epochs)
        summary = dict(gpu=torch.cuda.get_device_name(0), batch_size=64, precision="FP32", execution="eager",
                       data="synthetic RGB32 uint8 images with real PIL/crop/flip/normalize pipeline; not accuracy experiments",
                       timing="8 warmup + 36 measured training steps per workload, 12 validation steps; one checkpoint write",
                       initial_epochs=sum(initial_epochs.values()), additional_epochs=sum(additional_epochs.values()),
                       initial_34_runs_hours=initial, selected_repeats_additional_hours=repeats,
                       complete_study_hours=initial+repeats,
                       caveats="Extrapolation; laptop power/thermals, OS contention, image-specific augmentation cost and OneDrive checkpoint sync may change runtime. Structured rates use 50% channels; sparse rates use 90% masks. No actual 200-epoch learning measured.",
                       results=results)
    lab.write_json(ROOT / "training-time-estimate.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
