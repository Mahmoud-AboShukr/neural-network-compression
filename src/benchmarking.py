"""Controlled model-only FP32 timings, memory, MACs, and serialization."""
from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .checkpoints import export_copy, load_model, cpu_state
from .experiments import seed_dir
from .pruning import layer_sparsity
from .results import collect_results
from .utils import environment, write_json, torch_save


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
    """Use a fresh CUDA process per model, reusing already saved measurements.

    CUDA library workspaces may remain allocated after a model is moved to CPU.
    Process isolation avoids treating those allocations as a second resident model
    and gives every model the same clean memory baseline.
    """
    project = Path(__file__).resolve().parents[1]
    for path in sorted(cfg.root.glob("seed*/*/done.json")):
        if (path.parent / "benchmark.json").exists():
            continue
        seed = int(path.parent.parent.name.removeprefix("seed"))
        local = replace(cfg, seed=seed)
        print(f"Benchmarking {path.parent.name}, seed {seed}, in a fresh process...", flush=True)
        command = [sys.executable, "-m", "src.benchmarking", "--id", path.parent.name,
                   "--config-json", json.dumps(asdict(local))]
        env = os.environ.copy()
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            subprocess.run(command, cwd=project, env=env, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Benchmark failed for {path.parent.name}, seed {seed}. "
                               "Training checkpoints are preserved. Rerun benchmark --all to continue.") from error
    collect_results(cfg)


def _worker_main():
    import argparse
    from .config import Config
    from .utils import seed_all

    parser = argparse.ArgumentParser(description="Isolated model benchmark worker")
    parser.add_argument("--id", required=True)
    parser.add_argument("--config-json", required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    cfg = Config(**json.loads(args.config_json))
    seed_all(cfg.seed)
    try:
        benchmark(args.id, cfg)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        parser.exit(2, f"Benchmark stopped: {error}\n")
    print(f"Saved {seed_dir(cfg, args.id) / 'benchmark.json'}", flush=True)


if __name__ == "__main__":
    _worker_main()
