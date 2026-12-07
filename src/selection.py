"""Validation-only selection freeze and final held-out test evaluation."""
from __future__ import annotations

import csv
import json
import numpy as np
from .data import Data
from .checkpoints import load_model
from .experiments import chosen_kd
from .training import evaluate
from .results import collect_results
from .utils import file_hash, write_json
import torch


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
