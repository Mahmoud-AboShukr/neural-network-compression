"""Compatibility command-line entry point for the modular project."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import torch
from .config import Config
from .utils import seed_all, environment
from .experiments import run_experiment, run_group, select_kd, repeat_selected
from .benchmarking import benchmark, benchmark_all
from .analysis import analyze, probability_examples
from .selection import freeze_selection, final_test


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
