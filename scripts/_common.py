"""Shared argument parsing and project-root setup for task scripts."""
import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from src.config import Config
from src.utils import seed_all

ROOT = Path(__file__).resolve().parents[1]


def parser(description):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--config", default=str(ROOT / "configs/full.json"))
    result.add_argument("--seed", type=int, help="Training seed; split seed remains 42")
    return result


def configure(args):
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    os.chdir(ROOT)
    cfg = Config(**json.loads(config_path.read_text(encoding="utf-8")))
    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    seed_all(cfg.seed)
    return cfg


def execute(parser, args, action):
    try:
        result = action(configure(args))
        if result is not None:
            print(json.dumps(result, indent=2, default=str))
    except (RuntimeError, ValueError, KeyError, FileNotFoundError) as error:
        parser.exit(2, f"Task stopped: {error}\n")
