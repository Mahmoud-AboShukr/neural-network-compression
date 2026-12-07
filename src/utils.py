"""Reproducibility, atomic writes, and environment records."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import torchvision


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
