"""Experiment configuration and device selection."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import torch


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
