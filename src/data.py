"""Fixed CIFAR-100 splits and training-only normalization."""
from __future__ import annotations

import hashlib
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import transforms
from .downloads import VerifiedCIFAR100
from .utils import write_json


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
        raw = VerifiedCIFAR100("data", train=True, download=download)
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
        self.train = Subset(VerifiedCIFAR100("data", train=True, transform=aug), self.train_idx.tolist())
        self.val = Subset(VerifiedCIFAR100("data", train=True, transform=clean), self.val_idx.tolist())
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
        ds = VerifiedCIFAR100("data", train=False, download=True,
                              transform=transforms.Compose([transforms.ToTensor(), self.normalize]))
        return DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=0)
