"""Checkpoint reconstruction and dense export; load trusted local files only."""
from __future__ import annotations

import torch
from torch.nn.utils import prune
from .models import CIFARResNet, eligible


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
