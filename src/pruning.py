"""Fixed global magnitude masks and verified physical channel removal."""
from __future__ import annotations

import copy
import torch
from torch import nn
from torch.nn.utils import prune
from .models import BasicBlock, eligible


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
