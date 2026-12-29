"""Preserve the four-lane FP32 reduction used by the ARM H reader.

The supported reader uses 64 channels. Each of four independent, interleaved
Welford accumulators sees 16 values. Combine them in channel order using the
parallel variance identity, retaining a population variance. No fitted values.
"""

import platform
import sys

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode


def _normalize(x, weight, bias, eps):
    blocks = x.reshape(-1, 16, 4).transpose(0, 1).contiguous()
    means = blocks[0]
    sums = torch.zeros_like(means)
    for count, item in enumerate(blocks[1:], 2):
        delta = item - means
        means = torch.addcmul(means, delta, delta.new_full((), 1 / count))
        sums = torch.addcmul(sums, delta, item - means)

    mean = means[:, 0].contiguous()
    total = sums[:, 0].contiguous()
    for lane in range(1, 4):
        delta = means[:, lane] - mean
        fraction = delta.new_full((), 1 / (lane + 1))
        mean = torch.addcmul(mean, delta, fraction)
        between = delta.square() * fraction
        total = total + torch.addcmul(sums[:, lane], between, delta.new_full((), 16 * lane))

    mean = mean.reshape(*x.shape[:-1], 1)
    inv = torch.sqrt(total.reshape_as(mean) / 64 + eps).reciprocal()
    value = torch.addcmul(bias, (x - mean) * inv, weight)
    return value.contiguous(), mean, inv


class _FourLaneForward(TorchDispatchMode):
    """Supply the forward tuple below autograd. Torch retains its native backward."""

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        if op is torch.ops.aten.native_layer_norm.default:
            x, shape, weight, bias, eps = args
            if (
                tuple(shape) == (64,)
                and x.device.type == "cpu"
                and all(t is not None and t.dtype == torch.float32 for t in (x, weight, bias))
                and x.ndim > 0
                and x.shape[-1] == 64
                and x.numel()
            ):
                return _normalize(x, weight, bias, eps)
        return op(*args, **(kwargs or {}))


class ArmLayerNorm(nn.LayerNorm):
    def forward(self, input):
        with _FourLaneForward():
            return super().forward(input)


def normalization(kind, width):
    if (
        kind == "H"
        and width == 64
        and sys.platform == "linux"
        and platform.machine() in ("arm64", "aarch64")
        and torch.__version__.split("+")[0] == "2.16.0"
        and "SVE256" not in torch.backends.cpu.get_cpu_capability().upper()
    ):
        return ArmLayerNorm
    return nn.LayerNorm
