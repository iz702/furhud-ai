"""Scoped CPU arithmetic for applications on Apple silicon running macOS 15.

Use `with execution(): ...` around a complete calculation, including any
independent implementation used for comparison. No changes are made on import.
The module launcher takes a Python module name followed by its arguments.
"""

import contextlib
import platform
import runpy
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_PRODUCTS = (
    torch.ops.aten.mm.default,
    torch.ops.aten.addmm.default,
    torch.ops.aten.bmm.default,
)


def uses_ordered_products():
    return (
        sys.platform == "darwin"
        and platform.machine() == "arm64"
        and platform.mac_ver()[0].split(".", 1)[0] == "15"
    )


def _ordered(a, b, bias=None):
    """Fixed inner-index order, one cast to float32 per multiply-add."""
    shape = (*a.shape[:-1], b.shape[-1])
    out = a.new_zeros(shape) if bias is None else bias.expand(shape).contiguous().clone()
    left, right = a.double(), b.double()
    for k in range(a.shape[-1]):
        out = (out.double() + left[..., k : k + 1] * right[..., k : k + 1, :]).float()
    return out


class OrderedProducts(TorchDispatchMode):
    """Thread-local mode for ordinary dense CPU float32 products, below autograd."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in _PRODUCTS and not kwargs and all(
            t.layout == torch.strided and t.device.type == "cpu" and t.dtype == torch.float32
            for t in args
        ):
            a, b = args[-2:]
            dims = 3 if func is torch.ops.aten.bmm.default else 2
            if (
                a.ndim == b.ndim == dims
                and a.shape[:-2] == b.shape[:-2]
                and a.shape[-1] == b.shape[-2]
            ):
                return _ordered(a, b, args[0] if len(args) == 3 else None)
        return func(*args, **(kwargs or {}))


def execution():
    """Select the supported context. Exiting it restores the caller's dispatch stack."""
    return OrderedProducts() if uses_ordered_products() else contextlib.nullcontext()


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -I -m furhud_ai.cpu MODULE [ARG ...]")
    sys.argv.pop(0)
    name = sys.argv[0]
    if not all(part.isidentifier() for part in name.split(".")) or name == "furhud_ai.cpu":
        raise SystemExit("expected a module name")
    with execution():
        runpy.run_module(name, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
