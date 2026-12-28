"""Internal torch compatibility helpers.

CUDA does not implement matmul for ``torch.int64``. We work around it by
casting to float32 (entry magnitudes here are bounded by ``m``, well within
float32's 24-bit mantissa) and casting back. The CPU path uses int64 matmul
directly to preserve exact semantics for any future code that runs on much
larger entries.
"""

from __future__ import annotations

import torch
from torch import Tensor


def int_matmul(A: Tensor, B: Tensor) -> Tensor:
    """Integer matmul that works on both CPU and CUDA. Returns int64.

    Entries of ``A`` and ``B`` should be small (here always bounded by the
    code parameters ``m, n``). For larger values use float64 or a different
    strategy.
    """
    if A.is_cuda or B.is_cuda:
        return (A.to(torch.float32) @ B.to(torch.float32)).to(torch.int64)
    return A.to(torch.int64) @ B.to(torch.int64)


def gf2_matmul(A: Tensor, B: Tensor) -> Tensor:
    """``A @ B`` mod 2, returning int64."""
    return int_matmul(A, B) & 1
