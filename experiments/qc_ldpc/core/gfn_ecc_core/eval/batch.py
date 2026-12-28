"""Batched evaluation of many parity-check matrices in one shot.

For GFlowNet training we typically evaluate dozens-to-hundreds of candidate
``H`` matrices per gradient step. The functions in this module accept an input
of shape ``(B, m, n)`` and return per-batch results computed in a single GPU
kernel where possible.

All inputs share a common ``(m, n)``. If your generator produces matrices of
different sizes, pad with zero rows/columns and pass the padding mask to the
caller — zero rows are linearly dependent and contribute 0 to the rank, so
zero-padding does not change ``k``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from .algebraic import ENUMERATE_LIMIT


# -----------------------------------------------------------------------------
# Batched GF(2) Gaussian elimination
# -----------------------------------------------------------------------------
def batch_gf2_rank(H: Tensor) -> Tensor:
    """Rank over GF(2) for each matrix in a batch ``(B, m, n)``.

    Returns ``(B,)`` int64. Implementation is a column-loop Gaussian
    elimination with all batch operations vectorised. Complexity ``O(n)``
    Python-level loop iterations, each step is ``O(B m n)`` on GPU.
    """
    A = (H.to(torch.int64) & 1).clone()
    if A.ndim == 2:
        A = A.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    B, m, n = A.shape
    device = A.device
    cur_row = torch.zeros(B, dtype=torch.int64, device=device)

    rows_idx = torch.arange(m, device=device).view(1, m).expand(B, -1)  # (B, m)

    for col in range(n):
        active = cur_row < m
        if not bool(active.any().item()):
            break
        # candidate pivot: rows >= cur_row[b] with A[b, r, col] == 1
        col_vals = A[..., col]  # (B, m)
        ge_row = rows_idx >= cur_row.unsqueeze(1)
        candidate = (col_vals == 1) & ge_row & active.unsqueeze(1)
        has_pivot = candidate.any(dim=1)
        # smallest such row index, or ``m`` if none
        pivot_pos = torch.where(candidate, rows_idx, torch.full_like(rows_idx, m))
        pivot_row = pivot_pos.min(dim=1).values  # (B,)

        # Swap A[b, cur_row[b]] <-> A[b, pivot_row[b]] only where has_pivot.
        # Build gather indices and swap via two scatters.
        idx_pivot = pivot_row.view(B, 1, 1).expand(-1, 1, n)
        idx_cur = cur_row.view(B, 1, 1).expand(-1, 1, n)
        pivot_data = torch.gather(A, 1, idx_pivot.clamp(max=m - 1)).squeeze(1)  # (B, n)
        cur_data = torch.gather(A, 1, idx_cur.clamp(max=m - 1)).squeeze(1)
        # Only swap where has_pivot
        new_at_cur = torch.where(has_pivot.unsqueeze(1), pivot_data, cur_data)
        new_at_pivot = torch.where(has_pivot.unsqueeze(1), cur_data, pivot_data)
        A.scatter_(1, idx_cur.clamp(max=m - 1), new_at_cur.unsqueeze(1).to(A.dtype))
        A.scatter_(1, idx_pivot.clamp(max=m - 1), new_at_pivot.unsqueeze(1).to(A.dtype))

        # Eliminate: for rows r where A[b, r, col] == 1 AND r != cur_row[b]
        # AND has_pivot[b], XOR row cur_row[b] into them.
        col_vals = A[..., col]  # (B, m)
        is_cur = rows_idx == cur_row.unsqueeze(1)
        elim_rows = (col_vals == 1) & (~is_cur) & has_pivot.unsqueeze(1)
        # New pivot data after the swap
        idx_cur = cur_row.view(B, 1, 1).expand(-1, 1, n)
        pivot_after = torch.gather(A, 1, idx_cur.clamp(max=m - 1)).squeeze(1)
        update = elim_rows.unsqueeze(-1).to(A.dtype) * pivot_after.unsqueeze(1)
        A = A ^ update

        cur_row = cur_row + has_pivot.long()

    out = cur_row
    return out.squeeze(0) if squeeze else out


def batch_dimension(H: Tensor) -> Tensor:
    """``k = n - rank(H)`` for each batch element."""
    return H.shape[-1] - batch_gf2_rank(H)


# -----------------------------------------------------------------------------
# Batched codeword enumeration
# -----------------------------------------------------------------------------
def batch_codeword_mask(H: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``(V, mask)`` such that ``V[i]`` is a length-``n`` bit vector
    enumerating ``{0,1}^n`` and ``mask[b, i]`` is True iff ``V[i]`` is in the
    code defined by ``H[b]``.

    Args:
        H: ``(B, m, n)`` (or ``(m, n)``).

    Returns:
        ``V`` of shape ``(2**n, n)``, ``mask`` of shape ``(B, 2**n)`` (or
        ``(2**n,)`` if input was unbatched).
    """
    H_ = H.to(torch.int64)
    squeeze = H_.ndim == 2
    if squeeze:
        H_ = H_.unsqueeze(0)
    B, m, n = H_.shape
    if n > ENUMERATE_LIMIT:
        raise ValueError(f"batch_codeword_mask refuses n={n} > {ENUMERATE_LIMIT}")
    device = H.device
    N = 1 << n
    idx = torch.arange(N, device=device, dtype=torch.int64)
    bits = (idx.unsqueeze(1) >> torch.arange(n - 1, -1, -1, device=device)) & 1
    # syndrome: V @ H^T mod 2, batched over H
    # shapes: V (N, n), H_ (B, m, n) -> syn (B, N, m)
    # CUDA matmul/einsum is not implemented for int64; cast to float32 for the
    # heavy product (entries are tiny so precision is safe), then back to int.
    syn_f = torch.einsum("vn,bmn->bvm", bits.to(torch.float32), H_.to(torch.float32))
    syn = syn_f.to(torch.int64) & 1
    mask = syn.sum(dim=-1) == 0
    if squeeze:
        mask = mask.squeeze(0)
    return bits, mask


def batch_min_distance(H: Tensor) -> Tensor:
    """Per-batch minimum distance.

    Returns ``0`` for batches where the code is trivial (only zero codeword).
    """
    V, mask = batch_codeword_mask(H)
    weights = V.sum(dim=1)  # (N,)
    if mask.ndim == 1:
        nz = weights[mask & (weights > 0)]
        return torch.tensor(int(nz.min().item()) if nz.numel() else 0)
    Bsz = mask.shape[0]
    n = H.shape[-1]
    # Per batch min nonzero weight
    nonzero = weights > 0  # (N,)
    big = torch.full_like(weights, n + 1)
    masked_w = torch.where(
        mask & nonzero.unsqueeze(0), weights.unsqueeze(0).expand(Bsz, -1), big.unsqueeze(0)
    )
    out = masked_w.min(dim=1).values
    out = torch.where(out > n, torch.zeros_like(out), out)
    return out


def batch_weight_spectrum(H: Tensor) -> Tensor:
    """Per-batch weight enumerator. Returns ``(B, n+1)`` (or ``(n+1,)``).

    Implemented by per-weight masked sum, which is ``O(n)`` Python iterations
    each of which is a single GPU kernel.
    """
    V, mask = batch_codeword_mask(H)
    n = H.shape[-1]
    weights = V.sum(dim=1)  # (N,)
    if mask.ndim == 1:
        spec = torch.bincount(weights[mask], minlength=n + 1)
        return spec
    Bsz = mask.shape[0]
    spec = torch.zeros((Bsz, n + 1), dtype=torch.int64, device=H.device)
    for w in range(n + 1):
        spec[:, w] = (mask & (weights == w).unsqueeze(0)).sum(dim=1)
    return spec


def batch_dual_min_distance(H: Tensor) -> Tensor:
    """Per-batch minimum distance of the dual code.

    The dual code is the row-space of ``H``; we enumerate ``{0,1}^m`` linear
    combinations and pick the smallest non-zero weight.
    """
    H_ = H.to(torch.int64)
    squeeze = H_.ndim == 2
    if squeeze:
        H_ = H_.unsqueeze(0)
    B, m, n = H_.shape
    if m > ENUMERATE_LIMIT:
        raise ValueError(f"batch_dual_min_distance refuses m={m} > {ENUMERATE_LIMIT}")
    device = H.device
    Mn = 1 << m
    idx = torch.arange(Mn, device=device, dtype=torch.int64)
    coeffs = (idx.unsqueeze(1) >> torch.arange(m - 1, -1, -1, device=device)) & 1
    # dual codewords per batch: (B, Mn, n) = coeffs (Mn, m) @ H[b] (m, n)
    dual_f = torch.einsum("um,bmn->bun", coeffs.to(torch.float32), H_.to(torch.float32))
    dual = dual_f.to(torch.int64) & 1
    weights = dual.sum(dim=-1)  # (B, Mn)
    big = n + 1
    nonzero = weights > 0
    masked = torch.where(nonzero, weights, torch.full_like(weights, big))
    out = masked.min(dim=1).values
    out = torch.where(out > n, torch.zeros_like(out), out)
    return out.squeeze(0) if squeeze else out


# -----------------------------------------------------------------------------
# Batched degree / cycle / stopping-set metrics
# -----------------------------------------------------------------------------
def batch_variable_degrees(H: Tensor) -> Tensor:
    """``(..., n)`` per-variable degree."""
    return H.to(torch.int64).sum(dim=-2)


def batch_check_degrees(H: Tensor) -> Tensor:
    """``(..., m)`` per-check degree."""
    return H.to(torch.int64).sum(dim=-1)


def batch_short_cycle_counts(H: Tensor, include_8: bool = False) -> dict[int, Tensor]:
    """Per-batch ``{4, 6, [8]}`` cycle counts.

    Length-4 and length-6 use closed-form formulas (see :mod:`graph`); both run
    fully vectorised across the batch. Length-8 currently falls back to a
    Python loop and is OFF by default.
    """
    from .graph import count_4_cycles, count_6_cycles, _count_cycles_brute

    H_ = H.to(torch.int64)
    out = {
        4: count_4_cycles(H_),
        6: count_6_cycles(H_),
    }
    if include_8:
        squeeze = H_.ndim == 2
        if squeeze:
            H_ = H_.unsqueeze(0)
        n8 = torch.tensor(
            [_count_cycles_brute(H_[b], length=8) for b in range(H_.shape[0])],
            dtype=torch.int64,
            device=H.device,
        )
        out[8] = n8.squeeze(0) if squeeze else n8
    return out


def batch_min_stopping_set_size(H: Tensor) -> Tensor:
    """Per-batch minimum non-trivial stopping-set size (``-1`` if none)."""
    from .bitmask import min_stopping_set_size

    return min_stopping_set_size(H)


# -----------------------------------------------------------------------------
# Bundled batched report
# -----------------------------------------------------------------------------
@dataclass
class BatchAlgebraicReport:
    n: int
    m: int
    rank: Tensor  # (B,)
    k: Tensor  # (B,)
    full_row_rank: Tensor  # (B,) bool
    has_zero_column: Tensor  # (B,) bool
    has_duplicate_column: Tensor  # (B,) bool
    min_distance: Tensor  # (B,) int
    dual_min_distance: Tensor  # (B,) int
    weight_spectrum: Tensor  # (B, n+1)
    var_degrees: Tensor  # (B, n)
    chk_degrees: Tensor  # (B, m)
    cycle_counts: dict[int, Tensor]  # values shape (B,)
    min_stopping_set: Tensor  # (B,)
    extra: dict = field(default_factory=dict)


def _has_zero_column_batch(H: Tensor) -> Tensor:
    return (H.sum(dim=-2) == 0).any(dim=-1)


def _has_duplicate_column_batch(H: Tensor) -> Tensor:
    H_ = H.to(torch.int64)
    *lead, m, n = H_.shape
    if n < 2:
        return torch.zeros(lead, dtype=torch.bool, device=H.device)
    weights = 1 << torch.arange(m, device=H.device, dtype=torch.int64)
    codes = (H_ * weights.unsqueeze(-1)).sum(dim=-2)  # (..., n)
    out = torch.zeros(lead, dtype=torch.bool, device=H.device)
    flat = codes.reshape(-1, n)
    for i in range(flat.shape[0]):
        out_flat_i = flat[i].unique().numel() < n
        out.view(-1)[i] = out_flat_i
    return out


def batch_algebraic_report(H: Tensor, include_8_cycles: bool = False) -> BatchAlgebraicReport:
    """One-shot batched algebraic + structural report.

    Designed for the short-code regime (``n <= 16``, ``m <= 12``). Everything
    fits in one GPU pass.
    """
    H_ = H.to(torch.int64)
    if H_.ndim == 2:
        H_ = H_.unsqueeze(0)
    B, m, n = H_.shape
    rank = batch_gf2_rank(H_)
    k = n - rank
    spec = batch_weight_spectrum(H_)
    # min distance from spectrum: argmin w over w>0 with spec[b,w]>0
    nonzero_pos = (spec[:, 1:] > 0).to(torch.int64) * torch.arange(
        1, n + 1, device=H.device, dtype=torch.int64
    )
    has_any = (spec[:, 1:] > 0).any(dim=1)
    big = n + 1
    weights_big = torch.where(
        spec[:, 1:] > 0,
        torch.arange(1, n + 1, device=H.device, dtype=torch.int64).expand_as(spec[:, 1:]),
        torch.full_like(spec[:, 1:], big),
    )
    d = weights_big.min(dim=1).values
    d = torch.where(has_any, d, torch.zeros_like(d))
    d_dual = batch_dual_min_distance(H_)
    cycles = batch_short_cycle_counts(H_, include_8=include_8_cycles)
    var_deg = batch_variable_degrees(H_)
    chk_deg = batch_check_degrees(H_)
    min_ss = batch_min_stopping_set_size(H_)
    return BatchAlgebraicReport(
        n=n,
        m=m,
        rank=rank,
        k=k,
        full_row_rank=(rank == m),
        has_zero_column=_has_zero_column_batch(H_),
        has_duplicate_column=_has_duplicate_column_batch(H_),
        min_distance=d,
        dual_min_distance=d_dual,
        weight_spectrum=spec,
        var_degrees=var_deg,
        chk_degrees=chk_deg,
        cycle_counts=cycles,
        min_stopping_set=min_ss,
    )
