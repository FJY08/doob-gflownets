"""Linear-algebraic / combinatorial properties of a binary linear code.

For the short-code regime (``n <= ~20``) we can fully enumerate the codebook,
which gives us *exact* values for the minimum distance, the full weight
enumerator, and the dual distance with no algorithmic uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor

from ._compat import gf2_matmul

# Hard cap on full enumeration. 2**20 = ~1M codewords is still cheap on GPU.
ENUMERATE_LIMIT = 20


# -----------------------------------------------------------------------------
# GF(2) primitives
# -----------------------------------------------------------------------------
def _to_gf2(H: Tensor) -> Tensor:
    """Cast to int64 and reduce mod 2 (defensive)."""
    return H.to(torch.int64) & 1


def gf2_rank(H: Tensor) -> int:
    """Rank of a GF(2) matrix via in-place Gaussian elimination.

    Args:
        H: ``(m, n)`` 0/1 tensor.
    Returns:
        Integer rank over GF(2).
    """
    A = _to_gf2(H).clone()
    m, n = A.shape
    rank = 0
    col = 0
    for row in range(m):
        if col >= n:
            break
        # find pivot
        while col < n:
            pivot_rows = (A[row:, col] == 1).nonzero(as_tuple=True)[0]
            if pivot_rows.numel() > 0:
                pr = pivot_rows[0].item() + row
                if pr != row:
                    A[[row, pr]] = A[[pr, row]]
                # eliminate
                mask = A[:, col] == 1
                mask[row] = False
                A[mask] = (A[mask] + A[row]) & 1
                rank += 1
                col += 1
                break
            else:
                col += 1
    return rank


def code_dimension(H: Tensor) -> int:
    """``k = n - rank(H)`` over GF(2)."""
    n = H.shape[1]
    return n - gf2_rank(H)


def generator_matrix(H: Tensor) -> Tensor:
    """Return a generator matrix ``G`` (k x n) whose rows span ``ker(H)``.

    Computed by reducing ``H`` to RREF, identifying free columns, and reading
    off basis vectors. Returns an empty ``(0, n)`` tensor if the code is
    trivial (``k = 0``).
    """
    A = _to_gf2(H).clone()
    m, n = A.shape
    pivot_cols: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        pivot_rows = (A[row:, col] == 1).nonzero(as_tuple=True)[0]
        if pivot_rows.numel() == 0:
            continue
        pr = pivot_rows[0].item() + row
        if pr != row:
            A[[row, pr]] = A[[pr, row]]
        mask = A[:, col] == 1
        mask[row] = False
        A[mask] = (A[mask] + A[row]) & 1
        pivot_cols.append(col)
        row += 1
    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n) if c not in pivot_set]
    k = len(free_cols)
    if k == 0:
        return torch.zeros((0, n), dtype=torch.int64, device=H.device)
    G = torch.zeros((k, n), dtype=torch.int64, device=H.device)
    for i, fc in enumerate(free_cols):
        G[i, fc] = 1
        # back-substitute: for each pivot row r with pivot column pc, if A[r, fc]=1
        # then the basis vector has a 1 at pc.
        for r, pc in enumerate(pivot_cols):
            if A[r, fc].item() == 1:
                G[i, pc] = 1
    return G


# -----------------------------------------------------------------------------
# Codeword enumeration (only for short codes)
# -----------------------------------------------------------------------------
def _all_binary_vectors(n: int, device: torch.device) -> Tensor:
    """All ``2**n`` length-``n`` vectors in {0,1}, shape ``(2**n, n)``."""
    if n == 0:
        return torch.zeros((1, 0), dtype=torch.int64, device=device)
    idx = torch.arange(1 << n, device=device, dtype=torch.int64)
    bits = (idx.unsqueeze(1) >> torch.arange(n - 1, -1, -1, device=device)) & 1
    return bits


def enumerate_codewords(H: Tensor) -> Tensor:
    """All codewords of the code defined by ``H``, as a ``(2**k, n)`` tensor.

    Implemented by enumerating all ``2**n`` candidate vectors and keeping those
    in ``ker(H)``. This is the dumbest but most robust approach and is fine for
    ``n <= ~20``.
    """
    n = H.shape[1]
    if n > ENUMERATE_LIMIT:
        raise ValueError(f"enumerate_codewords refuses to run with n={n} > {ENUMERATE_LIMIT}")
    H_ = _to_gf2(H)
    V = _all_binary_vectors(n, H.device)  # (2^n, n)
    syn = gf2_matmul(V, H_.T)  # (2^n, m)
    in_kernel = syn.sum(dim=1) == 0
    return V[in_kernel]


def sample_codewords(
    H: Tensor,
    n_samples: int,
    *,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Uniformly sample codewords from ``ker(H)`` without enumerating it.

    The sampler computes a generator matrix ``G`` for the nullspace of ``H``,
    draws uniformly random message vectors ``u`` in ``{0,1}^k``, and returns
    ``uG mod 2``.  This is equivalent to uniform codebook sampling because the
    rows of ``G`` form a basis of the code, but it costs only
    ``O(n_samples * k * n)`` after the Gaussian elimination step and therefore
    remains practical for long codes where ``2**k`` is impossible to enumerate.
    """
    if n_samples < 0:
        raise ValueError(f"n_samples must be non-negative, got {n_samples}")
    H_ = _to_gf2(H)
    n = H_.shape[1]
    G = generator_matrix(H_)  # (k,n)
    k = G.shape[0]
    if n_samples == 0:
        return torch.zeros((0, n), dtype=torch.int64, device=H.device)
    if k == 0:
        return torch.zeros((n_samples, n), dtype=torch.int64, device=H.device)

    gen_device = getattr(generator, "device", torch.device("cpu"))
    if generator is not None and gen_device.type != H.device.type:
        messages = torch.randint(
            0,
            2,
            (n_samples, k),
            generator=generator,
            dtype=torch.int64,
            device=torch.device("cpu"),
        ).to(H.device)
    else:
        messages = torch.randint(
            0,
            2,
            (n_samples, k),
            generator=generator,
            dtype=torch.int64,
            device=H.device,
        )
    return gf2_matmul(messages, G)


# -----------------------------------------------------------------------------
# Distance / weight spectrum
# -----------------------------------------------------------------------------
def min_distance(H: Tensor, codewords: Optional[Tensor] = None) -> int:
    """Exact minimum distance of the code (= min nonzero codeword weight).

    Returns ``0`` if the code is trivial (k = 0); the caller should special-case
    this if a non-trivial distance is required.
    """
    cw = codewords if codewords is not None else enumerate_codewords(H)
    if cw.shape[0] <= 1:
        return 0
    weights = cw.sum(dim=1)
    nz = weights[weights > 0]
    if nz.numel() == 0:
        return 0
    return int(nz.min().item())


def weight_spectrum(H: Tensor, codewords: Optional[Tensor] = None) -> Tensor:
    """Weight enumerator ``A_w`` for ``w = 0..n``, returned as a length-``(n+1)`` tensor.

    ``A_w`` counts codewords of Hamming weight ``w``. ``A_0 = 1`` always.
    """
    n = H.shape[1]
    cw = codewords if codewords is not None else enumerate_codewords(H)
    weights = cw.sum(dim=1)
    spec = torch.bincount(weights, minlength=n + 1)
    return spec


def dual_min_distance(H: Tensor) -> int:
    """Minimum distance of the dual code C^perp.

    The dual is generated by ``H``, so its codewords are exactly the row-space
    of ``H``. We enumerate that row-space directly.
    """
    H_ = _to_gf2(H)
    m, n = H_.shape
    if m == 0:
        return 0
    if m > ENUMERATE_LIMIT:
        raise ValueError(f"dual enumeration refuses m={m} > {ENUMERATE_LIMIT}")
    coeffs = _all_binary_vectors(m, H.device)  # (2^m, m)
    dual_cw = gf2_matmul(coeffs, H_)  # (2^m, n)
    weights = dual_cw.sum(dim=1)
    nz = weights[weights > 0]
    if nz.numel() == 0:
        return 0
    return int(nz.min().item())


# -----------------------------------------------------------------------------
# Bounds
# -----------------------------------------------------------------------------
def singleton_slack(n: int, k: int, d: int) -> int:
    """``n - k + 1 - d``. Non-negative; ``0`` iff the code is MDS."""
    return n - k + 1 - d


def hamming_bound_slack(n: int, k: int, d: int) -> float:
    """``2^(n-k) - sum_{i=0..t} C(n,i)`` with ``t = floor((d-1)/2)``.

    Non-negative for any code; ``0`` iff the code is perfect.
    """
    from math import comb

    t = (d - 1) // 2
    sphere = sum(comb(n, i) for i in range(t + 1))
    return float((1 << (n - k)) - sphere)


# -----------------------------------------------------------------------------
# Bundled report
# -----------------------------------------------------------------------------
@dataclass
class AlgebraicReport:
    n: int
    m: int
    rank: int
    k: int
    full_row_rank: bool
    has_zero_column: bool
    has_duplicate_column: bool
    min_distance: int
    dual_min_distance: int
    weight_spectrum: Tensor  # (n+1,)
    singleton_slack: int
    hamming_bound_slack: float
    extra: dict = field(default_factory=dict)


def _has_zero_column(H: Tensor) -> bool:
    return bool((H.sum(dim=0) == 0).any().item())


def _has_duplicate_column(H: Tensor) -> bool:
    n = H.shape[1]
    if n < 2:
        return False
    cols = H.T.contiguous()
    # hash columns by integer encoding (m <= 12 fits in int64)
    weights = 1 << torch.arange(H.shape[0], device=H.device, dtype=torch.int64)
    codes = (cols * weights).sum(dim=1)
    return bool(codes.unique().numel() < n)


def algebraic_report(H: Tensor) -> AlgebraicReport:
    """Compute every cheap-to-medium algebraic property in one shot.

    Designed for ``n <= 20``. Single-matrix (not batched) — the caller is
    expected to loop / parallelise externally for now.
    """
    H_ = _to_gf2(H)
    m, n = H_.shape
    r = gf2_rank(H_)
    k = n - r
    cw = enumerate_codewords(H_) if n <= ENUMERATE_LIMIT else None
    if cw is not None:
        d = min_distance(H_, cw)
        spec = weight_spectrum(H_, cw)
    else:
        d = -1
        spec = torch.zeros(n + 1, dtype=torch.int64, device=H.device)
    d_dual = dual_min_distance(H_) if m <= ENUMERATE_LIMIT else -1
    return AlgebraicReport(
        n=n,
        m=m,
        rank=r,
        k=k,
        full_row_rank=(r == m),
        has_zero_column=_has_zero_column(H_),
        has_duplicate_column=_has_duplicate_column(H_),
        min_distance=d,
        dual_min_distance=d_dual,
        weight_spectrum=spec,
        singleton_slack=singleton_slack(n, k, d) if d > 0 else -1,
        hamming_bound_slack=hamming_bound_slack(n, k, d) if d > 0 else float("nan"),
    )
