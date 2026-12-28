"""Belief-propagation decoders for binary linear codes.

Supports four flavours selected via :class:`BPConfig`:
    - ``"spa"``         : sum-product, exact tanh
    - ``"min_sum"``      : pure min-sum
    - ``"nms"``          : normalised min-sum (multiply check messages by ``alpha``)
    - ``"oms"``          : offset min-sum (subtract ``beta`` from message magnitudes)

The implementation is **vectorised over trials** but not over distinct ``H``
matrices: call once per ``H`` in a Python loop if you have many. Inner trials
of shape ``(..., n)`` are processed in a single GPU kernel batch.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor

from .._compat import gf2_matmul


@dataclass
class BPConfig:
    variant: str = "nms"  # 'spa' | 'min_sum' | 'nms' | 'oms'
    max_iter: int = 50
    alpha: float = 0.75  # for 'nms'
    beta: float = 0.15  # for 'oms'
    early_stop: bool = True  # stop when syndrome is satisfied
    schedule: str = "flooding"  # only 'flooding' for now


def _edges(H: Tensor) -> tuple[Tensor, Tensor]:
    """Return (e_chk, e_var) index tensors of shape ``(E,)`` for the edges of
    the Tanner graph (rows of ``H == 1``).
    """
    nz = (H.to(torch.int64) == 1).nonzero(as_tuple=False)  # (E, 2)
    return nz[:, 0].contiguous(), nz[:, 1].contiguous()


def _check_op_min_sum(
    v2c: Tensor, e_chk: Tensor, m: int, variant: str, alpha: float, beta: float
) -> Tensor:
    """Min-sum family check-to-variable update.

    Args:
        v2c: ``(B, E)`` variable-to-check messages.
    Returns:
        c2v: ``(B, E)`` check-to-variable messages.
    """
    B, E = v2c.shape
    sign = torch.sign(v2c)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    absv = v2c.abs()

    # For each check c, we need:
    #   prod_sign[c] = prod over edges of c
    #   min1[c], argmin1[c], min2[c]: smallest and 2nd-smallest |v2c| on c
    INF = torch.full_like(absv, float("inf"))
    # prod sign per check via sum of (sign==-1)
    neg = (sign < 0).to(torch.int64)
    neg_count = torch.zeros((B, m), dtype=torch.int64, device=v2c.device)
    neg_count.scatter_add_(1, e_chk.expand(B, -1), neg)
    prod_sign_check = torch.where(
        neg_count % 2 == 0,
        torch.ones((B, m), device=v2c.device),
        -torch.ones((B, m), device=v2c.device),
    )

    # min1, min2 per check
    # Trick: scatter_reduce 'amin' twice, masking out the min1 the second time.
    min1 = torch.full((B, m), float("inf"), device=v2c.device)
    min1.scatter_reduce_(1, e_chk.expand(B, -1), absv, reduce="amin", include_self=True)
    # values that equal min1 on their check
    eq_min1 = absv == torch.gather(min1, 1, e_chk.expand(B, -1))
    masked = torch.where(eq_min1, INF, absv)
    min2 = torch.full((B, m), float("inf"), device=v2c.device)
    min2.scatter_reduce_(1, e_chk.expand(B, -1), masked, reduce="amin", include_self=True)

    # broadcast back to per-edge
    min1_e = torch.gather(min1, 1, e_chk.expand(B, -1))
    min2_e = torch.gather(min2, 1, e_chk.expand(B, -1))
    prod_sign_e = torch.gather(prod_sign_check, 1, e_chk.expand(B, -1))

    # for the self edge: if it equals min1 use min2, else use min1
    own_is_min = eq_min1
    mag = torch.where(own_is_min, min2_e, min1_e)
    # exclude self from sign product: divide
    sign_excl = prod_sign_e * sign

    if variant == "min_sum":
        return sign_excl * mag
    if variant == "nms":
        return sign_excl * (alpha * mag)
    if variant == "oms":
        return sign_excl * torch.clamp(mag - beta, min=0.0)
    raise ValueError(variant)


def _check_op_spa(v2c: Tensor, e_chk: Tensor, m: int) -> Tensor:
    """Sum-product (exact) check update via tanh / atanh."""
    B, E = v2c.shape
    EPS = 1e-12
    t = torch.tanh(0.5 * v2c).clamp(-1.0 + EPS, 1.0 - EPS)
    # log|t| and sign separately, then sum log|t| per check, exponentiate, restore sign
    sign = torch.sign(t)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    log_abs = torch.log(t.abs())
    log_sum = torch.zeros((B, m), device=v2c.device)
    log_sum.scatter_add_(1, e_chk.expand(B, -1), log_abs)
    neg = (sign < 0).to(torch.int64)
    neg_count = torch.zeros((B, m), dtype=torch.int64, device=v2c.device)
    neg_count.scatter_add_(1, e_chk.expand(B, -1), neg)
    sign_check = torch.where(
        neg_count % 2 == 0,
        torch.ones((B, m), device=v2c.device),
        -torch.ones((B, m), device=v2c.device),
    )
    log_sum_e = torch.gather(log_sum, 1, e_chk.expand(B, -1))
    sign_check_e = torch.gather(sign_check, 1, e_chk.expand(B, -1))
    log_excl = log_sum_e - log_abs
    sign_excl = sign_check_e * sign
    prod_excl = sign_excl * torch.exp(log_excl)
    prod_excl = prod_excl.clamp(-1.0 + EPS, 1.0 - EPS)
    return 2.0 * torch.atanh(prod_excl)


def _check_op_min_sum_batched(
    v2c: Tensor,
    e_chk: Tensor,
    m: int,
    variant: str,
    alpha: float,
    beta: float,
) -> Tensor:
    """Min-sum family update for a batch of distinct Tanner graphs.

    Args:
        v2c: ``(H_batch, B, E)`` variable-to-check messages.
        e_chk: ``(H_batch, E)`` check indices for each graph.
    """
    H_batch, B, E = v2c.shape
    sign = torch.sign(v2c)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    absv = v2c.abs()

    idx = e_chk[:, None, :].expand(H_batch, B, E)
    neg = (sign < 0).to(torch.int64)
    neg_count = torch.zeros(
        (H_batch, B, m),
        dtype=torch.int64,
        device=v2c.device,
    )
    neg_count.scatter_add_(2, idx, neg)
    prod_sign_check = torch.where(
        neg_count % 2 == 0,
        torch.ones((H_batch, B, m), device=v2c.device),
        -torch.ones((H_batch, B, m), device=v2c.device),
    )

    min1 = torch.full((H_batch, B, m), float("inf"), device=v2c.device)
    min1.scatter_reduce_(2, idx, absv, reduce="amin", include_self=True)
    min1_e = torch.gather(min1, 2, idx)
    eq_min1 = absv == min1_e

    masked = torch.where(eq_min1, torch.full_like(absv, float("inf")), absv)
    min2 = torch.full((H_batch, B, m), float("inf"), device=v2c.device)
    min2.scatter_reduce_(2, idx, masked, reduce="amin", include_self=True)
    min2_e = torch.gather(min2, 2, idx)
    prod_sign_e = torch.gather(prod_sign_check, 2, idx)

    mag = torch.where(eq_min1, min2_e, min1_e)
    sign_excl = prod_sign_e * sign

    if variant == "min_sum":
        return sign_excl * mag
    if variant == "nms":
        return sign_excl * (alpha * mag)
    if variant == "oms":
        return sign_excl * torch.clamp(mag - beta, min=0.0)
    raise ValueError(variant)


def _check_op_spa_batched(v2c: Tensor, e_chk: Tensor, m: int) -> Tensor:
    """Sum-product check update for batched distinct Tanner graphs."""
    H_batch, B, E = v2c.shape
    EPS = 1e-12
    idx = e_chk[:, None, :].expand(H_batch, B, E)
    t = torch.tanh(0.5 * v2c).clamp(-1.0 + EPS, 1.0 - EPS)
    sign = torch.sign(t)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    log_abs = torch.log(t.abs())

    log_sum = torch.zeros((H_batch, B, m), device=v2c.device)
    log_sum.scatter_add_(2, idx, log_abs)
    neg = (sign < 0).to(torch.int64)
    neg_count = torch.zeros(
        (H_batch, B, m),
        dtype=torch.int64,
        device=v2c.device,
    )
    neg_count.scatter_add_(2, idx, neg)
    sign_check = torch.where(
        neg_count % 2 == 0,
        torch.ones((H_batch, B, m), device=v2c.device),
        -torch.ones((H_batch, B, m), device=v2c.device),
    )

    log_sum_e = torch.gather(log_sum, 2, idx)
    sign_check_e = torch.gather(sign_check, 2, idx)
    prod_excl = sign_check_e * sign * torch.exp(log_sum_e - log_abs)
    prod_excl = prod_excl.clamp(-1.0 + EPS, 1.0 - EPS)
    return 2.0 * torch.atanh(prod_excl)


def bp_decode(
    H: Tensor,
    llr: Tensor,
    cfg: Optional[BPConfig] = None,
) -> tuple[Tensor, Tensor]:
    """Run belief propagation with the requested variant.

    Args:
        H: ``(m, n)`` parity-check matrix.
        llr: ``(..., n)`` channel LLRs.
        cfg: BP configuration. Defaults to NMS with 50 iterations.

    Returns:
        ``(x_hat, success)``: hard decoded bits ``(..., n)`` int64, and a
        boolean tensor ``(...,)`` indicating whether the syndrome was zero
        at termination.
    """
    cfg = cfg or BPConfig()
    H_ = H.to(torch.int64)
    m, n = H_.shape

    e_chk, e_var = _edges(H_)
    E = e_chk.numel()

    *lead, n_ = llr.shape
    assert n_ == n, f"{n_=} != {n=}"
    B = int(math.prod(lead)) if lead else 1
    L = llr.reshape(B, n).to(torch.float32)

    # initial v2c messages = channel LLRs replicated on edges
    v2c = L[:, e_var]  # (B, E)
    c2v = torch.zeros_like(v2c)

    # var-side aggregator buffer
    var_sum = torch.zeros((B, n), device=L.device, dtype=L.dtype)
    success = torch.zeros(B, dtype=torch.bool, device=L.device)
    last_xhat = torch.zeros((B, n), dtype=torch.int64, device=L.device)
    # Min-sum oscillates *after* reaching a codeword, so the last iteration is
    # not necessarily the codeword that was found. Freeze each element's hard
    # decision at its FIRST zero-syndrome and keep it (the all-zero codeword is a
    # stable fixed point, which is why returning the last iterate silently worked
    # for all-zero TX but failed catastrophically for non-zero transmitted words).
    frozen = torch.zeros((B, n), dtype=torch.int64, device=L.device)

    for it in range(cfg.max_iter):
        # --- check update ---
        if cfg.variant == "spa":
            c2v = _check_op_spa(v2c, e_chk, m)
        else:
            c2v = _check_op_min_sum(v2c, e_chk, m, cfg.variant, cfg.alpha, cfg.beta)

        # --- variable update ---
        var_sum.zero_()
        var_sum.scatter_add_(1, e_var.expand(B, -1), c2v)
        belief = L + var_sum  # (B, n)
        # v2c[e] = belief[j(e)] - c2v[e]
        v2c = torch.gather(belief, 1, e_var.expand(B, -1)) - c2v

        x_hat = (belief < 0).to(torch.int64)
        last_xhat = x_hat
        # syndrome check
        syn = gf2_matmul(x_hat, H_.T)  # (B, m)
        ok = syn.sum(dim=-1) == 0
        newly = ok & (~success)
        frozen = torch.where(newly.unsqueeze(-1), x_hat, frozen)
        success = success | ok
        if cfg.early_stop and bool(ok.all().item()):
            break

    # converged elements -> their frozen codeword; others -> last iterate (best effort)
    out = torch.where(success.unsqueeze(-1), frozen, last_xhat)
    if lead:
        x_hat = out.reshape(*lead, n)
        success = success.reshape(*lead)
    else:
        x_hat = out[0]
        success = success[0]
    return x_hat, success


def prepare_bp_batched_h(H: Tensor) -> tuple[Tensor, Tensor] | None:
    """Return stacked Tanner edges for batched-H BP when edge counts match.

    The returned ``(e_chk, e_var)`` tensors have shape ``(H_batch, E)`` and can
    be reused across several SNR/spec decodes of the same ``H`` batch.
    """
    if H.ndim != 3:
        raise ValueError(f"H must have shape (H_batch,m,n), got {tuple(H.shape)}")
    edges = [_edges(H[b]) for b in range(H.shape[0])]
    counts = [int(e_chk.numel()) for e_chk, _ in edges]
    if len(set(counts)) != 1:
        return None
    e_chk = torch.stack([pair[0] for pair in edges], dim=0)
    e_var = torch.stack([pair[1] for pair in edges], dim=0)
    return e_chk, e_var


def bp_decode_batched_h(
    H: Tensor,
    llr: Tensor,
    cfg: Optional[BPConfig] = None,
    prepared_edges: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Run BP for a batch of distinct parity-check matrices.

    Args:
        H: ``(H_batch, m, n)`` parity-check matrices.
        llr: ``(H_batch, ..., n)`` channel LLRs.
        cfg: BP configuration.

    Returns:
        ``(x_hat, success)`` with shapes ``(H_batch, ..., n)`` and
        ``(H_batch, ...)``.

    The fast path requires all matrices to have the same number of Tanner
    edges, which is naturally true for fixed-column-weight LDPC action spaces.
    If edge counts differ, this function falls back to the single-H decoder.
    """
    cfg = cfg or BPConfig()
    if H.ndim != 3:
        raise ValueError(f"H must have shape (H_batch,m,n), got {tuple(H.shape)}")
    H_ = H.to(torch.int64)
    H_batch, m, n = H_.shape
    if llr.shape[0] != H_batch or llr.shape[-1] != n:
        raise ValueError(
            f"llr must have shape (H_batch,...,n), got {tuple(llr.shape)} "
            f"for H shape {tuple(H.shape)}"
        )

    stacked = prepared_edges if prepared_edges is not None else prepare_bp_batched_h(H_)
    if stacked is None:
        xs = []
        oks = []
        for b in range(H_batch):
            x, ok = bp_decode(H_[b], llr[b], cfg)
            xs.append(x)
            oks.append(ok)
        return torch.stack(xs, dim=0), torch.stack(oks, dim=0)

    e_chk, e_var = stacked
    E = int(e_chk.shape[1])
    lead = tuple(llr.shape[1:-1])
    B = int(math.prod(lead)) if lead else 1
    L = llr.reshape(H_batch, B, n).to(torch.float32)

    if E == 0:
        x_hat = (L < 0).to(torch.int64)
        success = torch.ones((H_batch, B), dtype=torch.bool, device=L.device)
        return x_hat.reshape(H_batch, *lead, n), success.reshape(H_batch, *lead)

    edge_idx = e_var[:, None, :].expand(H_batch, B, E)
    v2c = torch.gather(L, 2, edge_idx)
    c2v = torch.zeros_like(v2c)
    var_sum = torch.zeros((H_batch, B, n), device=L.device, dtype=L.dtype)
    success = torch.zeros((H_batch, B), dtype=torch.bool, device=L.device)
    last_xhat = torch.zeros((H_batch, B, n), dtype=torch.int64, device=L.device)
    # Freeze each element's hard decision at its FIRST zero-syndrome: min-sum
    # oscillates after reaching a codeword, so the last iterate may not be the
    # codeword that was found (silently fine for the stable all-zero word, wrong
    # for non-zero transmitted codewords). See bp_decode for the full note.
    frozen = torch.zeros((H_batch, B, n), dtype=torch.int64, device=L.device)

    for _ in range(cfg.max_iter):
        if cfg.variant == "spa":
            c2v = _check_op_spa_batched(v2c, e_chk, m)
        else:
            c2v = _check_op_min_sum_batched(
                v2c,
                e_chk,
                m,
                cfg.variant,
                cfg.alpha,
                cfg.beta,
            )

        var_sum.zero_()
        var_sum.scatter_add_(2, edge_idx, c2v)
        belief = L + var_sum
        v2c = torch.gather(belief, 2, edge_idx) - c2v

        x_hat = (belief < 0).to(torch.int64)
        last_xhat = x_hat
        # Syndrome from Tanner edges.  The old implementation materialised
        # ``(H_batch, B, m, n)`` via ``x_hat[:, :, None, :] * H[:, None]``,
        # which OOMs for long codes.  Edge scatter computes the same
        # ``H x_hat^T mod 2`` directly as ``(H_batch, B, m)``.
        x_edge = torch.gather(x_hat, 2, edge_idx)
        syn_count = torch.zeros(
            (H_batch, B, m),
            dtype=torch.int64,
            device=L.device,
        )
        chk_idx = e_chk[:, None, :].expand(H_batch, B, E)
        syn_count.scatter_add_(2, chk_idx, x_edge)
        ok = (syn_count & 1).sum(dim=-1) == 0
        newly = ok & (~success)
        frozen = torch.where(newly.unsqueeze(-1), x_hat, frozen)
        success = success | ok
        if cfg.early_stop and bool(ok.all().item()):
            break

    out = torch.where(success.unsqueeze(-1), frozen, last_xhat)
    x_hat = out.reshape(H_batch, *lead, n)
    success = success.reshape(H_batch, *lead)
    return x_hat, success
