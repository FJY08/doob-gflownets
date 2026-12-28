"""Progressive Edge-Growth (PEG) LDPC construction — classical baseline.

Standard PEG (Hu, Eleftheriou, Arnold 2005): build the bipartite Tanner graph one
variable node at a time, placing each of a column's ``w`` edges to *maximize local
girth* — connect to the lowest-degree check node that is as far as possible (in the
current graph) from the variable node being grown. PEG optimizes girth only; it
does not control the GF(2) rank of the resulting H (it is routinely rank-deficient).
This is the comparison baseline for the learned augmented policy.

Returns a dense ``(m, n)`` parity-check matrix with exactly ``w`` ones per column.
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

import torch
from torch import Tensor


def peg_construct(
    m: int,
    n: int,
    w: int,
    *,
    seed: Optional[int] = None,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Construct an (m, n) column-weight-w LDPC parity-check matrix via PEG.

    Uses Python adjacency sets for the per-edge breadth-first reach expansion
    (cheap for sparse fixed-column-weight graphs). Tie-breaking among equal
    candidates is random (seeded), so different seeds give different codes.
    """
    if not (1 <= w <= m):
        raise ValueError(f"need 1 <= w <= m, got w={w}, m={m}")
    rng = random.Random(seed)

    check_adj: list[set[int]] = [set() for _ in range(m)]  # check -> set(vars)
    var_adj: list[set[int]] = [set() for _ in range(n)]  # var   -> set(checks)
    check_deg = [0] * m

    def _pick_min_degree(candidates: list[int]) -> int:
        lo = min(check_deg[c] for c in candidates)
        best = [c for c in candidates if check_deg[c] == lo]
        return best[rng.randrange(len(best))]

    for j in range(n):
        for k in range(w):
            cur = var_adj[j]  # current checks of v_j
            if k == 0:
                cand = [c for c in range(m) if c not in cur]
            else:
                # BFS over the current graph: reachable check set from v_j, grown
                # level by level until it stops expanding or covers all checks.
                reached = set(cur)
                frontier = set(cur)
                prev_reached = set(cur)
                while True:
                    nbr_vars: set[int] = set()
                    for c in frontier:
                        nbr_vars |= check_adj[c]
                    new_checks: set[int] = set()
                    for v in nbr_vars:
                        new_checks |= var_adj[v]
                    new_checks -= reached
                    if not new_checks or len(reached) >= m:
                        break
                    prev_reached = set(reached)
                    reached |= new_checks
                    frontier = new_checks
                    if len(reached) >= m:
                        break
                not_reached = [c for c in range(m) if c not in reached]
                if not_reached:
                    cand = not_reached  # farthest = unreachable
                else:
                    # all checks reachable: take the deepest (last-added) level,
                    # excluding existing neighbours of v_j
                    deepest = [c for c in reached if c not in prev_reached and c not in cur]
                    cand = deepest if deepest else [c for c in range(m) if c not in cur]
            c_sel = _pick_min_degree(cand)
            var_adj[j].add(c_sel)
            check_adj[c_sel].add(j)
            check_deg[c_sel] += 1

    H = torch.zeros((m, n), dtype=torch.int64, device=device)
    for c in range(m):
        if check_adj[c]:
            idx = torch.tensor(sorted(check_adj[c]), dtype=torch.int64, device=device)
            H[c, idx] = 1
    return H


def peg_construct_irregular(
    m: int,
    n: int,
    degrees: Sequence[int],
    *,
    seed: Optional[int] = None,
    device: torch.device | str = "cpu",
    order_by_degree: bool = True,
) -> Tensor:
    """PEG for an arbitrary per-column degree sequence (irregular LDPC baseline).

    Standard ``peg_construct`` maxes local girth for a FIXED scalar column weight.
    This variant takes a per-column degree sequence so we can build a FAIR irregular
    baseline: PEG still maximizes girth edge-by-edge — we only change the degree
    distribution. By default columns are grown in DESCENDING degree order (the
    classical PEG-irregular ordering: high-degree variable nodes placed first get
    better girth). Columns keep their original index in ``H``.

    Returns a dense ``(m, n)`` parity-check matrix with ``degrees[j]`` ones in
    column ``j``. Like PEG, GF(2) rank is not controlled (may be rank-deficient).
    """
    if len(degrees) != n:
        raise ValueError(f"degrees must have length n={n}, got {len(degrees)}")
    degrees = [int(d) for d in degrees]
    if any(not (1 <= d <= m) for d in degrees):
        raise ValueError(f"each degree must satisfy 1 <= d <= m={m}, got {degrees}")
    rng = random.Random(seed)

    check_adj: list[set[int]] = [set() for _ in range(m)]
    var_adj: list[set[int]] = [set() for _ in range(n)]
    check_deg = [0] * m

    def _pick_min_degree(candidates: list[int]) -> int:
        lo = min(check_deg[c] for c in candidates)
        best = [c for c in candidates if check_deg[c] == lo]
        return best[rng.randrange(len(best))]

    order = sorted(range(n), key=lambda j: -degrees[j]) if order_by_degree else list(range(n))
    for j in order:
        for k in range(degrees[j]):
            cur = var_adj[j]
            if k == 0:
                cand = [c for c in range(m) if c not in cur]
            else:
                reached = set(cur)
                frontier = set(cur)
                prev_reached = set(cur)
                while True:
                    nbr_vars: set[int] = set()
                    for c in frontier:
                        nbr_vars |= check_adj[c]
                    new_checks: set[int] = set()
                    for v in nbr_vars:
                        new_checks |= var_adj[v]
                    new_checks -= reached
                    if not new_checks or len(reached) >= m:
                        break
                    prev_reached = set(reached)
                    reached |= new_checks
                    frontier = new_checks
                    if len(reached) >= m:
                        break
                not_reached = [c for c in range(m) if c not in reached]
                if not_reached:
                    cand = not_reached
                else:
                    deepest = [c for c in reached if c not in prev_reached and c not in cur]
                    cand = deepest if deepest else [c for c in range(m) if c not in cur]
            c_sel = _pick_min_degree(cand)
            var_adj[j].add(c_sel)
            check_adj[c_sel].add(j)
            check_deg[c_sel] += 1

    H = torch.zeros((m, n), dtype=torch.int64, device=device)
    for c in range(m):
        if check_adj[c]:
            idx = torch.tensor(sorted(check_adj[c]), dtype=torch.int64, device=device)
            H[c, idx] = 1
    return H


def random_regular_ldpc(
    m: int,
    n: int,
    w: int,
    *,
    seed: Optional[int] = None,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Random column-weight-``w`` LDPC with *balanced* row degrees (no girth opt).

    A proper random-LDPC baseline: each column gets ``w`` distinct check rows,
    chosen to keep row degrees near-uniform (so there are no degree-1 rows that
    would pin bits and make the all-zero codeword trivially decodable, the way a
    naive random walk in the ordered env does). No short-cycle avoidance — so it
    has many more cycles than PEG and decodes worse, which is the point of a
    random floor reference.
    """
    if not (1 <= w <= m):
        raise ValueError(f"need 1 <= w <= m, got w={w}, m={m}")
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(seed)
    # Target a near-exact (w, rho)-regular graph: every row degree ~ rho = n*w/m.
    # Residual-capacity sampling: each column draws w DISTINCT checks that still
    # have remaining capacity, favouring the emptiest rows. This keeps every row
    # degree at rho +/- 1 (no degree-1 rows that would pin bits under all-zero TX),
    # while introducing no girth optimisation (so it has many short cycles).
    E = n * w
    base = E // m
    cap = torch.full((m,), float(base))
    cap[: E - base * m] += 1.0  # distribute remainder
    H = torch.zeros((m, n), dtype=torch.int64, device=device)
    for j in range(n):
        chosen: list[int] = []
        for _ in range(w):
            avail = cap.clone()
            if chosen:
                avail[torch.tensor(chosen)] = 0.0
            avail = avail.clamp(min=0.0)
            if float(avail.sum()) <= 0.0:  # rare endgame: relax to any unused row
                mask = torch.ones(m)
                if chosen:
                    mask[torch.tensor(chosen)] = 0.0
                avail = mask
            c = int(torch.multinomial(avail, 1, generator=g).item())
            chosen.append(c)
            cap[c] -= 1.0
        idx = torch.tensor(chosen, dtype=torch.int64, device=device)
        H[idx, j] = 1
    return H


__all__ = ["peg_construct", "random_regular_ldpc"]
