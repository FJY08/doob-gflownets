from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gfn_ecc_core.eval.batch import batch_gf2_rank
from gfn_ecc_core.eval.channels import awgn_bpsk, snr_db_to_sigma
from gfn_ecc_core.eval.decoders import BPConfig, bp_decode_batched_h
from gfn_ecc_core.eval.graph import count_4_cycles, count_6_cycles
from gfn_ecc_core.eval.peg import peg_construct_irregular
from gfn_ecc_core.rayleigh_low_iter import (
    RayleighLowIterConfig,
    RayleighPrefixBLERReward,
    _MatrixLRU,
    _prepare_bp_batched_h_fast,
    _sample_bits_for_batch,
    state_to_binary_H,
)


def parse_degree_spec(spec: str, *, n: int) -> list[int]:
    text = spec.strip()
    if text.startswith("file:"):
        text = Path(text[5:]).read_text(encoding="utf-8")
    compact = text.replace("\n", ",").replace(" ", "")
    seq: list[int] = []
    if "+" in compact or "x" in compact.lower():
        for part in compact.split("+"):
            if not part:
                continue
            d_s, c_s = part.lower().split("x", 1)
            seq.extend([int(d_s)] * int(c_s))
    else:
        seq = [int(x) for x in compact.split(",") if x]
    if len(seq) != n:
        raise ValueError(f"degree spec length mismatch: expected {n}, got {len(seq)} from {spec!r}")
    return seq


def degree_spec_text(seq: Iterable[int]) -> str:
    counts: dict[int, int] = {}
    for d in seq:
        counts[int(d)] = counts.get(int(d), 0) + 1
    return "+".join(f"{d}x{counts[d]}" for d in sorted(counts))


def compress_degree_spec_to_base(seq: list[int], *, z: int) -> list[int]:
    counts: dict[int, int] = {}
    for d in seq:
        counts[int(d)] = counts.get(int(d), 0) + 1
    base: list[int] = []
    for d in sorted(counts):
        if counts[d] % z != 0:
            raise ValueError(
                f"profile count for degree {d} is {counts[d]}, not divisible by lift Z={z}; "
                "use nb so that n/nb divides all counts"
            )
        base.extend([d] * (counts[d] // z))
    return base


def _stable_seed_from_tensor(B: Tensor, base_seed: int) -> int:
    payload = (B.detach().to("cpu", dtype=torch.uint8).contiguous() & 3).numpy().tobytes()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    val = int.from_bytes(digest, byteorder="little", signed=False)
    return (int(base_seed) + val) % (2**31 - 1)


def _row_load(B: list[list[int]]) -> list[int]:
    return [sum(row) for row in B]


def _add_edge_unit(B: list[list[int]], col: int, row: int, *, max_entry: int) -> bool:
    if B[row][col] >= max_entry:
        return False
    B[row][col] += 1
    return True


def make_random_base(
    *,
    mb: int,
    nb: int,
    base_degrees: list[int],
    seed: int,
    max_entry: int,
) -> Tensor:
    rng = random.Random(seed)
    B = [[0 for _ in range(nb)] for _ in range(mb)]
    order = list(range(nb))
    rng.shuffle(order)
    order.sort(key=lambda j: -base_degrees[j])
    for j in order:
        for _ in range(base_degrees[j]):
            candidates = [r for r in range(mb) if B[r][j] < max_entry]
            r = rng.choice(candidates)
            B[r][j] += 1
    return torch.tensor(B, dtype=torch.int64)


def make_balanced_base(
    *,
    mb: int,
    nb: int,
    base_degrees: list[int],
    seed: int,
    max_entry: int,
) -> Tensor:
    rng = random.Random(seed)
    B = [[0 for _ in range(nb)] for _ in range(mb)]
    order = list(range(nb))
    rng.shuffle(order)
    order.sort(key=lambda j: -base_degrees[j])
    for j in order:
        for _ in range(base_degrees[j]):
            loads = _row_load(B)
            candidates = [r for r in range(mb) if B[r][j] < max_entry]
            min_load = min(loads[r] for r in candidates)
            best = [r for r in candidates if loads[r] == min_load]
            r = rng.choice(best)
            B[r][j] += 1
    return torch.tensor(B, dtype=torch.int64)


def make_spread_base(
    *,
    mb: int,
    nb: int,
    base_degrees: list[int],
    seed: int,
    max_entry: int,
) -> Tensor:
    rng = random.Random(seed)
    B = [[0 for _ in range(nb)] for _ in range(mb)]
    stride = max(1, mb // max(1, max(base_degrees)))
    phase = rng.randrange(mb)
    for j, d in enumerate(base_degrees):
        start = (phase + j * 3 + rng.randrange(mb)) % mb
        tries = 0
        placed = 0
        while placed < d and tries < mb * 4:
            r = (start + placed * stride + tries) % mb
            if _add_edge_unit(B, j, r, max_entry=max_entry):
                placed += 1
            tries += 1
        while placed < d:
            loads = _row_load(B)
            candidates = [r for r in range(mb) if B[r][j] < max_entry]
            r = min(candidates, key=lambda x: (loads[x], x))
            B[r][j] += 1
            placed += 1
    return torch.tensor(B, dtype=torch.int64)


def make_banded_base(
    *,
    mb: int,
    nb: int,
    base_degrees: list[int],
    seed: int,
    max_entry: int,
) -> Tensor:
    rng = random.Random(seed)
    B = [[0 for _ in range(nb)] for _ in range(mb)]
    width = max(2, mb // 2)
    phase = rng.randrange(mb)
    for j, d in enumerate(base_degrees):
        center = (phase + round(j * mb / max(1, nb))) % mb
        offsets = list(range(-width // 2, width // 2 + 1))
        rng.shuffle(offsets)
        placed = 0
        for off in offsets:
            if placed >= d:
                break
            r = (center + off) % mb
            if _add_edge_unit(B, j, r, max_entry=max_entry):
                placed += 1
        while placed < d:
            candidates = [r for r in range(mb) if B[r][j] < max_entry]
            r = rng.choice(candidates)
            B[r][j] += 1
            placed += 1
    return torch.tensor(B, dtype=torch.int64)


def make_group_split_base(
    *,
    mb: int,
    nb: int,
    base_degrees: list[int],
    seed: int,
    max_entry: int,
) -> Tensor:
    rng = random.Random(seed)
    B = [[0 for _ in range(nb)] for _ in range(mb)]
    low_group = list(range(0, mb // 2))
    high_group = list(range(mb // 2, mb))
    max_d = max(base_degrees)
    for j, d in enumerate(base_degrees):
        if d <= 2:
            pools = [low_group, high_group]
        elif d >= max_d:
            pools = [low_group, high_group, list(range(mb))]
        else:
            pools = [high_group, low_group, list(range(mb))]
        placed = 0
        for pool in pools:
            if placed >= d:
                break
            loads = _row_load(B)
            candidates = [r for r in pool if B[r][j] < max_entry]
            rng.shuffle(candidates)
            candidates.sort(key=lambda r: loads[r])
            for r in candidates:
                if placed >= d:
                    break
                if _add_edge_unit(B, j, r, max_entry=max_entry):
                    placed += 1
        while placed < d:
            candidates = [r for r in range(mb) if B[r][j] < max_entry]
            loads = _row_load(B)
            r = min(candidates, key=lambda x: (loads[x], rng.random()))
            B[r][j] += 1
            placed += 1
    return torch.tensor(B, dtype=torch.int64)


def _make_base_from_rows(
    *,
    mb: int,
    nb: int,
    base_degrees: list[int],
    rows_by_col: list[list[int]],
    max_entry: int,
) -> Tensor:
    B = [[0 for _ in range(nb)] for _ in range(mb)]
    for j, d in enumerate(base_degrees):
        placed = 0
        for r0 in rows_by_col[j]:
            if placed >= d:
                break
            r = int(r0) % mb
            if _add_edge_unit(B, j, r, max_entry=max_entry):
                placed += 1
        while placed < d:
            loads = _row_load(B)
            candidates = [r for r in range(mb) if B[r][j] < max_entry]
            r = min(candidates, key=lambda x: (loads[x], x))
            B[r][j] += 1
            placed += 1
    return torch.tensor(B, dtype=torch.int64)


def make_hand_circulant_base(
    *,
    mb: int,
    nb: int,
    base_degrees: list[int],
    seed: int,
    max_entry: int,
) -> Tensor:
    """Hand-style regular circulant base with evenly spaced row taps."""

    rng = random.Random(seed)
    phase = rng.randrange(mb)
    slope_choices = [s for s in range(1, mb) if math.gcd(s, mb) == 1]
    slope = slope_choices[seed % len(slope_choices)] if slope_choices else 1
    rows_by_col: list[list[int]] = []
    for j, d in enumerate(base_degrees):
        spacing = max(1, mb // max(1, d))
        rows_by_col.append([(phase + slope * j + k * spacing) % mb for k in range(d)])
    return _make_base_from_rows(
        mb=mb, nb=nb, base_degrees=base_degrees, rows_by_col=rows_by_col, max_entry=max_entry
    )


def make_hand_staircase_base(
    *,
    mb: int,
    nb: int,
    base_degrees: list[int],
    seed: int,
    max_entry: int,
) -> Tensor:
    """Dual-diagonal / staircase style base commonly used in QC sketches."""

    rng = random.Random(seed)
    phase = rng.randrange(mb)
    rows_by_col: list[list[int]] = []
    for j, d in enumerate(base_degrees):
        base = (phase + j) % mb
        taps = [base, base + 1, base + mb // 2, base + mb // 2 + 1, base + 3]
        rows_by_col.append(taps[:d])
    return _make_base_from_rows(
        mb=mb, nb=nb, base_degrees=base_degrees, rows_by_col=rows_by_col, max_entry=max_entry
    )


def make_hand_ra_base(
    *,
    mb: int,
    nb: int,
    base_degrees: list[int],
    seed: int,
    max_entry: int,
) -> Tensor:
    """Repeat-accumulate inspired base: a local chain plus global taps."""

    rng = random.Random(seed)
    phase = rng.randrange(mb)
    rows_by_col: list[list[int]] = []
    for j, d in enumerate(base_degrees):
        local = (phase + j) % mb
        global_a = (phase + 2 * j + mb // 3) % mb
        global_b = (phase + 3 * j + 2 * mb // 3) % mb
        taps = [local, local + 1, global_a, global_b, local + 3]
        rows_by_col.append(taps[:d])
    return _make_base_from_rows(
        mb=mb, nb=nb, base_degrees=base_degrees, rows_by_col=rows_by_col, max_entry=max_entry
    )


def make_hand_root_base(
    *,
    mb: int,
    nb: int,
    base_degrees: list[int],
    seed: int,
    max_entry: int,
) -> Tensor:
    """Root/block-fading inspired base: every column touches both row halves."""

    rng = random.Random(seed)
    phase = rng.randrange(max(1, mb // 2))
    split = max(1, mb // 2)
    rows_by_col: list[list[int]] = []
    for j, d in enumerate(base_degrees):
        a = (phase + j) % split
        b = split + ((phase + 2 * j) % max(1, mb - split))
        taps = [a, b, a + 1, b + 1, a + split // 2]
        rows_by_col.append(taps[:d])
    return _make_base_from_rows(
        mb=mb, nb=nb, base_degrees=base_degrees, rows_by_col=rows_by_col, max_entry=max_entry
    )


def make_hand_5gish_base(
    *,
    mb: int,
    nb: int,
    base_degrees: list[int],
    seed: int,
    max_entry: int,
) -> Tensor:
    """Systematic/parity split sketch with low-degree parity-like columns."""

    rng = random.Random(seed)
    phase = rng.randrange(mb)
    by_degree = sorted(range(nb), key=lambda j: (-base_degrees[j], j))
    role_rank = {j: r for r, j in enumerate(by_degree)}
    rows_by_col: list[list[int]] = [[] for _ in range(nb)]
    for j, d in enumerate(base_degrees):
        role = role_rank[j]
        if role < max(1, nb // 3):
            taps = [
                phase + role,
                phase + role + mb // 2,
                phase + 2 * role + 1,
                phase + 3 * role + 2,
            ]
        else:
            # Parity-like tail: mostly diagonal and dual-diagonal.
            t = j - max(1, nb // 3)
            taps = [phase + t, phase + t + 1, phase + t + mb // 2, phase + 2 * t + 1]
        rows_by_col[j] = taps[:d]
    return _make_base_from_rows(
        mb=mb, nb=nb, base_degrees=base_degrees, rows_by_col=rows_by_col, max_entry=max_entry
    )


BASE_BUILDERS = {
    "random": make_random_base,
    "balanced": make_balanced_base,
    "spread": make_spread_base,
    "banded": make_banded_base,
    "group_split": make_group_split_base,
    "hand_circulant": make_hand_circulant_base,
    "hand_staircase": make_hand_staircase_base,
    "hand_ra": make_hand_ra_base,
    "hand_root": make_hand_root_base,
    "hand_5gish": make_hand_5gish_base,
}


@dataclass
class ProtoCandidate:
    label: str
    family: str
    B: Tensor


def _add_lifted_permutation_(H: Tensor, *, i: int, j: int, z: int, shift: int) -> None:
    for a in range(z):
        r = i * z + ((a + shift) % z)
        c = j * z + a
        H[r, c] = 1


def _adjacency_lists(H: Tensor) -> tuple[list[list[int]], list[list[int]]]:
    m, n = int(H.shape[0]), int(H.shape[1])
    check_adj: list[list[int]] = [[] for _ in range(m)]
    var_adj: list[list[int]] = [[] for _ in range(n)]
    rows, cols = torch.nonzero(H, as_tuple=True)
    for r, c in zip(rows.tolist(), cols.tolist()):
        check_adj[int(r)].append(int(c))
        var_adj[int(c)].append(int(r))
    return check_adj, var_adj


def _check_to_var_distance_from_adj(
    check_adj: list[list[int]],
    var_adj: list[list[int]],
    *,
    check: int,
    var: int,
) -> float:
    start = ("c", int(check))
    target = ("v", int(var))
    queue: list[tuple[str, int, int]] = [(start[0], start[1], 0)]
    seen: set[tuple[str, int]] = {start}
    head = 0
    while head < len(queue):
        kind, idx, dist = queue[head]
        head += 1
        if (kind, idx) == target:
            return float(dist)
        if kind == "c":
            for v in check_adj[idx]:
                node = ("v", v)
                if node not in seen:
                    seen.add(node)
                    queue.append(("v", v, dist + 1))
        else:
            for c in var_adj[idx]:
                node = ("c", c)
                if node not in seen:
                    seen.add(node)
                    queue.append(("c", c, dist + 1))
    return float("inf")


def _check_to_var_distance(H: Tensor, *, check: int, var: int) -> float:
    """Shortest Tanner-graph distance from a check node to a variable node.

    ``H`` is the partial lifted graph before adding the candidate edge.  A
    finite distance ``d`` means adding the edge closes a cycle of length
    ``d + 1``.  ``inf`` means the edge connects two currently disconnected
    components, which is the preferred PEG case.
    """

    check_adj, var_adj = _adjacency_lists(H)
    return _check_to_var_distance_from_adj(check_adj, var_adj, check=check, var=var)


def _check_to_var_path_vars_from_adj(
    check_adj: list[list[int]],
    var_adj: list[list[int]],
    *,
    check: int,
    var: int,
) -> tuple[float, list[int]]:
    start = ("c", int(check))
    target = ("v", int(var))
    queue: list[tuple[str, int, int]] = [(start[0], start[1], 0)]
    parent: dict[tuple[str, int], tuple[str, int] | None] = {start: None}
    head = 0
    while head < len(queue):
        kind, idx, dist = queue[head]
        head += 1
        node = (kind, idx)
        if node == target:
            vars_on_path: list[int] = []
            cur: tuple[str, int] | None = node
            while cur is not None:
                if cur[0] == "v":
                    vars_on_path.append(cur[1])
                cur = parent[cur]
            return float(dist), vars_on_path
        if kind == "c":
            for v in check_adj[idx]:
                nxt = ("v", v)
                if nxt not in parent:
                    parent[nxt] = node
                    queue.append(("v", v, dist + 1))
        else:
            for c in var_adj[idx]:
                nxt = ("c", c)
                if nxt not in parent:
                    parent[nxt] = node
                    queue.append(("c", c, dist + 1))
    return float("inf"), []


def _peg_shift_score(
    H: Tensor,
    *,
    i: int,
    j: int,
    z: int,
    shift: int,
    adj: tuple[list[list[int]], list[list[int]]] | None = None,
) -> tuple[float, float, float, float]:
    check_adj, var_adj = adj if adj is not None else _adjacency_lists(H)
    dists: list[float] = []
    for a in range(z):
        check = i * z + ((a + shift) % z)
        var = j * z + a
        dists.append(_check_to_var_distance_from_adj(check_adj, var_adj, check=check, var=var))
    capped = [10_000.0 if math.isinf(d) else d for d in dists]
    trial = H.clone()
    _add_lifted_permutation_(trial, i=i, j=j, z=z, shift=shift)
    n4 = float(count_4_cycles(trial.unsqueeze(0)).item())
    n6 = float(count_6_cycles(trial.unsqueeze(0)).item())
    return min(capped), sum(capped), -n4, -n6


def _ace_peg_shift_score(
    H: Tensor,
    *,
    i: int,
    j: int,
    z: int,
    shift: int,
    adj: tuple[list[list[int]], list[list[int]]] | None = None,
) -> tuple[float, float, float, float, float, float]:
    check_adj, var_adj = adj if adj is not None else _adjacency_lists(H)
    paths: list[tuple[float, list[int]]] = []
    for a in range(z):
        check = i * z + ((a + shift) % z)
        var = j * z + a
        paths.append(_check_to_var_path_vars_from_adj(check_adj, var_adj, check=check, var=var))

    trial = H.clone()
    _add_lifted_permutation_(trial, i=i, j=j, z=z, shift=shift)
    col_deg = trial.sum(dim=0).to(torch.float32)
    dists: list[float] = []
    aces: list[float] = []
    for dist, vars_on_path in paths:
        if math.isinf(dist):
            dists.append(10_000.0)
            aces.append(10_000.0)
        else:
            dists.append(float(dist))
            if vars_on_path:
                ace = float(
                    (col_deg[torch.tensor(vars_on_path, dtype=torch.long)] - 2.0).sum().item()
                )
            else:
                ace = 0.0
            aces.append(ace)
    n4 = float(count_4_cycles(trial.unsqueeze(0)).item())
    n6 = float(count_6_cycles(trial.unsqueeze(0)).item())
    return min(dists), min(aces), sum(dists), sum(aces), -n4, -n6


def _block_peg_place_cell_(
    H: Tensor,
    *,
    i: int,
    j: int,
    z: int,
    mult: int,
    rng: random.Random,
) -> None:
    """Place one protograph cell with PEG inside the lifted ``Z x Z`` block.

    QC lifting restricts each base edge to a circulant permutation.  This helper
    keeps the same protograph semantics but removes the circulant restriction:
    for a base entry ``mult``, every variable copy in column group ``j`` gets
    exactly ``mult`` edges into check group ``i``, and every check copy in that
    row group receives exactly ``mult`` edges from this column group.  Edges are
    selected one at a time by a PEG distance rule inside the current global
    Tanner graph, with row-degree and N4 tie-breaks.
    """

    if mult <= 0:
        return
    if mult > z:
        raise ValueError(f"block_peg requires base entry <= Z for binary H, got mult={mult}, Z={z}")

    var_nodes = [j * z + a for a in range(z)]
    check_nodes = [i * z + a for a in range(z)]
    var_rem = {v: mult for v in var_nodes}
    check_rem = {c: mult for c in check_nodes}

    def _available_checks(v: int) -> list[int]:
        return [c for c in check_nodes if check_rem[c] > 0 and int(H[c, v].item()) == 0]

    total = mult * z
    for _edge_idx in range(total):
        active = [v for v in var_nodes if var_rem[v] > 0]
        if not active:
            break
        cand_by_var = [(len(_available_checks(v)), rng.random(), v) for v in active]
        cand_by_var = [x for x in cand_by_var if x[0] > 0]
        if not cand_by_var:
            raise RuntimeError(
                "block_peg got stuck: no valid check copy remains for an active variable copy"
            )
        _num_choices, _tie, var = min(cand_by_var)
        checks = _available_checks(var)

        scored: list[tuple[tuple[float, float, float, float], int]] = []
        for check in checks:
            dist = _check_to_var_distance(H, check=check, var=var)
            capped = 10_000.0 if math.isinf(dist) else float(dist)
            trial = H.clone()
            trial[check, var] = 1
            n4 = float(count_4_cycles(trial.unsqueeze(0)).item())
            # Prefer farthest PEG expansion, then balanced global check degree,
            # then fewer 4-cycles.  The final random value avoids deterministic
            # column-copy artifacts when everything ties.
            global_check_deg = float(H[check].sum().item())
            scored.append(((capped, -global_check_deg, -n4, rng.random()), check))
        _score, check_sel = max(scored)
        H[check_sel, var] = 1
        var_rem[var] -= 1
        check_rem[check_sel] -= 1

    if any(v != 0 for v in var_rem.values()) or any(c != 0 for c in check_rem.values()):
        raise RuntimeError("block_peg failed to satisfy all local row/column block degrees")


def lift_base_matrix(B: Tensor, *, z: int, seed: int, device: torch.device, mode: str) -> Tensor:
    B_cpu = B.detach().to("cpu", dtype=torch.int64)
    mb, nb = int(B_cpu.shape[0]), int(B_cpu.shape[1])
    H = torch.zeros((mb * z, nb * z), dtype=torch.int64)
    rng = random.Random(seed)
    for i in range(mb):
        for j in range(nb):
            mult = int(B_cpu[i, j].item())
            if mode == "block_peg":
                _block_peg_place_cell_(H, i=i, j=j, z=z, mult=mult, rng=rng)
                continue
            used_shifts: set[int] = set()
            for _ in range(mult):
                if z <= 1:
                    shift = 0
                else:
                    choices = [s for s in range(z) if s not in used_shifts]
                    if not choices:
                        choices = list(range(z))
                    if mode == "random":
                        shift = rng.choice(choices)
                    elif mode == "greedy_n4":
                        best: list[tuple[float, int]] = []
                        for s in choices:
                            trial = H.clone()
                            _add_lifted_permutation_(trial, i=i, j=j, z=z, shift=s)
                            score = float(count_4_cycles(trial.unsqueeze(0)).item())
                            best.append((score, s))
                        lo = min(x[0] for x in best)
                        tied = [s for score, s in best if abs(score - lo) <= 1e-12]
                        shift = rng.choice(tied)
                    elif mode == "peg":
                        adj = _adjacency_lists(H)
                        scored = [
                            (_peg_shift_score(H, i=i, j=j, z=z, shift=s, adj=adj), s)
                            for s in choices
                        ]
                        best_score = max(score for score, _s in scored)
                        tied = [s for score, s in scored if score == best_score]
                        shift = rng.choice(tied)
                    elif mode == "ace_peg":
                        adj = _adjacency_lists(H)
                        scored = [
                            (_ace_peg_shift_score(H, i=i, j=j, z=z, shift=s, adj=adj), s)
                            for s in choices
                        ]
                        best_score = max(score for score, _s in scored)
                        tied = [s for score, s in scored if score == best_score]
                        shift = rng.choice(tied)
                    else:
                        raise ValueError(f"unknown lift mode {mode!r}")
                used_shifts.add(shift)
                _add_lifted_permutation_(H, i=i, j=j, z=z, shift=shift)
    return H.to(device=device)


def build_irregular_peg_batch(
    *,
    m: int,
    n: int,
    degrees: list[int],
    count: int,
    seed: int,
    device: torch.device,
) -> Tensor:
    return torch.stack(
        [
            peg_construct_irregular(
                m,
                n,
                degrees,
                seed=seed + i,
                device=device,
                order_by_degree=True,
            )
            for i in range(count)
        ],
        dim=0,
    ).to(device=device, dtype=torch.int64)


@torch.no_grad()
def evaluate_terminal_bler(
    H: Tensor,
    reward: RayleighPrefixBLERReward,
    *,
    require_full_rank: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate BLER only on codes in the benchmark's feasible set.

    A rank-deficient parity-check matrix defines a different code dimension, so
    its BLER is not comparable at the nominal ``(n-m)/n`` rate.  Under the
    strict contract these entries remain NaN and never reach the MC evaluator.
    """
    rank = batch_gf2_rank(H)
    valid = rank == H.shape[-2]
    if not require_full_rank:
        return reward.bler(H), torch.ones_like(valid, dtype=torch.bool), rank
    bler = torch.full((H.shape[0],), float("nan"), dtype=torch.float32, device=H.device)
    if bool(valid.any().item()):
        bler[valid] = reward.bler(H[valid])
    return bler, valid, rank


def terminal_log_reward(
    bler: Tensor,
    valid: Tensor,
    *,
    reward_tau: Tensor | float,
    floor: float,
    invalid_log_reward: float,
) -> Tensor:
    """Map feasible BLER to log reward and invalid codes to epsilon support."""
    tau = torch.as_tensor(reward_tau, dtype=torch.float32, device=bler.device)
    if tau.ndim == 0:
        tau = tau.expand_as(bler)
    else:
        tau = tau.reshape(-1)
        if tau.numel() != bler.numel():
            raise ValueError("reward_tau must be scalar or have one value per code")
    out = torch.full_like(bler, float(invalid_log_reward), dtype=torch.float32)
    if bool(valid.any().item()):
        out[valid] = -torch.log(bler[valid].clamp_min(float(floor))) / tau[valid]
    return out


@torch.no_grad()
def summarize_H(
    H: Tensor,
    reward: RayleighPrefixBLERReward,
    cfg: RayleighLowIterConfig,
    *,
    include_structure: bool = True,
    require_full_rank: bool = False,
) -> dict[str, float]:
    bler, valid, rank = evaluate_terminal_bler(
        H,
        reward,
        require_full_rank=require_full_rank,
    )
    valid_bler = bler[valid]
    if include_structure:
        n4 = count_4_cycles(H).to(torch.float32)
        n6 = count_6_cycles(H).to(torch.float32)
        col_deg = H.sum(dim=1).to(torch.float32)
        fr = float((rank == H.shape[-2]).to(torch.float32).mean().item())
        rank_def = float((H.shape[-2] - rank.to(torch.float32)).clamp(min=0).mean().item())
        mean_n4 = float(n4.mean().item())
        mean_n6 = float(n6.mean().item())
        mean_col_deg = float(col_deg.mean().item())
        std_col_deg = float(col_deg.std(unbiased=False).item())
    else:
        fr = float("nan")
        rank_def = float("nan")
        mean_n4 = float("nan")
        mean_n6 = float("nan")
        mean_col_deg = float("nan")
        std_col_deg = float("nan")
    if valid_bler.numel() == 0:
        return {
            "count": int(H.shape[0]),
            "valid_count": 0,
            "invalid_count": int(H.shape[0]),
            "valid_frac": 0.0,
            "mean_bler": float("nan"),
            "best_bler": float("nan"),
            "worst_bler": float("nan"),
            "std_bler": float("nan"),
            "median_bler": float("nan"),
            "p05_bler": float("nan"),
            "p10_bler": float("nan"),
            "p25_bler": float("nan"),
            "p50_bler": float("nan"),
            "p75_bler": float("nan"),
            "p90_bler": float("nan"),
            "p95_bler": float("nan"),
            "top10_mean_bler": float("nan"),
            "bottom10_mean_bler": float("nan"),
            "mean_log_reward": float("nan"),
            "fr": fr,
            "rank_def": rank_def,
            "mean_n4": mean_n4,
            "mean_n6": mean_n6,
            "mean_col_deg": mean_col_deg,
            "std_col_deg": std_col_deg,
        }
    sorted_bler = torch.sort(valid_bler).values
    tail_k = min(10, int(sorted_bler.numel()))
    top10_mean = (
        sorted_bler[:tail_k].mean()
        if tail_k > 0
        else torch.tensor(float("nan"), device=bler.device)
    )
    bottom10_mean = (
        sorted_bler[-tail_k:].mean()
        if tail_k > 0
        else torch.tensor(float("nan"), device=bler.device)
    )
    q05 = torch.quantile(valid_bler, 0.05)
    q10 = torch.quantile(valid_bler, 0.10)
    q25 = torch.quantile(valid_bler, 0.25)
    q50 = torch.quantile(valid_bler, 0.50)
    q75 = torch.quantile(valid_bler, 0.75)
    q90 = torch.quantile(valid_bler, 0.90)
    q95 = torch.quantile(valid_bler, 0.95)
    return {
        "count": int(H.shape[0]),
        "valid_count": int(valid.sum().item()),
        "invalid_count": int((~valid).sum().item()),
        "valid_frac": float(valid.to(torch.float32).mean().item()),
        "mean_bler": float(valid_bler.mean().item()),
        "best_bler": float(valid_bler.min().item()),
        "worst_bler": float(valid_bler.max().item()),
        "std_bler": float(valid_bler.std(unbiased=False).item()),
        "median_bler": float(q50.item()),
        "p05_bler": float(q05.item()),
        "p10_bler": float(q10.item()),
        "p25_bler": float(q25.item()),
        "p50_bler": float(q50.item()),
        "p75_bler": float(q75.item()),
        "p90_bler": float(q90.item()),
        "p95_bler": float(q95.item()),
        "top10_mean_bler": float(top10_mean.item()),
        "bottom10_mean_bler": float(bottom10_mean.item()),
        "mean_log_reward": float(
            (-torch.log(valid_bler.clamp_min(cfg.floor())) / cfg.reward_tau).mean().item()
        ),
        "fr": fr,
        "rank_def": rank_def,
        "mean_n4": mean_n4,
        "mean_n6": mean_n6,
        "mean_col_deg": mean_col_deg,
        "std_col_deg": std_col_deg,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_config(path: Path, args: argparse.Namespace) -> None:
    data = {}
    for k, v in vars(args).items():
        data[k] = str(v) if isinstance(v, Path) else v
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


@torch.no_grad()
def awgn_low_iter_bler_batch(
    H_batch: Tensor,
    cfg: RayleighLowIterConfig,
    *,
    h_chunk_size: int = 32,
    trial_chunk_size: int = 0,
    generator: torch.Generator | None = None,
    codeword_cache: _MatrixLRU | None = None,
    common_noise: Tensor | None = None,
    use_common_random: bool = False,
) -> Tensor:
    """AWGN counterpart to the Rayleigh low-iteration BP evaluator.

    This intentionally mirrors :func:`rayleigh_low_iter_bler_batch` so the
    protograph crossover map can swap only the channel law while keeping random
    codewords, BP settings, chunking, and generator-matrix caching aligned.
    """

    H_batch = (H_batch == 1).to(torch.int64)
    B, _m, _n = H_batch.shape
    out = torch.empty(B, dtype=torch.float32, device=H_batch.device)
    sigma = snr_db_to_sigma(cfg.snr_db, rate=cfg.rate)
    bp_cfg = BPConfig(
        variant=cfg.bp_variant,
        max_iter=cfg.bp_max_iter,
        alpha=cfg.bp_alpha,
        beta=cfg.bp_beta,
        early_stop=cfg.early_stop,
    )
    h_chunk = max(1, int(h_chunk_size))
    trial_chunk = cfg.n_trials if trial_chunk_size <= 0 else max(1, int(trial_chunk_size))
    if common_noise is None and use_common_random:
        common_noise = torch.randn(
            (cfg.n_trials, _n),
            generator=generator,
            dtype=torch.float32,
            device=H_batch.device,
        )
    for s in range(0, B, h_chunk):
        e = min(B, s + h_chunk)
        Hc = H_batch[s:e]
        prepared = _prepare_bp_batched_h_fast(Hc)
        err = torch.zeros((e - s,), dtype=torch.float32, device=H_batch.device)
        seen = 0
        for ts in range(0, cfg.n_trials, trial_chunk):
            te = min(cfg.n_trials, ts + trial_chunk)
            tc = te - ts
            bits_tx = _sample_bits_for_batch(
                Hc,
                tc,
                cfg.random_codewords,
                generator,
                codeword_cache=codeword_cache,
            )
            if common_noise is None:
                llr = awgn_bpsk(bits_tx, sigma=sigma, generator=generator).llr
            else:
                x = 1.0 - 2.0 * bits_tx.to(torch.float32)
                noise = (
                    common_noise[ts:te].unsqueeze(0).to(device=bits_tx.device, dtype=torch.float32)
                )
                llr = 2.0 * (x + sigma * noise) / (sigma**2)
            decoded, _success = bp_decode_batched_h(
                Hc,
                llr,
                bp_cfg,
                prepared_edges=prepared,
            )
            block_error = (decoded.to(torch.int64) != bits_tx).any(dim=-1)
            err += block_error.to(torch.float32).sum(dim=-1)
            seen += tc
        out[s:e] = err / max(1, seen)
    return out


class AWGNPrefixBLERReward:
    def __init__(
        self,
        cfg: RayleighLowIterConfig,
        *,
        h_chunk_size: int,
        trial_chunk_size: int,
        codeword_cache_capacity: int,
        use_common_random: bool,
        generator: torch.Generator | None,
    ):
        self.cfg = cfg
        self.h_chunk_size = int(h_chunk_size)
        self.trial_chunk_size = int(trial_chunk_size)
        self.generator = generator
        self.use_common_random = bool(use_common_random)
        self._codeword_cache = _MatrixLRU(codeword_cache_capacity)
        self._common_noise: Tensor | None = None

    def refresh_common_samples(self) -> None:
        self._common_noise = None

    def _samples_for(self, H: Tensor) -> Tensor | None:
        if not self.use_common_random:
            return None
        n = int(H.shape[-1])
        if self._common_noise is None or tuple(self._common_noise.shape) != (self.cfg.n_trials, n):
            self._common_noise = torch.randn(
                (self.cfg.n_trials, n),
                generator=self.generator,
                dtype=torch.float32,
                device=H.device,
            )
        return self._common_noise

    @torch.no_grad()
    def bler(self, state) -> Tensor:
        H = state_to_binary_H(state)
        return awgn_low_iter_bler_batch(
            H,
            self.cfg,
            h_chunk_size=self.h_chunk_size,
            trial_chunk_size=self.trial_chunk_size,
            generator=self.generator,
            codeword_cache=self._codeword_cache,
            common_noise=self._samples_for(H),
        )

    @torch.no_grad()
    def log_reward(self, state) -> Tensor:
        bler = self.bler(state)
        return -torch.log(bler.clamp_min(self.cfg.floor())) / float(self.cfg.reward_tau)

    def close(self) -> None:
        return None


def make_reward(
    args: argparse.Namespace, cfg: RayleighLowIterConfig, *, device: torch.device, seed: int
):
    gen = torch.Generator(device=device).manual_seed(seed)
    if args.channel == "awgn":
        return AWGNPrefixBLERReward(
            cfg,
            h_chunk_size=args.h_chunk_size,
            trial_chunk_size=args.trial_chunk_size,
            codeword_cache_capacity=args.codeword_cache_capacity,
            use_common_random=args.common_random
            or getattr(args, "fresh_batch_common_random", False),
            generator=gen,
        )
    return RayleighPrefixBLERReward(
        cfg,
        h_chunk_size=args.h_chunk_size,
        trial_chunk_size=args.trial_chunk_size,
        backend=args.reward_backend,
        cache_capacity=args.cache_capacity,
        codeword_cache_capacity=args.codeword_cache_capacity,
        use_common_random=args.common_random or getattr(args, "fresh_batch_common_random", False),
        generator=gen,
    )
