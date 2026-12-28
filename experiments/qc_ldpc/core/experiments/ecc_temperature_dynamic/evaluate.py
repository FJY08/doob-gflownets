"""Independent, budget-matched candidate selection; no invalid-draw refills."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from policy import DynamicPolicy


def load_policy(path, device):
    state = torch.load(path, map_location=device, weights_only=False)
    cfg = state["config"]
    legacy = "policy_state_dict" in state
    method = "gfn" if legacy else cfg["method"]
    width = cfg.get("hidden_dim", 128) if legacy else cfg["width"]
    policy = DynamicPolicy(
        method, width, int(cfg.get("seed", 71)), c0_basis=cfg.get("c0_basis")
    ).to(device)
    weights = state["policy_state_dict"] if legacy else state["policy"]
    if method == "c0":
        weights = dict(weights)
        # Stage-one checkpoints predate the explicit width buffer and use the
        # original formula. Never infer missing widths for a custom dictionary.
        if "basis_width" not in weights and cfg.get("c0_basis") is None:
            weights["basis_width"] = policy.basis_width
        for key in ("mu", "basis_width"):
            if key not in weights or not torch.equal(weights[key].to(device), getattr(policy, key)):
                raise ValueError(f"Checkpoint C0 {key} disagrees with its saved geometry")
    # Only inactive legacy modules are omitted. Every active tensor is required.
    policy.load_state_dict({key: weights[key] for key in policy.state_dict()}, strict=True)
    policy.eval()

    def json_config(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {k: json_config(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_config(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    return policy, json_config(cfg), int(state["step"]) + int(legacy)


def first_unique_valid(H, valid):
    seen, keep = set(), []
    for i, h in enumerate(H.detach().cpu().to(torch.uint8)):
        if not bool(valid[i]):
            continue
        key = h.numpy().tobytes()
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return keep
