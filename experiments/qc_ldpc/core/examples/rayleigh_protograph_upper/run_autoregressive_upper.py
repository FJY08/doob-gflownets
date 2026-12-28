from __future__ import annotations

import csv
import itertools
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

try:
    import numpy as np
except Exception:  # pragma: no cover - numpy is optional for this script.
    np = None

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_redline import (  # noqa: E402
    lift_base_matrix,
)


def order_base_degrees(base_degrees: list[int], mode: str) -> list[int]:
    if mode == "sorted":
        return list(base_degrees)
    if mode == "high_first":
        return sorted(base_degrees, reverse=True)
    if mode == "interleave":
        groups: dict[int, list[int]] = {}
        for d in base_degrees:
            groups.setdefault(int(d), []).append(int(d))
        out: list[int] = []
        keys = sorted(groups, reverse=True)
        while any(groups.values()):
            for k in keys:
                if groups[k]:
                    out.append(groups[k].pop())
        return out
    raise ValueError(f"unknown degree order {mode!r}")


def action_masks_for_degrees(
    mb: int, degrees: list[int], device: torch.device
) -> dict[int, Tensor]:
    out: dict[int, Tensor] = {}
    for d in sorted(set(int(x) for x in degrees)):
        masks = []
        for rows in itertools.combinations(range(mb), d):
            mask = torch.zeros(mb, dtype=torch.float32)
            mask[list(rows)] = 1.0
            masks.append(mask)
        out[d] = torch.stack(masks, dim=0).to(device=device)
    return out


def parse_int_list(text: str) -> list[int]:
    vals = [int(x.strip()) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError("expected at least one integer")
    return vals


def parse_optional_float_values(text: str | None) -> list[float]:
    raw = str(text or "").strip()
    if not raw:
        return []
    if raw.startswith("file:"):
        path = Path(raw[5:]).expanduser()
        if path.suffix.lower() == ".csv":
            with path.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None:
                    return []
                field = "u_k" if "u_k" in reader.fieldnames else reader.fieldnames[-1]
                return [float(row[field]) for row in reader if str(row.get(field, "")).strip()]
        raw = path.read_text(encoding="utf-8")
    compact = raw.replace("\n", ",").replace(";", ",").replace(" ", ",")
    return [float(x.strip()) for x in compact.split(",") if x.strip()]


def stability_score_from_counts(*, k2: Tensor, total_edges: Tensor, mb: int, bhat: float) -> Tensor:
    total = total_edges.to(dtype=torch.float32).clamp_min(1.0)
    lam2 = (2.0 * k2.to(dtype=torch.float32)) / total
    rho_prime = (total / max(1, int(mb)) - 1.0).clamp_min(0.0)
    return lam2 * rho_prime * float(bhat)


def sparsemax(logits: Tensor, dim: int = -1) -> Tensor:
    z = logits - logits.max(dim=dim, keepdim=True).values
    z_sorted = torch.sort(z, dim=dim, descending=True).values
    k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype)
    view = [1] * z.ndim
    view[dim] = -1
    k = k.view(view)
    z_cumsum = z_sorted.cumsum(dim)
    support = 1 + k * z_sorted > z_cumsum
    k_z = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = (z_cumsum.gather(dim, k_z - 1) - 1) / k_z.to(dtype=z.dtype)
    return torch.clamp(z - tau, min=0.0)


def entmax15_bisect(logits: Tensor, dim: int = -1, n_iter: int = 32) -> Tensor:
    z = logits - logits.max(dim=dim, keepdim=True).values
    tau_lo = z.min(dim=dim, keepdim=True).values - 2.0
    tau_hi = z.max(dim=dim, keepdim=True).values
    for _ in range(int(n_iter)):
        tau = (tau_lo + tau_hi) * 0.5
        p = torch.clamp(0.5 * (z - tau), min=0.0).pow(2)
        too_large = p.sum(dim=dim, keepdim=True) > 1.0
        tau_lo = torch.where(too_large, tau, tau_lo)
        tau_hi = torch.where(too_large, tau_hi, tau)
    tau = tau_lo
    p = torch.clamp(0.5 * (z - tau), min=0.0).pow(2)
    return p


def _renormalize_prob_rows(p: Tensor, dim: int = -1) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    row_sum = p.sum(dim=dim, keepdim=True)
    finite = torch.isfinite(p).all(dim=dim, keepdim=True)
    valid = finite & torch.isfinite(row_sum) & (row_sum > 0)
    safe = torch.where(valid, p / row_sum.clamp_min(1e-30), torch.zeros_like(p))
    fallback_idx = p.argmax(dim=dim, keepdim=True)
    fallback = torch.zeros_like(p).scatter_(dim, fallback_idx, 1.0)
    out = torch.where(valid, safe, fallback)
    renorm_error = (out.sum(dim=dim) - 1.0).abs()
    invalid = ~valid.squeeze(dim)
    fallback_mask = invalid
    return out, invalid, fallback_mask, renorm_error


def probability_map_from_logits(logits: Tensor, mode: str) -> tuple[Tensor, dict[str, Tensor]]:
    mode = str(mode)
    if mode == "softmax":
        p = torch.softmax(logits, dim=-1)
    elif mode == "sparsemax":
        p = sparsemax(logits, dim=-1)
    elif mode == "entmax15":
        p = entmax15_bisect(logits, dim=-1)
    else:
        raise ValueError(f"unknown ttb_weight_map {mode!r}")
    p, invalid, fallback, renorm_error = _renormalize_prob_rows(p, dim=-1)
    return p, {
        "invalid_row": invalid,
        "fallback_row": fallback,
        "renorm_error": renorm_error,
    }


def log_laplace_from_probs(p: Tensor, e: Tensor, delta: Tensor) -> tuple[Tensor, Tensor]:
    neg_inf = torch.full_like(p, -float("inf"))
    log_p_safe = p.clamp_min(torch.finfo(p.dtype).tiny).log()
    log_p = torch.where(p > 0, log_p_safe, neg_inf)
    shifted = log_p + delta * e
    q = torch.logsumexp(shifted, dim=-1)
    tilted_logp = shifted - q.unsqueeze(-1)
    tilted_p = torch.where(p > 0, tilted_logp.exp(), torch.zeros_like(p))
    tilted_sum = tilted_p.sum(dim=-1, keepdim=True)
    tilted_p = torch.where(tilted_sum > 0, tilted_p / tilted_sum.clamp_min(1e-30), tilted_p)
    slope = (tilted_p * e).sum(dim=-1)
    return q, slope


def log_laplace_from_logits(
    alpha: Tensor,
    e: Tensor,
    delta: Tensor,
    *,
    output_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Canonical logit-domain mass-only decoder.

    Q(t) = logsumexp(alpha + t e) - logsumexp(alpha).  The backward path is
    bounded by two softmaxes in alpha-space, avoiding sparse-probability
    boundary logs in production training.
    """
    out_dtype = alpha.dtype if output_dtype is None else output_dtype
    alpha64 = alpha.to(dtype=torch.float64)
    e64 = e.to(dtype=torch.float64)
    delta64 = delta.to(dtype=torch.float64)
    z0 = alpha64
    zt = alpha64 + delta64 * e64
    lse0 = torch.logsumexp(z0, dim=-1)
    lset = torch.logsumexp(zt, dim=-1)
    q64 = lset - lse0
    p0 = torch.softmax(z0, dim=-1)
    pt = torch.softmax(zt, dim=-1)
    slope64 = (pt * e64).sum(dim=-1)
    jac_abs_max = (pt - p0).abs().amax(dim=-1)
    neff = 1.0 / pt.pow(2).sum(dim=-1).clamp_min(1e-300)
    stats = {
        "decoder_lse0": lse0.to(dtype=out_dtype),
        "decoder_lset": lset.to(dtype=out_dtype),
        "decoder_jac_alpha_abs_max": jac_abs_max.to(dtype=out_dtype),
        "tilted_dominant_mass": pt.amax(dim=-1).to(dtype=out_dtype),
        "tilted_neff": neff.to(dtype=out_dtype),
    }
    return q64.to(dtype=out_dtype), slope64.to(dtype=out_dtype), stats


def safe_log_probs_from_logits(
    logits: Tensor, *, temperature: float, mask: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Log-softmax with an emergency fallback for invalid rows.

    This is exactly `F.log_softmax(logits / temperature)` on ordinary finite
    rows.  The fallback only activates if a row has no finite allowed logit or
    the resulting probabilities are non-finite / sum to zero, which otherwise
    trips CUDA device-side asserts inside `torch.multinomial`.
    """
    temp = max(float(temperature), 1e-8)
    finite = torch.isfinite(logits)
    allowed = finite if mask is None else (mask.to(device=logits.device, dtype=torch.bool) & finite)
    neg_inf = torch.full_like(logits, -float("inf"))
    scaled = torch.where(allowed, logits / temp, neg_inf)
    row_has_allowed = allowed.any(dim=-1, keepdim=True)
    fallback_source = torch.where(finite, logits, torch.full_like(logits, -1.0e30))
    fallback_idx = fallback_source.argmax(dim=-1, keepdim=True)
    fallback_allowed = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, fallback_idx, True)
    scaled = torch.where(
        row_has_allowed, scaled, torch.where(fallback_allowed, torch.zeros_like(logits), neg_inf)
    )
    log_probs = F.log_softmax(scaled, dim=-1)
    probs = log_probs.exp()
    return log_probs, probs


def categorical_entropy(log_probs: Tensor, probs: Tensor) -> Tensor:
    """Entropy with the conventional zero contribution from zero-mass actions."""
    min_log = math.log(torch.finfo(log_probs.dtype).tiny)
    return -(probs * log_probs.clamp_min(min_log)).sum(dim=-1)


def uniform_mixture_behavior(
    probs: Tensor, epsilon: float, support: Tensor | None = None
) -> Tensor:
    """Mix a model policy with uniform mass over its finite-support actions."""

    eps = min(max(float(epsilon), 0.0), 1.0)
    if eps <= 0.0:
        return probs
    if support is None:
        support = probs > 0
    support = support.to(device=probs.device, dtype=torch.bool)
    uniform = support.to(dtype=probs.dtype) / support.sum(dim=-1, keepdim=True).clamp_min(1)
    return (1.0 - eps) * probs + eps * uniform


class AutoregressiveBaseColumnPolicy(nn.Module):
    def __init__(
        self,
        *,
        mb: int,
        nb: int,
        hidden_dim: int,
        state_mode: str = "row_load",
        graph_rounds: int = 2,
        variable_action_mode: str = "factorized",
        temperature_conditional: bool = False,
        temperature_conditioning_mode: str = "logit_scale",
        ttb_atom_count: int = 6,
        ttb_beta_ref: float = 100.0,
        ttb_atom_value_bound: float = 5.0,
        ttb_fixed_dictionary_values: str = "",
        ttb_reward_gauge_c: float = 0.0,
        ttb_logz_mode: str = "adapter",
        ttb_atom_support_mode: str = "free",
        ttb_weight_map: str = "softmax",
        ttb_spectral_encoder: str = "free_q",
    ):
        super().__init__()
        self.mb = int(mb)
        self.nb = int(nb)
        self.state_mode = str(state_mode)
        self.variable_action_mode = str(variable_action_mode)
        if self.variable_action_mode not in {"factorized", "joint"}:
            raise ValueError(f"unknown variable_action_mode {variable_action_mode!r}")
        self.temperature_conditional = bool(temperature_conditional)
        self.temperature_conditioning_mode = str(temperature_conditioning_mode)
        if self.temperature_conditioning_mode not in {
            "logit_scale",
            "ttb_atoms",
            "layer",
            "logit_layer",
        }:
            raise ValueError(
                f"unknown temperature_conditioning_mode {temperature_conditioning_mode!r}"
            )
        self.ttb_atom_count = int(ttb_atom_count)
        self.ttb_beta_ref = float(ttb_beta_ref)
        self.ttb_atom_value_bound = float(ttb_atom_value_bound)
        fixed_dictionary_values = parse_optional_float_values(ttb_fixed_dictionary_values)
        if fixed_dictionary_values:
            if len(fixed_dictionary_values) != self.ttb_atom_count:
                raise ValueError(
                    "--ttb-fixed-dictionary-values length mismatch: "
                    f"expected {self.ttb_atom_count}, got {len(fixed_dictionary_values)}"
                )
            for a, b in zip(fixed_dictionary_values, fixed_dictionary_values[1:]):
                if not float(a) < float(b):
                    raise ValueError("--ttb-fixed-dictionary-values must be strictly increasing")
        self.ttb_reward_gauge_c = float(ttb_reward_gauge_c)
        self.ttb_logz_mode = str(ttb_logz_mode)
        if self.ttb_logz_mode not in {"adapter", "anchored_root"}:
            raise ValueError(f"unknown ttb_logz_mode {ttb_logz_mode!r}")
        self.ttb_atom_support_mode = str(ttb_atom_support_mode)
        if self.ttb_atom_support_mode == "current":
            self.ttb_atom_support_mode = "free"
        if self.ttb_atom_support_mode not in {
            "free",
            "shared",
            "fixed",
            "fixed_dictionary",
            "location_scale",
        }:
            raise ValueError(f"unknown ttb_atom_support_mode {ttb_atom_support_mode!r}")
        self.ttb_weight_map = str(ttb_weight_map)
        if self.ttb_weight_map not in {"softmax", "entmax15", "sparsemax"}:
            raise ValueError(f"unknown ttb_weight_map {ttb_weight_map!r}")
        if self.ttb_atom_support_mode == "fixed_dictionary" and self.ttb_weight_map != "softmax":
            raise ValueError("fixed_dictionary TTB requires --ttb-weight-map softmax")
        self.ttb_spectral_encoder = str(ttb_spectral_encoder)
        if self.ttb_spectral_encoder not in {"free_q", "r3_sibling", "mass_only_fixed"}:
            raise ValueError(f"unknown ttb_spectral_encoder {ttb_spectral_encoder!r}")
        if self.ttb_spectral_encoder == "mass_only_fixed":
            if self.ttb_atom_support_mode != "fixed_dictionary":
                raise ValueError(
                    "mass_only_fixed requires --ttb-atom-support-mode fixed_dictionary"
                )
            if self.ttb_weight_map != "softmax":
                raise ValueError("mass_only_fixed requires --ttb-weight-map softmax")
        if self.state_mode not in {"row_load", "matrix", "graph"}:
            raise ValueError(f"unknown state_mode {state_mode!r}")
        self.logz = nn.Parameter(torch.tensor(0.0))
        self.logit_scale_net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.logz_net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.ttb_raw_dim = (
            self.ttb_atom_count
            if self.ttb_atom_support_mode == "fixed_dictionary"
            else 2 * self.ttb_atom_count
        )
        self.ttb_child_q_net = nn.Sequential(
            nn.Linear(2 * mb + 9, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.ttb_raw_dim),
        )
        self.ttb_r3_child_net = nn.Sequential(
            nn.Linear(2 * mb + 9, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.ttb_r3_state_net = nn.Sequential(
            nn.Linear(2 * mb + 9 + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.ttb_raw_dim),
        )
        self.ttb_mass_net = nn.Sequential(
            nn.Linear(2 * mb + 9, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.ttb_atom_count),
        )
        init_grid = torch.linspace(
            -1.0, 1.0, steps=max(self.ttb_atom_count, 1), dtype=torch.float32
        )
        self.register_buffer("ttb_atom_base_grid", init_grid)
        fixed_dictionary_tensor = (
            torch.tensor(fixed_dictionary_values, dtype=torch.float32)
            if fixed_dictionary_values
            else torch.empty(0, dtype=torch.float32)
        )
        self.register_buffer("ttb_fixed_dictionary_values", fixed_dictionary_tensor)
        self.ttb_shared_atom_raw = nn.Parameter(
            torch.linspace(-0.5, 0.5, steps=max(self.ttb_atom_count, 1))
        )
        nn.init.zeros_(self.ttb_child_q_net[-1].weight)
        nn.init.zeros_(self.ttb_child_q_net[-1].bias)
        nn.init.zeros_(self.ttb_r3_state_net[-1].weight)
        nn.init.zeros_(self.ttb_r3_state_net[-1].bias)
        nn.init.zeros_(self.ttb_mass_net[-1].weight)
        nn.init.zeros_(self.ttb_mass_net[-1].bias)
        nn.init.zeros_(self.logit_scale_net[-1].weight)
        nn.init.zeros_(self.logit_scale_net[-1].bias)
        nn.init.zeros_(self.logz_net[-1].weight)
        nn.init.zeros_(self.logz_net[-1].bias)
        self._register_load_state_dict_pre_hook(self._fill_missing_temperature_conditioning_state)
        state_extra = self.mb * self.nb if self.state_mode == "matrix" else 0
        feature_dim = 3 * mb + 5 + state_extra
        self.tau_action_net = nn.Sequential(
            nn.Linear(feature_dim + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.tau_degree_net = nn.Sequential(
            nn.Linear(mb + 8 + state_extra + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.tau_action_net[-1].weight)
        nn.init.zeros_(self.tau_action_net[-1].bias)
        nn.init.zeros_(self.tau_degree_net[-1].weight)
        nn.init.zeros_(self.tau_degree_net[-1].bias)
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.graph_hidden_dim = int(hidden_dim)
        self.graph_rounds = max(1, int(graph_rounds))
        if self.state_mode == "graph":
            self.check_in = nn.Linear(4, hidden_dim)
            self.var_in = nn.Linear(4, hidden_dim)
            self.check_update = nn.Linear(2 * hidden_dim, hidden_dim)
            self.var_update = nn.Linear(2 * hidden_dim, hidden_dim)
            self.graph_degree_net = nn.Sequential(
                nn.Linear(hidden_dim + 8, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.graph_action_net = nn.Sequential(
                nn.Linear(3 * hidden_dim + 7, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.graph_tau_action_net = nn.Sequential(
                nn.Linear(3 * hidden_dim + 7 + 2, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.graph_tau_degree_net = nn.Sequential(
                nn.Linear(hidden_dim + 8 + 2, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
            nn.init.zeros_(self.graph_tau_action_net[-1].weight)
            nn.init.zeros_(self.graph_tau_action_net[-1].bias)
            nn.init.zeros_(self.graph_tau_degree_net[-1].weight)
            nn.init.zeros_(self.graph_tau_degree_net[-1].bias)
            self.graph_flow_net = nn.Sequential(
                nn.Linear(hidden_dim + 4, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
        flow_feature_dim = 2 * mb + 4 + state_extra
        self.degree_net = nn.Sequential(
            nn.Linear(mb + 8 + state_extra, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.flow_net = nn.Sequential(
            nn.Linear(flow_feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def _fill_missing_temperature_conditioning_state(
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Older checkpoints predate Logit-GFN temperature conditioning.
        # Fill the new zero-initialized adapters so strict loads remain usable.
        del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        current = self.state_dict()
        for name in current:
            if (
                name.startswith("logit_scale_net.")
                or name.startswith("logz_net.")
                or name.startswith("ttb_child_q_net.")
                or name.startswith("ttb_r3_child_net.")
                or name.startswith("ttb_r3_state_net.")
                or name.startswith("ttb_mass_net.")
                or name.startswith("tau_action_net.")
                or name.startswith("tau_degree_net.")
                or name.startswith("graph_tau_action_net.")
                or name.startswith("graph_tau_degree_net.")
            ):
                key = prefix + name
                if key not in state_dict:
                    state_dict[key] = current[name].detach().clone()
        for name in ("ttb_atom_base_grid", "ttb_fixed_dictionary_values", "ttb_shared_atom_raw"):
            key = prefix + name
            if key not in state_dict:
                state_dict[key] = current[name].detach().clone()

    def policy_parameters(self) -> list[nn.Parameter]:
        params = list(self.net.parameters())
        params += list(self.degree_net.parameters())
        if self.temperature_conditional and self.temperature_conditioning_mode in {
            "logit_scale",
            "logit_layer",
        }:
            params += list(self.logit_scale_net.parameters())
        if self.temperature_conditional and self.temperature_conditioning_mode in {
            "layer",
            "logit_layer",
        }:
            params += list(self.tau_action_net.parameters())
            params += list(self.tau_degree_net.parameters())
            if self.state_mode == "graph":
                params += list(self.graph_tau_action_net.parameters())
                params += list(self.graph_tau_degree_net.parameters())
        if self.temperature_conditional and self.temperature_conditioning_mode == "ttb_atoms":
            if self.ttb_spectral_encoder == "mass_only_fixed":
                params += list(self.ttb_mass_net.parameters())
            elif self.ttb_spectral_encoder == "r3_sibling":
                params += list(self.ttb_r3_child_net.parameters())
                params += list(self.ttb_r3_state_net.parameters())
            else:
                params += list(self.ttb_child_q_net.parameters())
            if self.ttb_atom_support_mode == "shared":
                params.append(self.ttb_shared_atom_raw)
        if self.state_mode == "graph":
            params += list(self.check_in.parameters())
            params += list(self.var_in.parameters())
            params += list(self.check_update.parameters())
            params += list(self.var_update.parameters())
            params += list(self.graph_degree_net.parameters())
            params += list(self.graph_action_net.parameters())
        return params

    def flow_parameters(self) -> list[nn.Parameter]:
        if self.state_mode == "graph":
            return list(self.graph_flow_net.parameters())
        return list(self.flow_net.parameters())

    def logz_parameters(self) -> list[nn.Parameter]:
        params = [self.logz]
        if self.temperature_conditional and self.ttb_logz_mode != "anchored_root":
            params += list(self.logz_net.parameters())
        return params

    def _tau_vector(
        self,
        reward_tau: Tensor | float | None,
        batch_size: int,
        device: torch.device,
        *,
        dtype: torch.dtype,
    ) -> Tensor | None:
        if not self.temperature_conditional:
            return None
        if reward_tau is None:
            raise ValueError("temperature-conditional policy requires reward_tau")
        tau = torch.as_tensor(reward_tau, dtype=dtype, device=device)
        if tau.ndim == 0:
            tau = tau.expand(batch_size)
        tau = tau.reshape(-1)
        if int(tau.numel()) != int(batch_size):
            raise ValueError(
                f"reward_tau has {tau.numel()} entries, expected batch_size={batch_size}"
            )
        tau_floor = 1e-300 if dtype == torch.float64 else 1e-8
        return tau.clamp_min(tau_floor)

    def _tau_features(
        self, reward_tau: Tensor | float | None, batch_size: int, device: torch.device
    ) -> Tensor | None:
        tau = self._tau_vector(reward_tau, batch_size, device, dtype=torch.float32)
        if tau is None:
            return None
        log_tau = torch.log(tau)
        log_beta = -log_tau
        return torch.stack([log_tau, log_beta], dim=-1)

    def logit_scale(
        self, reward_tau: Tensor | float | None, *, batch_size: int, device: torch.device
    ) -> Tensor | None:
        features = self._tau_features(reward_tau, batch_size, device)
        if features is None:
            return None
        raw = self.logit_scale_net(features).squeeze(-1).clamp(-5.0, 5.0)
        return torch.exp(raw).clamp_min(1e-4)

    def logz_value(
        self, reward_tau: Tensor | float | None, *, batch_size: int, device: torch.device
    ) -> Tensor:
        if (
            self.temperature_conditional
            and self.temperature_conditioning_mode == "ttb_atoms"
            and self.ttb_logz_mode == "anchored_root"
        ):
            return self.logz + self.ttb_root_q(reward_tau, batch_size=batch_size, device=device)
        features = self._tau_features(reward_tau, batch_size, device)
        if features is None:
            return self.logz.expand(batch_size)
        return self.logz + self.logz_net(features).squeeze(-1)

    def scale_logits(self, logits: Tensor, reward_tau: Tensor | float | None) -> Tensor:
        if not self.temperature_conditional or self.temperature_conditioning_mode not in {
            "logit_scale",
            "logit_layer",
        }:
            return logits
        batch_size = int(logits.shape[0])
        scale = self.logit_scale(reward_tau, batch_size=batch_size, device=logits.device)
        if scale is None:
            return logits
        return logits / scale.view(batch_size, *([1] * (logits.ndim - 1)))

    def _temperature_layer_enabled(self) -> bool:
        return self.temperature_conditional and self.temperature_conditioning_mode in {
            "layer",
            "logit_layer",
        }

    def _append_tau_features(self, features: Tensor, reward_tau: Tensor | float | None) -> Tensor:
        tau_features = self._tau_features(reward_tau, int(features.shape[0]), features.device)
        if tau_features is None:
            return features
        tau_features = tau_features.to(dtype=features.dtype)
        view_shape = (int(features.shape[0]),) + (1,) * (features.ndim - 2) + (2,)
        expand_shape = tuple(features.shape[:-1]) + (2,)
        return torch.cat([features, tau_features.view(view_shape).expand(expand_shape)], dim=-1)

    def _tau_action_correction(
        self, features: Tensor, reward_tau: Tensor | float | None, *, graph: bool
    ) -> Tensor:
        if not self._temperature_layer_enabled():
            return torch.zeros(features.shape[:-1], dtype=features.dtype, device=features.device)
        with_tau = self._append_tau_features(features, reward_tau)
        net = self.graph_tau_action_net if graph else self.tau_action_net
        return net(with_tau).squeeze(-1)

    def _tau_degree_correction(
        self, features: Tensor, reward_tau: Tensor | float | None, *, graph: bool
    ) -> Tensor:
        if not self._temperature_layer_enabled():
            return torch.zeros(features.shape[:-1], dtype=features.dtype, device=features.device)
        with_tau = self._append_tau_features(features, reward_tau)
        net = self.graph_tau_degree_net if graph else self.tau_degree_net
        return net(with_tau).squeeze(-1)

    @staticmethod
    def _tau_for_decision(
        reward_tau: Tensor | float | None, decision_idx: int
    ) -> Tensor | float | None:
        if isinstance(reward_tau, Tensor) and reward_tau.ndim == 2:
            idx = min(max(int(decision_idx), 0), int(reward_tau.shape[1]) - 1)
            return reward_tau[:, idx]
        return reward_tau

    def _ttb_raw_from_features(self, features: Tensor, ref_logits: Tensor | None = None) -> Tensor:
        if self.ttb_spectral_encoder == "mass_only_fixed":
            return self.ttb_mass_net(features)
        if self.ttb_spectral_encoder == "r3_sibling" and ref_logits is not None:
            ref_probs = torch.softmax(ref_logits.detach(), dim=-1)
            child_h = self.ttb_r3_child_net(features)
            sibling_summary = (ref_probs.unsqueeze(-1) * child_h).sum(dim=-2, keepdim=True)
            sibling_summary = sibling_summary.expand_as(child_h)
            return self.ttb_r3_state_net(torch.cat([features, sibling_summary], dim=-1))
        return self.ttb_child_q_net(features)

    def _ttb_fixed_support_like(self, like: Tensor) -> Tensor:
        if self.ttb_fixed_dictionary_values.numel() > 0:
            fixed = self.ttb_fixed_dictionary_values.to(device=like.device, dtype=like.dtype)
            fixed = fixed - float(self.ttb_reward_gauge_c)
        else:
            grid = self.ttb_atom_base_grid.to(device=like.device, dtype=like.dtype)
            fixed = float(self.ttb_atom_value_bound) * grid - float(self.ttb_reward_gauge_c)
        return fixed.view(*([1] * (like.ndim - 1)), self.ttb_atom_count).expand_as(like)

    def _ttb_logits_and_support_from_features(
        self,
        features: Tensor,
        ref_logits: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        raw = self._ttb_raw_from_features(features, ref_logits=ref_logits)
        if self.ttb_atom_support_mode == "fixed_dictionary":
            log_w = raw
            return log_w, self._ttb_fixed_support_like(log_w)
        log_w, raw_e = raw.split(self.ttb_atom_count, dim=-1)
        return log_w, self._ttb_atom_energy_support(raw_e)

    def _ttb_q_from_features(
        self,
        features: Tensor,
        reward_tau: Tensor | float | None,
        ref_logits: Tensor | None = None,
    ) -> Tensor:
        return self._ttb_q_slope_from_features(features, reward_tau, ref_logits=ref_logits)[0]

    def _ttb_q_slope_from_features(
        self,
        features: Tensor,
        reward_tau: Tensor | float | None,
        ref_logits: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        q, slope, _stats = self._ttb_q_slope_stats_from_features(
            features, reward_tau, ref_logits=ref_logits
        )
        return q, slope

    def _ttb_q_slope_stats_from_features(
        self,
        features: Tensor,
        reward_tau: Tensor | float | None,
        ref_logits: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        if not self.temperature_conditional or self.temperature_conditioning_mode != "ttb_atoms":
            zero = torch.zeros(features.shape[:-1], dtype=features.dtype, device=features.device)
            return zero, zero, {}
        batch_size = int(features.shape[0])
        tau_features = self._tau_features(reward_tau, batch_size, features.device)
        if tau_features is None:
            zero = torch.zeros(features.shape[:-1], dtype=features.dtype, device=features.device)
            return zero, zero, {}
        tau = self._tau_vector(reward_tau, batch_size, features.device, dtype=torch.float64)
        if tau is None:
            zero = torch.zeros(features.shape[:-1], dtype=features.dtype, device=features.device)
            return zero, zero, {}
        beta = 1.0 / tau
        delta = (beta - float(self.ttb_beta_ref)).view(batch_size, *([1] * (features.ndim - 2)), 1)
        log_w, e = self._ttb_logits_and_support_from_features(features, ref_logits=ref_logits)
        if self.ttb_spectral_encoder == "mass_only_fixed":
            q, slope, decoder_stats = log_laplace_from_logits(
                log_w, e, delta, output_dtype=torch.float64
            )
            p = torch.softmax(log_w.detach(), dim=-1).to(dtype=features.dtype)
            prob_stats: dict[str, Tensor] = {
                "invalid_row": torch.zeros(log_w.shape[:-1], dtype=torch.bool, device=log_w.device),
                "fallback_row": torch.zeros(
                    log_w.shape[:-1], dtype=torch.bool, device=log_w.device
                ),
                "renorm_error": torch.zeros(
                    log_w.shape[:-1], dtype=features.dtype, device=log_w.device
                ),
                **decoder_stats,
            }
        else:
            p, prob_stats = probability_map_from_logits(log_w, self.ttb_weight_map)
            q, slope = log_laplace_from_probs(p, e, delta)
        active = p > 1e-6
        sorted_e = torch.sort(e, dim=-1).values
        margin = (
            (sorted_e[..., 1:] - sorted_e[..., :-1]).abs().amin(dim=-1)
            if self.ttb_atom_count > 1
            else torch.zeros_like(q)
        )
        if self.ttb_spectral_encoder == "mass_only_fixed":
            tilted_dominant = prob_stats["tilted_dominant_mass"]
            neff = prob_stats["tilted_neff"]
        else:
            neg_inf = torch.full_like(p, -float("inf"))
            log_p_safe = p.clamp_min(torch.finfo(p.dtype).tiny).log()
            log_p = torch.where(p > 0, log_p_safe, neg_inf)
            tilted = torch.softmax(log_p + delta * e, dim=-1)
            tilted = torch.where(p > 0, tilted, torch.zeros_like(tilted))
            tilted_sum = tilted.sum(dim=-1, keepdim=True)
            tilted = torch.where(tilted_sum > 0, tilted / tilted_sum.clamp_min(1e-30), tilted)
            tilted_dominant = tilted.max(dim=-1).values
            neff = 1.0 / tilted.pow(2).sum(dim=-1).clamp_min(1e-30)
        stats: dict[str, Tensor] = {
            **prob_stats,
            "active_count": active.to(dtype=features.dtype).sum(dim=-1),
            "active_mask": active,
            "support_min": e.min(dim=-1).values,
            "support_max": e.max(dim=-1).values,
            "tilted_dominant_mass": tilted_dominant,
            "tilted_neff": neff,
            "atom_margin": margin,
        }
        if self.ttb_atom_support_mode == "location_scale":
            raw = self._ttb_raw_from_features(features, ref_logits=ref_logits)
            _log_w, raw_e = raw.split(self.ttb_atom_count, dim=-1)
            stats["location"] = self.ttb_atom_value_bound * torch.tanh(raw_e[..., :1]).squeeze(-1)
            raw_scale = raw_e[..., 1:2] if self.ttb_atom_count >= 2 else raw_e[..., :1]
            stats["scale"] = self.ttb_atom_value_bound * torch.sigmoid(raw_scale).squeeze(-1)
        return q, slope, stats

    def _ttb_spectrum_from_features(
        self,
        features: Tensor,
        ref_logits: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        if not self.temperature_conditional or self.temperature_conditioning_mode != "ttb_atoms":
            p = torch.zeros(
                (*features.shape[:-1], self.ttb_atom_count),
                dtype=features.dtype,
                device=features.device,
            )
            e = torch.zeros_like(p)
            return p, e, {}
        log_w, e = self._ttb_logits_and_support_from_features(features, ref_logits=ref_logits)
        p, prob_stats = probability_map_from_logits(log_w, self.ttb_weight_map)
        return p, e, prob_stats

    def _ttb_atom_energy_support(self, raw_e: Tensor) -> Tensor:
        bound = float(self.ttb_atom_value_bound)
        gauge = float(self.ttb_reward_gauge_c)
        if self.ttb_atom_support_mode == "free":
            return bound * torch.tanh(raw_e) - gauge
        if self.ttb_atom_support_mode == "shared":
            shared = bound * torch.tanh(self.ttb_shared_atom_raw) - gauge
            return shared.view(*([1] * (raw_e.ndim - 1)), self.ttb_atom_count).expand_as(raw_e)
        if self.ttb_atom_support_mode in {"fixed", "fixed_dictionary"}:
            if (
                self.ttb_atom_support_mode == "fixed_dictionary"
                and self.ttb_fixed_dictionary_values.numel() > 0
            ):
                fixed = (
                    self.ttb_fixed_dictionary_values.to(device=raw_e.device, dtype=raw_e.dtype)
                    - gauge
                )
            else:
                grid = self.ttb_atom_base_grid.to(device=raw_e.device, dtype=raw_e.dtype)
                fixed = bound * grid - gauge
            return fixed.view(*([1] * (raw_e.ndim - 1)), self.ttb_atom_count).expand_as(raw_e)
        if self.ttb_atom_support_mode == "location_scale":
            loc = bound * torch.tanh(raw_e[..., :1]) - gauge
            if self.ttb_atom_count >= 2:
                raw_scale = raw_e[..., 1:2]
            else:
                raw_scale = raw_e[..., :1]
            # Keep support width positive and bounded.  The initial zero raw
            # scale gives width ~= 0.5 * bound, avoiding an initially collapsed
            # thermodynamic correction while still preventing unbounded atoms.
            scale = bound * torch.sigmoid(raw_scale)
            grid = self.ttb_atom_base_grid.to(device=raw_e.device, dtype=raw_e.dtype)
            e = loc + scale * grid.view(*([1] * (raw_e.ndim - 1)), self.ttb_atom_count)
            return e.clamp(-bound - gauge, bound - gauge)
        raise RuntimeError(f"unreachable ttb_atom_support_mode={self.ttb_atom_support_mode!r}")

    def ttb_action_correction(
        self,
        *,
        row_loads: Tensor,
        target_load: Tensor,
        action_masks: Tensor,
        col_idx: int,
        nb: int,
        degree: int,
        remaining_cols: int,
        reward_tau: Tensor | float | None,
        ref_logits: Tensor | None = None,
    ) -> Tensor:
        batch = int(row_loads.shape[0])
        num_actions = int(action_masks.shape[0])
        mb = self.mb
        action = action_masks.to(dtype=row_loads.dtype, device=row_loads.device)
        after = row_loads[:, None, :] + action[None, :, :]
        after_norm = after / max(1.0, float(nb))
        target = target_load[:, None, :].expand(batch, num_actions, mb)
        gap = (target - after) / max(1.0, float(nb))
        scalars = (
            torch.tensor(
                [
                    float(col_idx + 1) / max(1, nb),
                    float(degree) / max(1, mb),
                    float(max(0, remaining_cols - 1)) / max(1, nb),
                    1.0,
                ],
                dtype=row_loads.dtype,
                device=row_loads.device,
            )
            .view(1, 1, -1)
            .expand(batch, num_actions, -1)
        )
        row_stats = torch.stack(
            [
                after.mean(dim=-1) / max(1.0, float(nb)),
                after.std(dim=-1, unbiased=False) / max(1.0, float(nb)),
                gap.abs().mean(dim=-1),
                (after * action[None, :, :]).sum(dim=-1) / max(1.0, float(degree * nb)),
                action.sum(dim=-1).view(1, num_actions).expand(batch, num_actions)
                / max(1.0, float(mb)),
            ],
            dim=-1,
        )
        features = torch.cat([after_norm, gap, scalars, row_stats], dim=-1)
        return self._ttb_q_from_features(features, reward_tau, ref_logits=ref_logits)

    def ttb_action_correction_and_slope(
        self,
        *,
        row_loads: Tensor,
        target_load: Tensor,
        action_masks: Tensor,
        col_idx: int,
        nb: int,
        degree: int,
        remaining_cols: int,
        reward_tau: Tensor | float | None,
        ref_logits: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        q, slope, _stats = self.ttb_action_correction_slope_stats(
            row_loads=row_loads,
            target_load=target_load,
            action_masks=action_masks,
            col_idx=col_idx,
            nb=nb,
            degree=degree,
            remaining_cols=remaining_cols,
            reward_tau=reward_tau,
            ref_logits=ref_logits,
        )
        return q, slope

    def ttb_action_correction_slope_stats(
        self,
        *,
        row_loads: Tensor,
        target_load: Tensor,
        action_masks: Tensor,
        col_idx: int,
        nb: int,
        degree: int,
        remaining_cols: int,
        reward_tau: Tensor | float | None,
        ref_logits: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        batch = int(row_loads.shape[0])
        num_actions = int(action_masks.shape[0])
        mb = self.mb
        action = action_masks.to(dtype=row_loads.dtype, device=row_loads.device)
        after = row_loads[:, None, :] + action[None, :, :]
        after_norm = after / max(1.0, float(nb))
        target = target_load[:, None, :].expand(batch, num_actions, mb)
        gap = (target - after) / max(1.0, float(nb))
        scalars = (
            torch.tensor(
                [
                    float(col_idx + 1) / max(1, nb),
                    float(degree) / max(1, mb),
                    float(max(0, remaining_cols - 1)) / max(1, nb),
                    1.0,
                ],
                dtype=row_loads.dtype,
                device=row_loads.device,
            )
            .view(1, 1, -1)
            .expand(batch, num_actions, -1)
        )
        row_stats = torch.stack(
            [
                after.mean(dim=-1) / max(1.0, float(nb)),
                after.std(dim=-1, unbiased=False) / max(1.0, float(nb)),
                gap.abs().mean(dim=-1),
                (after * action[None, :, :]).sum(dim=-1) / max(1.0, float(degree * nb)),
                action.sum(dim=-1).view(1, num_actions).expand(batch, num_actions)
                / max(1.0, float(mb)),
            ],
            dim=-1,
        )
        features = torch.cat([after_norm, gap, scalars, row_stats], dim=-1)
        return self._ttb_q_slope_stats_from_features(features, reward_tau, ref_logits=ref_logits)

    def ttb_action_spectrum_stats(
        self,
        *,
        row_loads: Tensor,
        target_load: Tensor,
        action_masks: Tensor,
        col_idx: int,
        nb: int,
        degree: int,
        remaining_cols: int,
        ref_logits: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        batch = int(row_loads.shape[0])
        num_actions = int(action_masks.shape[0])
        mb = self.mb
        action = action_masks.to(dtype=row_loads.dtype, device=row_loads.device)
        after = row_loads[:, None, :] + action[None, :, :]
        after_norm = after / max(1.0, float(nb))
        target = target_load[:, None, :].expand(batch, num_actions, mb)
        gap = (target - after) / max(1.0, float(nb))
        scalars = (
            torch.tensor(
                [
                    float(col_idx + 1) / max(1, nb),
                    float(degree) / max(1, mb),
                    float(max(0, remaining_cols - 1)) / max(1, nb),
                    1.0,
                ],
                dtype=row_loads.dtype,
                device=row_loads.device,
            )
            .view(1, 1, -1)
            .expand(batch, num_actions, -1)
        )
        row_stats = torch.stack(
            [
                after.mean(dim=-1) / max(1.0, float(nb)),
                after.std(dim=-1, unbiased=False) / max(1.0, float(nb)),
                gap.abs().mean(dim=-1),
                (after * action[None, :, :]).sum(dim=-1) / max(1.0, float(degree * nb)),
                action.sum(dim=-1).view(1, num_actions).expand(batch, num_actions)
                / max(1.0, float(mb)),
            ],
            dim=-1,
        )
        features = torch.cat([after_norm, gap, scalars, row_stats], dim=-1)
        return self._ttb_spectrum_from_features(features, ref_logits=ref_logits)

    def ttb_degree_correction(
        self,
        *,
        row_loads: Tensor,
        degree_choices: Tensor,
        col_idx: int,
        nb: int,
        total_edges_so_far: Tensor,
        k2_so_far: Tensor,
        stability_mask: Tensor,
        stability_bhat: float,
        reward_tau: Tensor | float | None,
        ref_logits: Tensor | None = None,
    ) -> Tensor:
        batch = int(row_loads.shape[0])
        num_choices = int(degree_choices.numel())
        mb = self.mb
        d = degree_choices.to(device=row_loads.device, dtype=row_loads.dtype).view(1, num_choices)
        total_next = total_edges_so_far.view(batch, 1) + d
        k2_next = k2_so_far.to(dtype=row_loads.dtype).view(batch, 1) + (d == 2).to(row_loads.dtype)
        stab_next = stability_score_from_counts(
            k2=k2_next, total_edges=total_next, mb=mb, bhat=float(stability_bhat)
        )
        row_norm = row_loads / max(1.0, float(nb))
        row_feat = row_norm[:, None, :].expand(batch, num_choices, mb)
        zero_gap = torch.zeros_like(row_feat)
        scalars = torch.stack(
            [
                torch.full(
                    (batch, num_choices),
                    float(col_idx + 1) / max(1, nb),
                    dtype=row_loads.dtype,
                    device=row_loads.device,
                ),
                d.expand(batch, num_choices) / max(1.0, float(mb)),
                torch.full(
                    (batch, num_choices),
                    float(max(0, nb - col_idx - 1)) / max(1, nb),
                    dtype=row_loads.dtype,
                    device=row_loads.device,
                ),
                torch.ones((batch, num_choices), dtype=row_loads.dtype, device=row_loads.device),
                total_next / max(1.0, float(mb * nb)),
                k2_next / max(1.0, float(nb)),
                stab_next / max(1.0, float(stability_bhat)),
                row_loads.std(dim=1, unbiased=False).view(batch, 1).expand(batch, num_choices)
                / max(1.0, float(nb)),
                stability_mask.to(dtype=row_loads.dtype),
            ],
            dim=-1,
        )
        features = torch.cat([row_feat, zero_gap, scalars], dim=-1)
        return self._ttb_q_from_features(features, reward_tau, ref_logits=ref_logits).masked_fill(
            ~stability_mask, -1.0e9
        )

    def ttb_degree_correction_and_slope(
        self,
        *,
        row_loads: Tensor,
        degree_choices: Tensor,
        col_idx: int,
        nb: int,
        total_edges_so_far: Tensor,
        k2_so_far: Tensor,
        stability_mask: Tensor,
        stability_bhat: float,
        reward_tau: Tensor | float | None,
        ref_logits: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        q, slope, _stats = self.ttb_degree_correction_slope_stats(
            row_loads=row_loads,
            degree_choices=degree_choices,
            col_idx=col_idx,
            nb=nb,
            total_edges_so_far=total_edges_so_far,
            k2_so_far=k2_so_far,
            stability_mask=stability_mask,
            stability_bhat=stability_bhat,
            reward_tau=reward_tau,
            ref_logits=ref_logits,
        )
        return q, slope

    def ttb_degree_correction_slope_stats(
        self,
        *,
        row_loads: Tensor,
        degree_choices: Tensor,
        col_idx: int,
        nb: int,
        total_edges_so_far: Tensor,
        k2_so_far: Tensor,
        stability_mask: Tensor,
        stability_bhat: float,
        reward_tau: Tensor | float | None,
        ref_logits: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        batch = int(row_loads.shape[0])
        num_choices = int(degree_choices.numel())
        mb = self.mb
        d = degree_choices.to(device=row_loads.device, dtype=row_loads.dtype).view(1, num_choices)
        total_next = total_edges_so_far.view(batch, 1) + d
        k2_next = k2_so_far.to(dtype=row_loads.dtype).view(batch, 1) + (d == 2).to(row_loads.dtype)
        stab_next = stability_score_from_counts(
            k2=k2_next, total_edges=total_next, mb=mb, bhat=float(stability_bhat)
        )
        row_norm = row_loads / max(1.0, float(nb))
        row_feat = row_norm[:, None, :].expand(batch, num_choices, mb)
        zero_gap = torch.zeros_like(row_feat)
        scalars = torch.stack(
            [
                torch.full(
                    (batch, num_choices),
                    float(col_idx + 1) / max(1, nb),
                    dtype=row_loads.dtype,
                    device=row_loads.device,
                ),
                d.expand(batch, num_choices) / max(1.0, float(mb)),
                torch.full(
                    (batch, num_choices),
                    float(max(0, nb - col_idx - 1)) / max(1, nb),
                    dtype=row_loads.dtype,
                    device=row_loads.device,
                ),
                torch.ones((batch, num_choices), dtype=row_loads.dtype, device=row_loads.device),
                total_next / max(1.0, float(mb * nb)),
                k2_next / max(1.0, float(nb)),
                stab_next / max(1.0, float(stability_bhat)),
                row_loads.std(dim=1, unbiased=False).view(batch, 1).expand(batch, num_choices)
                / max(1.0, float(nb)),
                stability_mask.to(dtype=row_loads.dtype),
            ],
            dim=-1,
        )
        features = torch.cat([row_feat, zero_gap, scalars], dim=-1)
        q, slope, stats = self._ttb_q_slope_stats_from_features(
            features, reward_tau, ref_logits=ref_logits
        )
        return (
            q.masked_fill(~stability_mask, -1.0e9),
            slope.masked_fill(~stability_mask, float("nan")),
            stats,
        )

    def ttb_degree_spectrum_stats(
        self,
        *,
        row_loads: Tensor,
        degree_choices: Tensor,
        col_idx: int,
        nb: int,
        total_edges_so_far: Tensor,
        k2_so_far: Tensor,
        stability_mask: Tensor,
        stability_bhat: float,
        ref_logits: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        batch = int(row_loads.shape[0])
        num_choices = int(degree_choices.numel())
        mb = self.mb
        d = degree_choices.to(device=row_loads.device, dtype=row_loads.dtype).view(1, num_choices)
        total_next = total_edges_so_far.view(batch, 1) + d
        k2_next = k2_so_far.to(dtype=row_loads.dtype).view(batch, 1) + (d == 2).to(row_loads.dtype)
        stab_next = stability_score_from_counts(
            k2=k2_next, total_edges=total_next, mb=mb, bhat=float(stability_bhat)
        )
        row_norm = row_loads / max(1.0, float(nb))
        row_feat = row_norm[:, None, :].expand(batch, num_choices, mb)
        zero_gap = torch.zeros_like(row_feat)
        scalars = torch.stack(
            [
                torch.full(
                    (batch, num_choices),
                    float(col_idx + 1) / max(1, nb),
                    dtype=row_loads.dtype,
                    device=row_loads.device,
                ),
                d.expand(batch, num_choices) / max(1.0, float(mb)),
                torch.full(
                    (batch, num_choices),
                    float(max(0, nb - col_idx - 1)) / max(1, nb),
                    dtype=row_loads.dtype,
                    device=row_loads.device,
                ),
                torch.ones((batch, num_choices), dtype=row_loads.dtype, device=row_loads.device),
                total_next / max(1.0, float(mb * nb)),
                k2_next / max(1.0, float(nb)),
                stab_next / max(1.0, float(stability_bhat)),
                row_loads.std(dim=1, unbiased=False).view(batch, 1).expand(batch, num_choices)
                / max(1.0, float(nb)),
                stability_mask.to(dtype=row_loads.dtype),
            ],
            dim=-1,
        )
        features = torch.cat([row_feat, zero_gap, scalars], dim=-1)
        p, e, stats = self._ttb_spectrum_from_features(features, ref_logits=ref_logits)
        return p.masked_fill(~stability_mask[..., None], 0.0), e, stats

    def ttb_root_q(
        self, reward_tau: Tensor | float | None, *, batch_size: int, device: torch.device
    ) -> Tensor:
        if not self.temperature_conditional or self.temperature_conditioning_mode != "ttb_atoms":
            return torch.zeros((int(batch_size),), dtype=torch.float32, device=device)
        mb = self.mb
        row_feat = torch.zeros((int(batch_size), mb), dtype=torch.float32, device=device)
        zero_gap = torch.zeros_like(row_feat)
        scalars = torch.zeros((int(batch_size), 9), dtype=torch.float32, device=device)
        scalars[:, 2] = 1.0
        scalars[:, 3] = 1.0
        features = torch.cat([row_feat, zero_gap, scalars], dim=-1)
        if self.ttb_spectral_encoder == "r3_sibling":
            features = features[:, None, :]
            ref_logits = torch.zeros((int(batch_size), 1), dtype=torch.float32, device=device)
            return self._ttb_q_from_features(features, reward_tau, ref_logits=ref_logits).squeeze(1)
        return self._ttb_q_from_features(features, reward_tau)

    def _graph_encode(
        self,
        *,
        partial_B: Tensor,
        row_loads: Tensor,
        progress: Tensor | float | int,
    ) -> tuple[Tensor, Tensor]:
        """Encode a partial base graph into check-row and global embeddings."""

        Bmat = partial_B.to(dtype=torch.float32)
        batch, mb, nb = Bmat.shape
        device = Bmat.device
        row_loads = row_loads.to(device=device, dtype=torch.float32)
        col_loads = Bmat.sum(dim=1)
        row_pos = (
            torch.linspace(0.0, 1.0, mb, device=device, dtype=torch.float32)
            .view(1, mb)
            .expand(batch, mb)
        )
        col_pos = (
            torch.linspace(0.0, 1.0, nb, device=device, dtype=torch.float32)
            .view(1, nb)
            .expand(batch, nb)
        )
        if isinstance(progress, Tensor):
            prog = progress.to(device=device, dtype=torch.float32).reshape(batch, 1)
        else:
            prog = torch.full((batch, 1), float(progress), dtype=torch.float32, device=device)
        prog = prog.clamp(0.0, 1.0)
        generated = (col_loads > 0).to(torch.float32)
        check_feat = torch.stack(
            [
                row_loads / max(1.0, float(nb)),
                row_pos,
                prog.expand(batch, mb),
                torch.ones((batch, mb), dtype=torch.float32, device=device),
            ],
            dim=-1,
        )
        var_feat = torch.stack(
            [
                col_loads / max(1.0, float(mb)),
                col_pos,
                generated,
                torch.ones((batch, nb), dtype=torch.float32, device=device),
            ],
            dim=-1,
        )
        check_h = F.silu(self.check_in(check_feat))
        var_h = F.silu(self.var_in(var_feat))
        check_den = Bmat.sum(dim=2, keepdim=True).clamp_min(1.0)
        var_den = Bmat.sum(dim=1, keepdim=True).transpose(1, 2).clamp_min(1.0)
        for _ in range(self.graph_rounds):
            var_msg = torch.bmm(Bmat.transpose(1, 2), check_h) / var_den
            var_h = F.silu(self.var_update(torch.cat([var_h, var_msg], dim=-1)))
            check_msg = torch.bmm(Bmat, var_h) / check_den
            check_h = F.silu(self.check_update(torch.cat([check_h, check_msg], dim=-1)))
        global_h = 0.5 * (check_h.mean(dim=1) + var_h.mean(dim=1))
        return check_h, global_h

    def action_logits(
        self,
        *,
        row_loads: Tensor,
        target_load: Tensor,
        action_masks: Tensor,
        col_idx: int,
        nb: int,
        degree: int,
        remaining_cols: int,
        partial_B: Tensor | None = None,
        reward_tau: Tensor | float | None = None,
    ) -> Tensor:
        batch = int(row_loads.shape[0])
        num_actions = int(action_masks.shape[0])
        mb = self.mb
        if self.state_mode == "graph":
            if partial_B is None:
                raise ValueError("graph state mode requires partial_B")
            check_h, global_h = self._graph_encode(
                partial_B=partial_B,
                row_loads=row_loads,
                progress=float(col_idx) / max(1, nb),
            )
            action = action_masks.to(dtype=row_loads.dtype, device=row_loads.device)
            row_norm = row_loads / max(1.0, float(max(1, nb)))
            after = row_loads[:, None, :] + action[None, :, :]
            target = target_load[:, None, :].expand(batch, num_actions, mb)
            after_gap = (target - after) / max(1.0, float(max(1, nb)))
            selected_sum = torch.einsum("am,bmh->bah", action, check_h)
            selected_mean = selected_sum / max(1.0, float(degree))
            selected_load = (row_norm[:, None, :] * action[None, :, :]).sum(
                dim=-1, keepdim=True
            ) / max(1.0, float(degree))
            selected_gap = (after_gap * action[None, :, :]).sum(dim=-1, keepdim=True) / max(
                1.0, float(degree)
            )
            gap_abs_mean = after_gap.abs().mean(dim=-1, keepdim=True)
            scalar = (
                torch.tensor(
                    [
                        float(col_idx) / max(1, nb - 1),
                        float(degree) / max(1, mb),
                        float(remaining_cols) / max(1, nb),
                        1.0,
                    ],
                    dtype=row_loads.dtype,
                    device=row_loads.device,
                )
                .view(1, 1, -1)
                .expand(batch, num_actions, -1)
            )
            graph_features = torch.cat(
                [
                    global_h[:, None, :].expand(batch, num_actions, -1),
                    selected_mean,
                    selected_sum / max(1.0, float(degree)),
                    selected_load,
                    selected_gap,
                    gap_abs_mean,
                    scalar,
                ],
                dim=-1,
            )
            logits = self.graph_action_net(graph_features).squeeze(-1)
            return logits + self._tau_action_correction(graph_features, reward_tau, graph=True)
        row_norm = row_loads / max(1.0, float(max(1, nb)))
        after = row_loads[:, None, :] + action_masks[None, :, :]
        target = target_load[:, None, :].expand(batch, num_actions, mb)
        after_gap = (target - after) / max(1.0, float(max(1, nb)))
        action = action_masks[None, :, :].expand(batch, num_actions, mb)
        scalar_const = (
            torch.tensor(
                [
                    float(col_idx) / max(1, nb - 1),
                    float(degree) / max(1, mb),
                    float(remaining_cols) / max(1, nb),
                    1.0,
                ],
                dtype=row_loads.dtype,
                device=row_loads.device,
            )
            .view(1, 1, -1)
            .expand(batch, num_actions, -1)
        )
        row_mean = row_loads.mean(dim=1, keepdim=True) / max(1.0, float(mb * nb))
        scalar = torch.cat(
            [
                scalar_const[:, :, :3],
                row_mean[:, None, :].expand(batch, num_actions, 1),
                scalar_const[:, :, 3:],
            ],
            dim=-1,
        )
        features = torch.cat(
            [
                row_norm[:, None, :].expand(batch, num_actions, mb),
                action,
                after_gap,
                scalar,
            ],
            dim=-1,
        )
        if self.state_mode == "matrix":
            if partial_B is None:
                raise ValueError("matrix state mode requires partial_B")
            flat_B = partial_B.to(dtype=row_loads.dtype).reshape(batch, 1, self.mb * self.nb)
            features = torch.cat([features, flat_B.expand(batch, num_actions, -1)], dim=-1)
        logits = self.net(features).squeeze(-1)
        return logits + self._tau_action_correction(features, reward_tau, graph=False)

    def degree_logits(
        self,
        *,
        row_loads: Tensor,
        partial_B: Tensor,
        degree_choices: Tensor,
        col_idx: int,
        nb: int,
        total_edges_so_far: Tensor,
        k2_so_far: Tensor,
        stability_mask: Tensor,
        reward_tau: Tensor | float | None = None,
    ) -> Tensor:
        batch = int(row_loads.shape[0])
        num_choices = int(degree_choices.numel())
        mb = self.mb
        if self.state_mode == "graph":
            _check_h, global_h = self._graph_encode(
                partial_B=partial_B,
                row_loads=row_loads,
                progress=float(col_idx) / max(1, nb),
            )
            d = (
                degree_choices.to(device=row_loads.device, dtype=row_loads.dtype)
                .view(1, num_choices, 1)
                .expand(batch, num_choices, 1)
            )
            scalars = torch.cat(
                [
                    d / max(1.0, float(mb)),
                    torch.full(
                        (batch, num_choices, 1),
                        float(col_idx) / max(1, nb - 1),
                        dtype=row_loads.dtype,
                        device=row_loads.device,
                    ),
                    torch.full(
                        (batch, num_choices, 1),
                        float(nb - col_idx) / max(1, nb),
                        dtype=row_loads.dtype,
                        device=row_loads.device,
                    ),
                    row_loads.mean(dim=1, keepdim=True)
                    .view(batch, 1, 1)
                    .expand(batch, num_choices, 1)
                    / max(1.0, float(mb * nb)),
                    row_loads.std(dim=1, unbiased=False, keepdim=True)
                    .view(batch, 1, 1)
                    .expand(batch, num_choices, 1)
                    / max(1.0, float(nb)),
                    total_edges_so_far.view(batch, 1, 1).expand(batch, num_choices, 1)
                    / max(1.0, float(mb * nb)),
                    k2_so_far.to(dtype=row_loads.dtype)
                    .view(batch, 1, 1)
                    .expand(batch, num_choices, 1)
                    / max(1.0, float(nb)),
                    stability_mask.to(dtype=row_loads.dtype).view(batch, num_choices, 1),
                ],
                dim=-1,
            )
            features = torch.cat(
                [global_h[:, None, :].expand(batch, num_choices, -1), scalars], dim=-1
            )
            logits = self.graph_degree_net(features).squeeze(-1)
            logits = logits + self._tau_degree_correction(features, reward_tau, graph=True)
        else:
            row_norm = row_loads / max(1.0, float(nb))
            d = (
                degree_choices.to(device=row_loads.device, dtype=row_loads.dtype)
                .view(1, num_choices, 1)
                .expand(batch, num_choices, 1)
            )
            scalars = torch.cat(
                [
                    d / max(1.0, float(mb)),
                    torch.full(
                        (batch, num_choices, 1),
                        float(col_idx) / max(1, nb - 1),
                        dtype=row_loads.dtype,
                        device=row_loads.device,
                    ),
                    torch.full(
                        (batch, num_choices, 1),
                        float(nb - col_idx) / max(1, nb),
                        dtype=row_loads.dtype,
                        device=row_loads.device,
                    ),
                    row_loads.mean(dim=1, keepdim=True)
                    .view(batch, 1, 1)
                    .expand(batch, num_choices, 1)
                    / max(1.0, float(mb * nb)),
                    row_loads.std(dim=1, unbiased=False, keepdim=True)
                    .view(batch, 1, 1)
                    .expand(batch, num_choices, 1)
                    / max(1.0, float(nb)),
                    total_edges_so_far.view(batch, 1, 1).expand(batch, num_choices, 1)
                    / max(1.0, float(mb * nb)),
                    k2_so_far.to(dtype=row_loads.dtype)
                    .view(batch, 1, 1)
                    .expand(batch, num_choices, 1)
                    / max(1.0, float(nb)),
                    stability_mask.to(dtype=row_loads.dtype).view(batch, num_choices, 1),
                ],
                dim=-1,
            )
            features = torch.cat(
                [row_norm[:, None, :].expand(batch, num_choices, mb), scalars], dim=-1
            )
            if self.state_mode == "matrix":
                flat_B = partial_B.to(dtype=row_loads.dtype).reshape(batch, 1, self.mb * self.nb)
                features = torch.cat([features, flat_B.expand(batch, num_choices, -1)], dim=-1)
            logits = self.degree_net(features).squeeze(-1)
            logits = logits + self._tau_degree_correction(features, reward_tau, graph=False)
        return logits.masked_fill(~stability_mask, -1.0e9)

    def _degree_stability_mask(
        self,
        *,
        degree_choices: Tensor,
        col_idx: int,
        nb: int,
        total_edges_so_far: Tensor,
        k2_so_far: Tensor,
        max_degree: int,
        eta: float,
        bhat: float,
    ) -> Tensor:
        remaining_after = max(0, nb - col_idx - 1)
        d = degree_choices.to(device=total_edges_so_far.device, dtype=torch.float32).view(1, -1)
        k2_next = k2_so_far.to(dtype=torch.float32).view(-1, 1) + (d == 2).to(torch.float32)
        total_next_max = total_edges_so_far.view(-1, 1) + d + float(remaining_after * max_degree)
        score = stability_score_from_counts(
            k2=k2_next, total_edges=total_next_max, mb=self.mb, bhat=float(bhat)
        )
        mask = score <= float(eta)
        if not mask.any(dim=1).all():
            # Keep the MDP total by allowing the highest degree if a very tight
            # eta/bhat pair would otherwise leave no valid action.
            max_idx = int(torch.argmax(degree_choices).item())
            mask[:, max_idx] = True
        return mask

    def sample(
        self,
        *,
        base_degrees: list[int],
        action_masks_by_degree: dict[int, Tensor],
        batch_size: int,
        temperature: float,
        generator: torch.Generator | None,
        reward_tau: Tensor | float | None = None,
        behavior_uniform_epsilon: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        device = self.logz.device
        mb = self.mb
        nb = len(base_degrees)
        B = torch.zeros((batch_size, mb, nb), dtype=torch.int64, device=device)
        row_loads = torch.zeros((batch_size, mb), dtype=torch.float32, device=device)
        total_edges = float(sum(base_degrees))
        target_load = torch.full(
            (batch_size, mb), total_edges / max(1, mb), dtype=torch.float32, device=device
        )
        logp_total = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        entropy_total = torch.zeros((), dtype=torch.float32, device=device)
        temp = max(float(temperature), 1e-8)
        for j, degree in enumerate(base_degrees):
            step_tau = self._tau_for_decision(reward_tau, j)
            actions = action_masks_by_degree[int(degree)]
            logits = self.action_logits(
                row_loads=row_loads,
                target_load=target_load,
                action_masks=actions,
                col_idx=j,
                nb=nb,
                degree=int(degree),
                remaining_cols=nb - j,
                partial_B=B,
                reward_tau=step_tau,
            )
            ref_logits = logits.detach()
            logits = self.scale_logits(logits, step_tau)
            logits = logits + self.ttb_action_correction(
                row_loads=row_loads,
                target_load=target_load,
                action_masks=actions,
                col_idx=j,
                nb=nb,
                degree=int(degree),
                remaining_cols=nb - j,
                reward_tau=step_tau,
                ref_logits=ref_logits,
            )
            log_probs, probs = safe_log_probs_from_logits(logits, temperature=temp)
            behavior_probs = uniform_mixture_behavior(
                probs,
                behavior_uniform_epsilon,
                support=torch.ones_like(probs, dtype=torch.bool),
            )
            idx = torch.multinomial(
                behavior_probs, 1, replacement=True, generator=generator
            ).squeeze(1)
            chosen = actions.index_select(0, idx)
            B[:, :, j] = chosen.to(torch.int64)
            row_loads = row_loads + chosen
            logp_total = logp_total + log_probs.gather(1, idx[:, None]).squeeze(1)
            entropy_total = entropy_total + categorical_entropy(log_probs, probs).mean()
        return B, logp_total, entropy_total / max(1, nb)

    def sample_variable_degrees(
        self,
        *,
        degree_choices: list[int],
        action_masks_by_degree: dict[int, Tensor],
        batch_size: int,
        temperature: float,
        generator: torch.Generator | None,
        stability_eta: float,
        stability_bhat: float,
        reward_tau: Tensor | float | None = None,
        behavior_uniform_epsilon: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if self.variable_action_mode == "joint":
            return self._sample_variable_degrees_joint(
                degree_choices=degree_choices,
                action_masks_by_degree=action_masks_by_degree,
                batch_size=batch_size,
                temperature=temperature,
                generator=generator,
                stability_eta=stability_eta,
                stability_bhat=stability_bhat,
                reward_tau=reward_tau,
                behavior_uniform_epsilon=behavior_uniform_epsilon,
            )
        device = self.logz.device
        mb = self.mb
        nb = self.nb
        choices = torch.tensor(
            sorted(set(int(x) for x in degree_choices)), dtype=torch.int64, device=device
        )
        max_degree = int(choices.max().item())
        mean_degree = float(choices.to(torch.float32).mean().item())
        B = torch.zeros((batch_size, mb, nb), dtype=torch.int64, device=device)
        degrees = torch.zeros((batch_size, nb), dtype=torch.int64, device=device)
        row_loads = torch.zeros((batch_size, mb), dtype=torch.float32, device=device)
        total_edges = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        k2 = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        logp_total = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        entropy_total = torch.zeros((), dtype=torch.float32, device=device)
        temp = max(float(temperature), 1e-8)
        for j in range(nb):
            degree_tau = self._tau_for_decision(reward_tau, 2 * j)
            step_tau = self._tau_for_decision(reward_tau, 2 * j + 1)
            stability_mask = self._degree_stability_mask(
                degree_choices=choices,
                col_idx=j,
                nb=nb,
                total_edges_so_far=total_edges,
                k2_so_far=k2,
                max_degree=max_degree,
                eta=stability_eta,
                bhat=stability_bhat,
            )
            degree_logits = self.degree_logits(
                row_loads=row_loads,
                partial_B=B,
                degree_choices=choices,
                col_idx=j,
                nb=nb,
                total_edges_so_far=total_edges,
                k2_so_far=k2,
                stability_mask=stability_mask,
                reward_tau=degree_tau,
            )
            degree_ref_logits = degree_logits.detach()
            degree_logits = self.scale_logits(degree_logits, degree_tau)
            degree_logits = degree_logits + self.ttb_degree_correction(
                row_loads=row_loads,
                degree_choices=choices,
                col_idx=j,
                nb=nb,
                total_edges_so_far=total_edges,
                k2_so_far=k2,
                stability_mask=stability_mask,
                stability_bhat=stability_bhat,
                reward_tau=degree_tau,
                ref_logits=degree_ref_logits,
            )
            degree_log_probs, degree_probs = safe_log_probs_from_logits(
                degree_logits, temperature=temp
            )
            degree_behavior_probs = uniform_mixture_behavior(
                degree_probs,
                behavior_uniform_epsilon,
                support=stability_mask,
            )
            degree_idx = torch.multinomial(
                degree_behavior_probs, 1, replacement=True, generator=generator
            ).squeeze(1)
            chosen_degrees = choices.index_select(0, degree_idx)
            degrees[:, j] = chosen_degrees
            logp_total = logp_total + degree_log_probs.gather(1, degree_idx[:, None]).squeeze(1)
            entropy_total = (
                entropy_total + categorical_entropy(degree_log_probs, degree_probs).mean()
            )

            for degree in choices.tolist():
                mask = chosen_degrees == int(degree)
                if not bool(mask.any().item()):
                    continue
                idx_batch = mask.nonzero(as_tuple=False).squeeze(1)
                actions = action_masks_by_degree[int(degree)]
                expected_total = (
                    total_edges.index_select(0, idx_batch)
                    + float(degree)
                    + float((nb - j - 1) * mean_degree)
                )
                target_load = torch.full(
                    (int(idx_batch.numel()), mb),
                    1.0,
                    dtype=torch.float32,
                    device=device,
                ) * (expected_total[:, None] / max(1, mb))
                action_tau = (
                    step_tau.index_select(0, idx_batch)
                    if isinstance(step_tau, Tensor)
                    else step_tau
                )
                logits = self.action_logits(
                    row_loads=row_loads.index_select(0, idx_batch),
                    target_load=target_load,
                    action_masks=actions,
                    col_idx=j,
                    nb=nb,
                    degree=int(degree),
                    remaining_cols=nb - j,
                    partial_B=B.index_select(0, idx_batch),
                    reward_tau=action_tau,
                )
                ref_logits = logits.detach()
                logits = self.scale_logits(logits, action_tau)
                logits = logits + self.ttb_action_correction(
                    row_loads=row_loads.index_select(0, idx_batch),
                    target_load=target_load,
                    action_masks=actions,
                    col_idx=j,
                    nb=nb,
                    degree=int(degree),
                    remaining_cols=nb - j,
                    reward_tau=action_tau,
                    ref_logits=ref_logits,
                )
                log_probs, probs = safe_log_probs_from_logits(logits, temperature=temp)
                behavior_probs = uniform_mixture_behavior(
                    probs,
                    behavior_uniform_epsilon,
                    support=torch.ones_like(probs, dtype=torch.bool),
                )
                action_idx = torch.multinomial(
                    behavior_probs, 1, replacement=True, generator=generator
                ).squeeze(1)
                chosen = actions.index_select(0, action_idx)
                B[idx_batch, :, j] = chosen.to(torch.int64)
                row_loads[idx_batch] = row_loads.index_select(0, idx_batch) + chosen
                logp_total[idx_batch] = logp_total.index_select(0, idx_batch) + log_probs.gather(
                    1, action_idx[:, None]
                ).squeeze(1)
                entropy_total = entropy_total + categorical_entropy(log_probs, probs).mean()
            total_edges = total_edges + chosen_degrees.to(torch.float32)
            k2 = k2 + (chosen_degrees == 2).to(torch.float32)
        stability = stability_score_from_counts(
            k2=k2, total_edges=total_edges, mb=mb, bhat=float(stability_bhat)
        )
        return B, logp_total, entropy_total / max(1, 2 * nb), degrees, stability

    def _joint_variable_action_logits(
        self,
        *,
        row_loads: Tensor,
        partial_B: Tensor,
        degree_choices: Tensor,
        action_masks_by_degree: dict[int, Tensor],
        col_idx: int,
        total_edges_so_far: Tensor,
        k2_so_far: Tensor,
        stability_mask: Tensor,
        stability_bhat: float,
        reward_tau: Tensor | float | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Score one joint (column degree, row subset) action."""

        batch = int(row_loads.shape[0])
        nb = self.nb
        degree_logits = self.degree_logits(
            row_loads=row_loads,
            partial_B=partial_B,
            degree_choices=degree_choices,
            col_idx=col_idx,
            nb=nb,
            total_edges_so_far=total_edges_so_far,
            k2_so_far=k2_so_far,
            stability_mask=stability_mask,
            reward_tau=reward_tau,
        )
        degree_ref_logits = degree_logits.detach()
        degree_logits = self.scale_logits(degree_logits, reward_tau)
        degree_logits = degree_logits + self.ttb_degree_correction(
            row_loads=row_loads,
            degree_choices=degree_choices,
            col_idx=col_idx,
            nb=nb,
            total_edges_so_far=total_edges_so_far,
            k2_so_far=k2_so_far,
            stability_mask=stability_mask,
            stability_bhat=stability_bhat,
            reward_tau=reward_tau,
            ref_logits=degree_ref_logits,
        )
        mean_degree = float(degree_choices.to(torch.float32).mean().item())
        score_parts: list[Tensor] = []
        action_parts: list[Tensor] = []
        degree_parts: list[Tensor] = []
        valid_parts: list[Tensor] = []
        for degree_idx, degree in enumerate(degree_choices.tolist()):
            actions = action_masks_by_degree[int(degree)]
            expected_total = (
                total_edges_so_far + float(degree) + float((nb - col_idx - 1) * mean_degree)
            )
            target_load = expected_total[:, None].expand(batch, self.mb) / max(1, self.mb)
            action_logits = self.action_logits(
                row_loads=row_loads,
                target_load=target_load,
                action_masks=actions,
                col_idx=col_idx,
                nb=nb,
                degree=int(degree),
                remaining_cols=nb - col_idx,
                partial_B=partial_B,
                reward_tau=reward_tau,
            )
            action_ref_logits = action_logits.detach()
            action_logits = self.scale_logits(action_logits, reward_tau)
            action_logits = action_logits + self.ttb_action_correction(
                row_loads=row_loads,
                target_load=target_load,
                action_masks=actions,
                col_idx=col_idx,
                nb=nb,
                degree=int(degree),
                remaining_cols=nb - col_idx,
                reward_tau=reward_tau,
                ref_logits=action_ref_logits,
            )
            # Without this correction, an initially flat joint softmax assigns
            # more degree mass merely to degrees with more row subsets.
            score = (
                degree_logits[:, degree_idx : degree_idx + 1]
                + action_logits
                - math.log(max(1, len(actions)))
            )
            score_parts.append(score)
            action_parts.append(actions)
            degree_parts.append(
                torch.full((len(actions),), int(degree), dtype=torch.int64, device=row_loads.device)
            )
            valid_parts.append(
                stability_mask[:, degree_idx : degree_idx + 1].expand(batch, len(actions))
            )
        return (
            torch.cat(score_parts, dim=1),
            torch.cat(action_parts, dim=0),
            torch.cat(degree_parts, dim=0),
            torch.cat(valid_parts, dim=1),
        )

    def _sample_variable_degrees_joint(
        self,
        *,
        degree_choices: list[int],
        action_masks_by_degree: dict[int, Tensor],
        batch_size: int,
        temperature: float,
        generator: torch.Generator | None,
        stability_eta: float,
        stability_bhat: float,
        reward_tau: Tensor | float | None,
        behavior_uniform_epsilon: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        device = self.logz.device
        choices = torch.tensor(
            sorted(set(int(x) for x in degree_choices)), dtype=torch.int64, device=device
        )
        max_degree = int(choices.max().item())
        B = torch.zeros((batch_size, self.mb, self.nb), dtype=torch.int64, device=device)
        degrees = torch.zeros((batch_size, self.nb), dtype=torch.int64, device=device)
        row_loads = torch.zeros((batch_size, self.mb), dtype=torch.float32, device=device)
        total_edges = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        k2 = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        logp_total = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        entropy_total = torch.zeros((), dtype=torch.float32, device=device)
        for j in range(self.nb):
            step_tau = self._tau_for_decision(reward_tau, j)
            stability_mask = self._degree_stability_mask(
                degree_choices=choices,
                col_idx=j,
                nb=self.nb,
                total_edges_so_far=total_edges,
                k2_so_far=k2,
                max_degree=max_degree,
                eta=stability_eta,
                bhat=stability_bhat,
            )
            logits, joint_actions, joint_degrees, valid = self._joint_variable_action_logits(
                row_loads=row_loads,
                partial_B=B,
                degree_choices=choices,
                action_masks_by_degree=action_masks_by_degree,
                col_idx=j,
                total_edges_so_far=total_edges,
                k2_so_far=k2,
                stability_mask=stability_mask,
                stability_bhat=stability_bhat,
                reward_tau=step_tau,
            )
            log_probs, probs = safe_log_probs_from_logits(
                logits, temperature=temperature, mask=valid
            )
            behavior_probs = uniform_mixture_behavior(
                probs, behavior_uniform_epsilon, support=valid
            )
            idx = torch.multinomial(
                behavior_probs, 1, replacement=True, generator=generator
            ).squeeze(1)
            chosen = joint_actions.index_select(0, idx)
            chosen_degree = joint_degrees.index_select(0, idx)
            B[:, :, j] = chosen.to(torch.int64)
            degrees[:, j] = chosen_degree
            row_loads = row_loads + chosen
            total_edges = total_edges + chosen_degree.to(torch.float32)
            k2 = k2 + (chosen_degree == 2).to(torch.float32)
            logp_total = logp_total + log_probs.gather(1, idx[:, None]).squeeze(1)
            entropy_total = entropy_total + categorical_entropy(log_probs, probs).mean()
        stability = stability_score_from_counts(
            k2=k2, total_edges=total_edges, mb=self.mb, bhat=float(stability_bhat)
        )
        return B, logp_total, entropy_total / max(1, self.nb), degrees, stability

    def log_prob(
        self,
        *,
        B: Tensor,
        base_degrees: list[int],
        action_masks_by_degree: dict[int, Tensor],
        temperature: float,
        reward_tau: Tensor | float | None = None,
    ) -> Tensor:
        device = self.logz.device
        B = B.to(device=device, dtype=torch.int64)
        batch_size, mb, nb = B.shape
        B_state = torch.zeros_like(B)
        row_loads = torch.zeros((batch_size, mb), dtype=torch.float32, device=device)
        total_edges = float(sum(base_degrees))
        target_load = torch.full(
            (batch_size, mb), total_edges / max(1, mb), dtype=torch.float32, device=device
        )
        out = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        temp = max(float(temperature), 1e-8)
        for j, degree in enumerate(base_degrees):
            step_tau = self._tau_for_decision(reward_tau, j)
            actions = action_masks_by_degree[int(degree)]
            logits = self.action_logits(
                row_loads=row_loads,
                target_load=target_load,
                action_masks=actions,
                col_idx=j,
                nb=nb,
                degree=int(degree),
                remaining_cols=nb - j,
                partial_B=B_state,
                reward_tau=step_tau,
            )
            ref_logits = logits.detach()
            logits = self.scale_logits(logits, step_tau)
            logits = logits + self.ttb_action_correction(
                row_loads=row_loads,
                target_load=target_load,
                action_masks=actions,
                col_idx=j,
                nb=nb,
                degree=int(degree),
                remaining_cols=nb - j,
                reward_tau=step_tau,
                ref_logits=ref_logits,
            )
            log_probs, _probs = safe_log_probs_from_logits(logits, temperature=temp)
            chosen = B[:, :, j].to(torch.float32)
            matches = (actions[None, :, :] == chosen[:, None, :]).all(dim=-1)
            idx = matches.to(torch.int64).argmax(dim=-1)
            out = out + log_probs.gather(1, idx[:, None]).squeeze(1)
            row_loads = row_loads + chosen
            B_state[:, :, j] = B[:, :, j]
        return out

    def log_prob_variable_degrees(
        self,
        *,
        B: Tensor,
        degree_choices: list[int],
        action_masks_by_degree: dict[int, Tensor],
        temperature: float,
        stability_eta: float,
        stability_bhat: float,
        reward_tau: Tensor | float | None = None,
        return_steps: bool = False,
        return_entropy: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if self.variable_action_mode == "joint":
            if return_entropy:
                raise ValueError(
                    "Categorical entropy evaluation requires factorized variable actions"
                )
            return self._log_prob_variable_degrees_joint(
                B=B,
                degree_choices=degree_choices,
                action_masks_by_degree=action_masks_by_degree,
                temperature=temperature,
                stability_eta=stability_eta,
                stability_bhat=stability_bhat,
                reward_tau=reward_tau,
                return_steps=return_steps,
            )
        device = self.logz.device
        B = B.to(device=device, dtype=torch.int64)
        batch_size, mb, nb = B.shape
        choices = torch.tensor(
            sorted(set(int(x) for x in degree_choices)), dtype=torch.int64, device=device
        )
        max_degree = int(choices.max().item())
        mean_degree = float(choices.to(torch.float32).mean().item())
        B_state = torch.zeros_like(B)
        row_loads = torch.zeros((batch_size, mb), dtype=torch.float32, device=device)
        total_edges = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        k2 = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        out = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        steps: list[Tensor] = []
        entropy_sum = torch.zeros((), dtype=torch.float32, device=device)
        temp = max(float(temperature), 1e-8)
        degrees = B.sum(dim=1).to(torch.int64)
        for j in range(nb):
            degree_tau = self._tau_for_decision(reward_tau, 2 * j)
            step_tau = self._tau_for_decision(reward_tau, 2 * j + 1)
            chosen_degree = degrees[:, j]
            stability_mask = self._degree_stability_mask(
                degree_choices=choices,
                col_idx=j,
                nb=nb,
                total_edges_so_far=total_edges,
                k2_so_far=k2,
                max_degree=max_degree,
                eta=stability_eta,
                bhat=stability_bhat,
            )
            degree_logits = self.degree_logits(
                row_loads=row_loads,
                partial_B=B_state,
                degree_choices=choices,
                col_idx=j,
                nb=nb,
                total_edges_so_far=total_edges,
                k2_so_far=k2,
                stability_mask=stability_mask,
                reward_tau=degree_tau,
            )
            degree_ref_logits = degree_logits.detach()
            degree_logits = self.scale_logits(degree_logits, degree_tau)
            degree_logits = degree_logits + self.ttb_degree_correction(
                row_loads=row_loads,
                degree_choices=choices,
                col_idx=j,
                nb=nb,
                total_edges_so_far=total_edges,
                k2_so_far=k2,
                stability_mask=stability_mask,
                stability_bhat=stability_bhat,
                reward_tau=degree_tau,
                ref_logits=degree_ref_logits,
            )
            degree_log_probs, _degree_probs = safe_log_probs_from_logits(
                degree_logits, temperature=temp
            )
            if return_entropy:
                entropy_sum = (
                    entropy_sum + categorical_entropy(degree_log_probs, _degree_probs).sum()
                )
            degree_matches = choices.view(1, -1) == chosen_degree.view(-1, 1)
            degree_idx = degree_matches.to(torch.int64).argmax(dim=-1)
            degree_logp = degree_log_probs.gather(1, degree_idx[:, None]).squeeze(1)
            out = out + degree_logp
            column_logp = degree_logp.clone()

            for degree in choices.tolist():
                mask = chosen_degree == int(degree)
                if not bool(mask.any().item()):
                    continue
                idx_batch = mask.nonzero(as_tuple=False).squeeze(1)
                actions = action_masks_by_degree[int(degree)]
                expected_total = (
                    total_edges.index_select(0, idx_batch)
                    + float(degree)
                    + float((nb - j - 1) * mean_degree)
                )
                target_load = torch.full(
                    (int(idx_batch.numel()), mb),
                    1.0,
                    dtype=torch.float32,
                    device=device,
                ) * (expected_total[:, None] / max(1, mb))
                action_tau = (
                    step_tau.index_select(0, idx_batch)
                    if isinstance(step_tau, Tensor)
                    else step_tau
                )
                logits = self.action_logits(
                    row_loads=row_loads.index_select(0, idx_batch),
                    target_load=target_load,
                    action_masks=actions,
                    col_idx=j,
                    nb=nb,
                    degree=int(degree),
                    remaining_cols=nb - j,
                    partial_B=B_state.index_select(0, idx_batch),
                    reward_tau=action_tau,
                )
                ref_logits = logits.detach()
                logits = self.scale_logits(logits, action_tau)
                logits = logits + self.ttb_action_correction(
                    row_loads=row_loads.index_select(0, idx_batch),
                    target_load=target_load,
                    action_masks=actions,
                    col_idx=j,
                    nb=nb,
                    degree=int(degree),
                    remaining_cols=nb - j,
                    reward_tau=action_tau,
                    ref_logits=ref_logits,
                )
                log_probs, _probs = safe_log_probs_from_logits(logits, temperature=temp)
                if return_entropy:
                    # Weight degree groups by their sample counts, not equally.
                    entropy_sum = entropy_sum + categorical_entropy(log_probs, _probs).sum()
                chosen = B.index_select(0, idx_batch)[:, :, j].to(torch.float32)
                matches = (actions[None, :, :] == chosen[:, None, :]).all(dim=-1)
                action_idx = matches.to(torch.int64).argmax(dim=-1)
                action_logp = log_probs.gather(1, action_idx[:, None]).squeeze(1)
                out[idx_batch] = out.index_select(0, idx_batch) + action_logp
                column_logp[idx_batch] = column_logp.index_select(0, idx_batch) + action_logp
                row_loads[idx_batch] = row_loads.index_select(0, idx_batch) + chosen
                B_state[idx_batch, :, j] = B.index_select(0, idx_batch)[:, :, j]
            total_edges = total_edges + chosen_degree.to(torch.float32)
            k2 = k2 + (chosen_degree == 2).to(torch.float32)
            steps.append(column_logp)
        result = torch.stack(steps, dim=1) if return_steps else out
        if return_entropy:
            return result, entropy_sum / max(1, batch_size * 2 * nb)
        return result

    def _log_prob_variable_degrees_joint(
        self,
        *,
        B: Tensor,
        degree_choices: list[int],
        action_masks_by_degree: dict[int, Tensor],
        temperature: float,
        stability_eta: float,
        stability_bhat: float,
        reward_tau: Tensor | float | None,
        return_steps: bool = False,
    ) -> Tensor:
        device = self.logz.device
        B = B.to(device=device, dtype=torch.int64)
        batch_size = int(B.shape[0])
        choices = torch.tensor(
            sorted(set(int(x) for x in degree_choices)), dtype=torch.int64, device=device
        )
        max_degree = int(choices.max().item())
        B_state = torch.zeros_like(B)
        row_loads = torch.zeros((batch_size, self.mb), dtype=torch.float32, device=device)
        total_edges = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        k2 = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        out = torch.zeros((batch_size,), dtype=torch.float32, device=device)
        steps: list[Tensor] = []
        chosen_degrees = B.sum(dim=1).to(torch.int64)
        for j in range(self.nb):
            step_tau = self._tau_for_decision(reward_tau, j)
            stability_mask = self._degree_stability_mask(
                degree_choices=choices,
                col_idx=j,
                nb=self.nb,
                total_edges_so_far=total_edges,
                k2_so_far=k2,
                max_degree=max_degree,
                eta=stability_eta,
                bhat=stability_bhat,
            )
            logits, joint_actions, joint_degrees, valid = self._joint_variable_action_logits(
                row_loads=row_loads,
                partial_B=B_state,
                degree_choices=choices,
                action_masks_by_degree=action_masks_by_degree,
                col_idx=j,
                total_edges_so_far=total_edges,
                k2_so_far=k2,
                stability_mask=stability_mask,
                stability_bhat=stability_bhat,
                reward_tau=step_tau,
            )
            log_probs, _probs = safe_log_probs_from_logits(
                logits, temperature=temperature, mask=valid
            )
            chosen = B[:, :, j].to(torch.float32)
            matches = (joint_actions[None, :, :] == chosen[:, None, :]).all(dim=-1)
            matches = matches & (joint_degrees[None, :] == chosen_degrees[:, j : j + 1])
            idx = matches.to(torch.int64).argmax(dim=-1)
            column_logp = log_probs.gather(1, idx[:, None]).squeeze(1)
            out = out + column_logp
            steps.append(column_logp)
            row_loads = row_loads + chosen
            B_state[:, :, j] = B[:, :, j]
            total_edges = total_edges + chosen_degrees[:, j].to(torch.float32)
            k2 = k2 + (chosen_degrees[:, j] == 2).to(torch.float32)
        return torch.stack(steps, dim=1) if return_steps else out

    def log_prob_variable_degree_steps(
        self,
        *,
        B: Tensor,
        degree_choices: list[int],
        action_masks_by_degree: dict[int, Tensor],
        temperature: float,
        stability_eta: float,
        stability_bhat: float,
        reward_tau: Tensor | float | None = None,
    ) -> Tensor:
        return self.log_prob_variable_degrees(
            B=B,
            degree_choices=degree_choices,
            action_masks_by_degree=action_masks_by_degree,
            temperature=temperature,
            stability_eta=stability_eta,
            stability_bhat=stability_bhat,
            reward_tau=reward_tau,
            return_steps=True,
        )

    def log_prob_steps(
        self,
        *,
        B: Tensor,
        base_degrees: list[int],
        action_masks_by_degree: dict[int, Tensor],
        temperature: float,
        reward_tau: Tensor | float | None = None,
    ) -> Tensor:
        device = self.logz.device
        B = B.to(device=device, dtype=torch.int64)
        batch_size, mb, nb = B.shape
        B_state = torch.zeros_like(B)
        row_loads = torch.zeros((batch_size, mb), dtype=torch.float32, device=device)
        total_edges = float(sum(base_degrees))
        target_load = torch.full(
            (batch_size, mb), total_edges / max(1, mb), dtype=torch.float32, device=device
        )
        steps: list[Tensor] = []
        temp = max(float(temperature), 1e-8)
        for j, degree in enumerate(base_degrees):
            step_tau = self._tau_for_decision(reward_tau, j)
            actions = action_masks_by_degree[int(degree)]
            logits = self.action_logits(
                row_loads=row_loads,
                target_load=target_load,
                action_masks=actions,
                col_idx=j,
                nb=nb,
                degree=int(degree),
                remaining_cols=nb - j,
                partial_B=B_state,
                reward_tau=step_tau,
            )
            ref_logits = logits.detach()
            logits = self.scale_logits(logits, step_tau)
            logits = logits + self.ttb_action_correction(
                row_loads=row_loads,
                target_load=target_load,
                action_masks=actions,
                col_idx=j,
                nb=nb,
                degree=int(degree),
                remaining_cols=nb - j,
                reward_tau=step_tau,
                ref_logits=ref_logits,
            )
            log_probs, _probs = safe_log_probs_from_logits(logits, temperature=temp)
            chosen = B[:, :, j].to(torch.float32)
            matches = (actions[None, :, :] == chosen[:, None, :]).all(dim=-1)
            idx = matches.to(torch.int64).argmax(dim=-1)
            steps.append(log_probs.gather(1, idx[:, None]).squeeze(1))
            row_loads = row_loads + chosen
            B_state[:, :, j] = B[:, :, j]
        return torch.stack(steps, dim=1)

    def flow_values(
        self,
        *,
        row_loads_prefix: Tensor,
        total_edges: Tensor | float,
        B_prefixes: Tensor | None = None,
    ) -> Tensor:
        batch_size, n_prefix, mb = row_loads_prefix.shape
        device = row_loads_prefix.device
        nb = max(1, n_prefix - 1)
        total = torch.as_tensor(total_edges, dtype=row_loads_prefix.dtype, device=device)
        if total.ndim == 0:
            total = total.expand(batch_size)
        total = total.reshape(batch_size, 1, 1)
        target = total.expand(batch_size, n_prefix, mb) / max(1, mb)
        row_norm = row_loads_prefix / max(1.0, float(nb))
        gap = (target - row_loads_prefix) / max(1.0, float(nb))
        t = torch.arange(n_prefix, dtype=row_loads_prefix.dtype, device=device).view(1, n_prefix, 1)
        scalars = torch.cat(
            [
                t.expand(batch_size, n_prefix, 1) / max(1, nb),
                (nb - t).expand(batch_size, n_prefix, 1) / max(1, nb),
                row_loads_prefix.mean(dim=2, keepdim=True) / max(1.0, float(mb * nb)),
                torch.ones((batch_size, n_prefix, 1), dtype=row_loads_prefix.dtype, device=device),
            ],
            dim=-1,
        )
        if self.state_mode == "graph":
            if B_prefixes is None:
                raise ValueError("graph state mode requires B_prefixes for flow")
            flat_B = B_prefixes.to(device=device, dtype=torch.float32).reshape(
                batch_size * n_prefix, self.mb, self.nb
            )
            flat_rows = row_loads_prefix.reshape(batch_size * n_prefix, self.mb)
            progress = (t.expand(batch_size, n_prefix, 1) / max(1, nb)).reshape(
                batch_size * n_prefix, 1
            )
            _check_h, global_h = self._graph_encode(
                partial_B=flat_B, row_loads=flat_rows, progress=progress
            )
            features = torch.cat([global_h.reshape(batch_size, n_prefix, -1), scalars], dim=-1)
            return self.graph_flow_net(features).squeeze(-1)
        features = torch.cat([row_norm, gap, scalars], dim=-1)
        if self.state_mode == "matrix":
            if B_prefixes is None:
                raise ValueError("matrix state mode requires B_prefixes for flow")
            flat_B = B_prefixes.to(dtype=row_loads_prefix.dtype).reshape(
                batch_size, n_prefix, self.mb * self.nb
            )
            features = torch.cat([features, flat_B], dim=-1)
        return self.flow_net(features).squeeze(-1)


def _lift_base_matrix_batch_worker(
    payload: tuple[list[list[list[int]]], int, list[int], str],
) -> Tensor:
    torch.set_num_threads(1)
    b_lists, z, seeds, lift_mode = payload
    hs = [
        lift_base_matrix(
            torch.tensor(b_list, dtype=torch.int64),
            z=int(z),
            seed=int(seed),
            device=torch.device("cpu"),
            mode=str(lift_mode),
        )
        for b_list, seed in zip(b_lists, seeds)
    ]
    return torch.stack(hs, dim=0)


def lift_base_batch(
    B: Tensor,
    *,
    z: int,
    seed_base: int,
    device: torch.device,
    lift_mode: str,
    lift_executor: ProcessPoolExecutor | None = None,
    lift_workers: int = 0,
    lift_chunk_size: int = 1,
    lift_worker_batch_size: int = 1,
) -> Tensor:
    B_cpu = B.detach().to("cpu", dtype=torch.int64)
    if int(lift_workers) <= 1 and lift_executor is None:
        Hs = [
            lift_base_matrix(
                b, z=z, seed=seed_base + 1009 * i, device=torch.device("cpu"), mode=lift_mode
            )
            for i, b in enumerate(B_cpu)
        ]
        H_cpu = torch.stack(Hs, dim=0)
    else:
        worker_batch = max(1, int(lift_worker_batch_size))
        payloads = []
        for s in range(0, int(B_cpu.shape[0]), worker_batch):
            e = min(int(B_cpu.shape[0]), s + worker_batch)
            payloads.append(
                (
                    [B_cpu[i].tolist() for i in range(s, e)],
                    int(z),
                    [int(seed_base + 1009 * i) for i in range(s, e)],
                    str(lift_mode),
                )
            )
        if lift_executor is None:
            with ProcessPoolExecutor(max_workers=int(lift_workers)) as ex:
                chunks = list(
                    ex.map(
                        _lift_base_matrix_batch_worker,
                        payloads,
                        chunksize=max(1, int(lift_chunk_size)),
                    )
                )
        else:
            chunks = list(
                lift_executor.map(
                    _lift_base_matrix_batch_worker, payloads, chunksize=max(1, int(lift_chunk_size))
                )
            )
        H_cpu = torch.cat(chunks, dim=0)
    return H_cpu.to(device=device, dtype=torch.int64)


def mean_row_std(B: Tensor) -> float:
    loads = B.sum(dim=1).to(torch.float32)
    return float(loads.std(dim=1, unbiased=False).mean().item())


@torch.no_grad()
def summarize_base_diversity(B: Tensor) -> dict[str, float]:
    """Permutation-sensitive diversity of a sampled protograph population."""
    B_cpu = B.detach().to("cpu", dtype=torch.int64)
    batch = int(B_cpu.shape[0])
    flat = B_cpu.reshape(batch, -1)
    unique_count = int(torch.unique(flat, dim=0).shape[0])
    degrees = B_cpu.sum(dim=1)
    degree_sequence_count = int(torch.unique(degrees, dim=0).shape[0])
    histogram_signatures = {
        tuple(sorted((int(d), int(c)) for d, c in zip(*torch.unique(row, return_counts=True))))
        for row in degrees
    }
    if batch > 1:
        pairwise = torch.pdist(flat.to(torch.float32), p=1) / max(1, int(flat.shape[1]))
        pairwise_mean = float(pairwise.mean().item())
        pairwise_p10 = float(torch.quantile(pairwise, 0.10).item())
    else:
        pairwise_mean = 0.0
        pairwise_p10 = 0.0
    return {
        "base_unique_count": float(unique_count),
        "base_unique_frac": float(unique_count / max(1, batch)),
        "base_degree_sequence_count": float(degree_sequence_count),
        "base_degree_histogram_count": float(len(histogram_signatures)),
        "base_pairwise_hamming_mean": pairwise_mean,
        "base_pairwise_hamming_p10": pairwise_p10,
    }
