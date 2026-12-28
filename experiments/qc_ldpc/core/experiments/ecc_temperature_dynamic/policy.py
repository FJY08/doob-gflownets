"""Full-space graph policies with explicit degree/subset child states.

The legacy sampler/rescorer and graph operations are reused. Only six active
legacy modules are retained; obsolete experimental heads are never constructed
as part of the resulting model or used by any run.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from c0_bases import basis_spec, validate_spec

CORE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CORE), str(CORE / "examples/rayleigh_protograph_upper")]
from run_autoregressive_upper import AutoregressiveBaseColumnPolicy as LegacyPolicy

LOG_SCALE = math.log(32768)
METHODS = ("gfn", "c0", "p0", "layer", "logit", "hybrid")
BASE_MODULES = (
    "check_in",
    "var_in",
    "check_update",
    "var_update",
    "graph_degree_net",
    "graph_action_net",
)


def mlp(widths, activation=nn.SiLU, last_activation=False):
    layers = []
    for i, (n, m) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(n, m))
        if i < len(widths) - 2 or last_activation:
            layers.append(activation())
    return nn.Sequential(*layers)


class TemperatureLayers(nn.Module):
    """Four hidden layers, re-injecting the temperature embedding at each layer."""

    def __init__(self, features, width):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(features + 32, width)] + [nn.Linear(width + 32, width) for _ in range(3)]
        )
        self.output = nn.Linear(width + 32, 1)

    def forward(self, features, embedding):
        e = embedding[:, None, :].expand(-1, features.shape[1], -1)
        h = features
        for layer in self.layers:
            h = F.silu(layer(torch.cat([h, e], -1)))
        return self.output(torch.cat([h, e], -1)).squeeze(-1)


class DynamicPolicy(LegacyPolicy):
    def __init__(
        self,
        method="gfn",
        width=128,
        seed=71,
        graph_rounds=2,
        child_chunk=256,
        checkpoint_children=True,
        c0_basis=None,
    ):
        nn.Module.__init__(self)
        if method not in METHODS:
            raise ValueError(method)
        self.method, self.width = method, int(width)
        self.mb, self.nb, self.state_mode, self.variable_action_mode = 8, 16, "graph", "factorized"
        self.graph_rounds, self.graph_hidden_dim = graph_rounds, width
        self.child_chunk, self.checkpoint_children = child_chunk, checkpoint_children
        self.conditioning_enabled = True
        # Compatibility switches suppress every legacy temperature path. New
        # conditioning is implemented only in the degree/subset overrides below.
        self.temperature_conditional = False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            legacy = LegacyPolicy(
                mb=8, nb=16, hidden_dim=width, state_mode="graph", graph_rounds=graph_rounds
            )
        for name in BASE_MODULES:
            setattr(self, name, getattr(legacy, name))
        self.logz = nn.Parameter(torch.tensor(0.0))
        if method != "gfn":
            self.hZ = mlp([1, 64, 64, 1], nn.LeakyReLU)
        if method in ("c0", "p0"):
            self.state_encoder = mlp([128 + 9 * width + 4, width, width], last_activation=True)
        if method == "c0":
            self.c0_basis = validate_spec(c0_basis) if c0_basis is not None else basis_spec()
            self.eta = mlp([width, width, width, len(self.c0_basis["centres"]) + 2])
            self.register_buffer("mu", torch.tensor(self.c0_basis["centres"], dtype=torch.float32))
            self.register_buffer(
                "basis_width", torch.tensor(self.c0_basis["widths"], dtype=torch.float64)
            )
        if method == "p0":
            self.q_raw = nn.Linear(width, 1)
            self.r_raw = mlp([width + 1, width, width, 1])
        if method in ("layer", "logit", "hybrid"):
            self.E = mlp([1, 32, 32], nn.LeakyReLU, last_activation=True)
        if method in ("logit", "hybrid"):
            self.T_raw = mlp([32, 32, 1], nn.LeakyReLU)
        if method in ("layer", "hybrid"):
            self.degree_layers = TemperatureLayers(width + 8, width)
            self.action_layers = TemperatureLayers(3 * width + 7, width)
        self._initialize_new(seed)

    def _initialize_new(self, seed):
        for name, module in self.named_modules():
            if not isinstance(module, nn.Linear) or name.split(".")[0] in BASE_MODULES:
                continue
            label = f"dynamic-v1:{seed}:{name}:{tuple(module.weight.shape)}"
            derived = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little") % (
                2**63 - 1
            )
            gen = torch.Generator().manual_seed(derived)
            nn.init.xavier_uniform_(module.weight, generator=gen)
            nn.init.zeros_(module.bias)
            if name in (
                "eta.4",
                "q_raw",
                "r_raw.4",
                "degree_layers.output",
                "action_layers.output",
            ):
                nn.init.normal_(module.weight, 0, 0.01, generator=gen)
        with torch.no_grad():
            if hasattr(self, "hZ"):
                self.hZ[-1].weight.zero_()
                self.hZ[-1].bias.zero_()
            if hasattr(self, "T_raw"):
                self.T_raw[-1].weight.zero_()
                self.T_raw[-1].bias.fill_(math.log(math.expm1(1 - 1e-4)))

    def _tau_action_correction(self, features, reward_tau, *, graph):
        return features.new_zeros(features.shape[:-1])

    def _tau_degree_correction(self, features, reward_tau, *, graph):
        return features.new_zeros(features.shape[:-1])

    def scale_logits(self, logits, reward_tau):
        return logits

    # Compatibility hooks in the inherited sampler are always zero. No obsolete
    # field is registered, trained, evaluated or used as a comparison method.
    def ttb_degree_correction(self, *, row_loads, degree_choices, **kwargs):
        return row_loads.new_zeros((len(row_loads), len(degree_choices)))

    def ttb_action_correction(self, *, row_loads, action_masks, **kwargs):
        return row_loads.new_zeros((len(row_loads), len(action_masks)))

    def beta(self, reward_tau, batch, like):
        if reward_tau is None:
            raise ValueError("Conditional policy requires reward_tau")
        tau = torch.as_tensor(reward_tau, device=like.device, dtype=torch.float32).reshape(-1)
        if tau.numel() == 1:
            tau = tau.expand(batch)
        if tau.numel() != batch or bool(((tau <= 0) | torch.isnan(tau)).any()):
            raise ValueError("reward_tau must be positive scalar or per-trajectory vector")
        # Positive infinity is the internal legacy-sampler representation of
        # physical beta=0. Serialized experiment settings use finite beta.
        return LOG_SCALE / tau

    def logz_beta(self, beta):
        if self.method == "gfn":
            return self.logz.expand_as(beta)
        x = beta.reshape(-1, 1) / 12
        return self.logz + (self.hZ(x) - self.hZ(torch.zeros_like(x))).squeeze(-1)

    def actor_parameters(self):
        for name, p in self.named_parameters():
            if name == "logz" or name.startswith("hZ."):
                continue
            if self.method in ("layer", "hybrid") and name.startswith(
                ("graph_degree_net.", "graph_action_net.")
            ):
                continue
            yield p

    def z_parameters(self):
        return [self.logz] + (list(self.hZ.parameters()) if hasattr(self, "hZ") else [])

    def basis(self, beta):
        x = beta.double().reshape(-1, 1)
        mu = self.mu.double()
        tau = self.basis_width.double()
        a = torch.sigmoid(-mu / tau)
        b = (tau * (F.softplus((x - mu) / tau) - F.softplus(-mu / tau)) - x * a) / (1 - a)
        return torch.cat([x, b, torch.zeros_like(x)], -1).to(beta.dtype)

    def field(self, h, beta):
        if self.method == "c0":
            return (torch.softmax(self.eta(h), -1) * self.basis(beta)).sum(-1)
        t = beta / (beta + 12)
        return beta * torch.sigmoid(self.q_raw(h)).squeeze(-1) + t * 8 * torch.tanh(
            self.r_raw(torch.cat([h, t[:, None]], -1))
        ).squeeze(-1)

    def _encode_child(self, b, column, phase, pending):
        check, glob = self._graph_encode(partial_B=b, row_loads=b.sum(2), progress=column / 16)
        meta = torch.stack(
            [
                torch.full_like(pending, column / 16),
                torch.full_like(pending, phase),
                pending / 8,
                torch.full_like(pending, float(column == 16)),
            ],
            -1,
        )
        features = torch.cat([b.float().flatten(1), check.flatten(1), glob, meta], -1)
        return self.state_encoder(features)

    def child_embeddings(self, b, column, phase, pending):
        chunks = []
        for start in range(0, len(b), self.child_chunk):
            bb = b[start : start + self.child_chunk]
            pp = pending[start : start + self.child_chunk]

            def encode(x, y):
                return self._encode_child(x, column, phase, y)

            if self.checkpoint_children and self.training and torch.is_grad_enabled():
                chunks.append(checkpoint(encode, bb, pp, use_reentrant=False))
            else:
                chunks.append(encode(bb, pp))
        return torch.cat(chunks)

    def _scale(self, beta):
        return F.softplus(self.T_raw(self.E(beta[:, None] / 12))) + 1e-4

    def degree_logits(self, **kwargs):
        base = super().degree_logits(**kwargs)
        if self.method == "gfn" or not self.conditioning_enabled:
            return base
        b = kwargs["partial_B"]
        n = len(b)
        ds = kwargs["degree_choices"]
        a = len(ds)
        j = kwargs["col_idx"]
        beta = self.beta(kwargs.get("reward_tau"), n, b)
        if self.method in ("c0", "p0"):
            child = b[:, None].expand(-1, a, -1, -1).reshape(-1, 8, 16).clone()
            pending = ds.float()[None, :].expand(n, -1).reshape(-1)
            h = self.child_embeddings(child, j, 1.0, pending)
            result = base + self.field(h, beta[:, None].expand(-1, a).reshape(-1)).reshape(n, a)
        elif self.method == "logit":
            result = base / self._scale(beta)
        else:
            f = self._degree_features(**kwargs)
            result = self.degree_layers(f, self.E(beta[:, None] / 12))
            if self.method == "hybrid":
                result = result / self._scale(beta)
        return result.masked_fill(~kwargs["stability_mask"], -1.0e9)

    def action_logits(self, **kwargs):
        base = super().action_logits(**kwargs)
        if self.method == "gfn" or not self.conditioning_enabled:
            return base
        b = kwargs["partial_B"]
        n = len(b)
        actions = kwargs["action_masks"]
        a = len(actions)
        j = kwargs["col_idx"]
        beta = self.beta(kwargs.get("reward_tau"), n, b)
        if self.method in ("c0", "p0"):
            child = b[:, None].expand(-1, a, -1, -1).clone()
            child[:, :, :, j] = actions.to(child.dtype)[None]
            child = child.reshape(-1, 8, 16)
            h = self.child_embeddings(child, j + 1, 0.0, torch.zeros(n * a, device=b.device))
            result = base + self.field(h, beta[:, None].expand(-1, a).reshape(-1)).reshape(n, a)
        elif self.method == "logit":
            result = base / self._scale(beta)
        else:
            f = self._action_features(**kwargs)
            result = self.action_layers(f, self.E(beta[:, None] / 12))
            if self.method == "hybrid":
                result = result / self._scale(beta)
        return result

    def _degree_features(
        self,
        *,
        row_loads,
        partial_B,
        degree_choices,
        col_idx,
        nb,
        total_edges_so_far,
        k2_so_far,
        stability_mask,
        **kwargs,
    ):
        n = len(row_loads)
        a = len(degree_choices)
        mb = self.mb
        _, glob = self._graph_encode(
            partial_B=partial_B, row_loads=row_loads, progress=col_idx / max(1, nb)
        )
        d = degree_choices.to(row_loads).view(1, a, 1).expand(n, a, 1)

        def expand(x):
            return x.view(n, 1, 1).expand(n, a, 1)

        scalars = torch.cat(
            [
                d / mb,
                torch.full_like(d, col_idx / max(1, nb - 1)),
                torch.full_like(d, (nb - col_idx) / nb),
                expand(row_loads.mean(1, keepdim=True)) / (mb * nb),
                expand(row_loads.std(1, unbiased=False, keepdim=True)) / nb,
                expand(total_edges_so_far) / (mb * nb),
                expand(k2_so_far.to(row_loads)) / nb,
                stability_mask.to(row_loads).view(n, a, 1),
            ],
            -1,
        )
        return torch.cat([glob[:, None, :].expand(n, a, -1), scalars], -1)

    def _action_features(
        self,
        *,
        row_loads,
        target_load,
        action_masks,
        col_idx,
        nb,
        degree,
        remaining_cols,
        partial_B,
        **kwargs,
    ):
        n = len(row_loads)
        a = len(action_masks)
        check, glob = self._graph_encode(
            partial_B=partial_B, row_loads=row_loads, progress=col_idx / max(1, nb)
        )
        action = action_masks.to(row_loads)
        after = row_loads[:, None, :] + action[None, :, :]
        gap = (target_load[:, None, :].expand(n, a, self.mb) - after) / max(1.0, float(nb))
        selected = torch.einsum("am,bmh->bah", action, check)
        selected_load = ((row_loads / nb)[:, None, :] * action[None, :, :]).sum(
            -1, keepdim=True
        ) / degree
        selected_gap = (gap * action[None, :, :]).sum(-1, keepdim=True) / degree
        scalar = (
            torch.tensor(
                [col_idx / max(1, nb - 1), degree / self.mb, remaining_cols / nb, 1.0],
                device=row_loads.device,
                dtype=row_loads.dtype,
            )
            .view(1, 1, -1)
            .expand(n, a, -1)
        )
        return torch.cat(
            [
                glob[:, None, :].expand(n, a, -1),
                selected / degree,
                selected / degree,
                selected_load,
                selected_gap,
                gap.abs().mean(-1, keepdim=True),
                scalar,
            ],
            -1,
        )

    def _field_many(self, h, beta):
        if self.method == "c0":
            return self.basis(beta) @ torch.softmax(self.eta(h), -1).T
        t = beta / (beta + 12)
        hh = h[None].expand(len(beta), -1, -1)
        tt = t[:, None, None].expand(-1, len(h), 1)
        r = 8 * torch.tanh(self.r_raw(torch.cat([hh, tt], -1))).squeeze(-1)
        return beta[:, None] * torch.sigmoid(self.q_raw(h)).squeeze(-1)[None] + t[:, None] * r

    def _many_logits(self, kind, beta, **kw):
        n = len(kw["partial_B"])
        j = kw["col_idx"]
        b = kw["partial_B"]
        is_degree = kind == "degree"
        a = len(kw["degree_choices"] if is_degree else kw["action_masks"])
        base = super().degree_logits(**kw) if is_degree else super().action_logits(**kw)
        if self.method == "gfn" or not self.conditioning_enabled:
            return base[None].expand(len(beta), -1, -1)
        if self.method in ("c0", "p0"):
            child = b[:, None].expand(-1, a, -1, -1).clone()
            if is_degree:
                pending = kw["degree_choices"].float()[None].expand(n, -1).reshape(-1)
                h = self.child_embeddings(child.reshape(-1, 8, 16), j, 1.0, pending)
            else:
                child[:, :, :, j] = kw["action_masks"].to(child.dtype)[None]
                h = self.child_embeddings(
                    child.reshape(-1, 8, 16), j + 1, 0.0, torch.zeros(n * a, device=b.device)
                )
            result = base[None] + self._field_many(h, beta).reshape(len(beta), n, a)
        elif self.method == "logit":
            result = base[None] / self._scale(beta)[:, None, :]
        else:
            f = self._degree_features(**kw) if is_degree else self._action_features(**kw)
            e = self.E(beta[:, None] / 12)[:, None, :].expand(-1, n, -1).reshape(len(beta) * n, 32)
            ff = f[None].expand(len(beta), -1, -1, -1).reshape(len(beta) * n, a, -1)
            head = self.degree_layers if is_degree else self.action_layers
            result = head(ff, e).reshape(len(beta), n, a)
            if self.method == "hybrid":
                result = result / self._scale(beta)[:, None, :]
        if is_degree:
            result = result.masked_fill(~kw["stability_mask"][None], -1.0e9)
        return result

    def score_temperatures(self, B, beta, action_masks_by_degree, return_entropy=False):
        """Rescore each complete trajectory at K betas; encode child states once."""
        B = B.to(self.logz.device, dtype=torch.int64)
        beta = torch.as_tensor(beta, device=B.device, dtype=torch.float32).reshape(-1)
        n = len(B)
        state = torch.zeros_like(B)
        row = torch.zeros(n, 8, device=B.device)
        edges = torch.zeros(n, device=B.device)
        k2 = torch.zeros_like(edges)
        choices = torch.tensor([2, 3, 4], device=B.device)
        out = torch.zeros(len(beta), n, device=B.device)
        entropy = torch.zeros_like(out)
        for j in range(16):
            mask = self._degree_stability_mask(
                degree_choices=choices,
                col_idx=j,
                nb=16,
                total_edges_so_far=edges,
                k2_so_far=k2,
                max_degree=4,
                eta=0.7,
                bhat=0.3,
            )
            logits = self._many_logits(
                "degree",
                beta,
                row_loads=row,
                partial_B=state,
                degree_choices=choices,
                col_idx=j,
                nb=16,
                total_edges_so_far=edges,
                k2_so_far=k2,
                stability_mask=mask,
            )
            lp = F.log_softmax(logits, -1)
            degree = B[:, :, j].sum(1)
            index = (choices[None] == degree[:, None]).long().argmax(-1)
            if not bool(mask.gather(1, index[:, None]).all()):
                raise ValueError("Trajectory contains masked degree")
            out = out + lp.gather(2, index[None, :, None].expand(len(beta), -1, 1)).squeeze(-1)
            if return_entropy:
                entropy = entropy - (lp.exp() * lp.clamp_min(-100)).sum(-1)
            for d in (2, 3, 4):
                idx = torch.where(degree == d)[0]
                if not len(idx):
                    continue
                actions = action_masks_by_degree[d]
                target = ((edges[idx] + d + (15 - j) * 3)[:, None] / 8).expand(-1, 8)
                logits = self._many_logits(
                    "action",
                    beta,
                    row_loads=row[idx],
                    partial_B=state[idx],
                    target_load=target,
                    action_masks=actions,
                    col_idx=j,
                    nb=16,
                    degree=d,
                    remaining_cols=16 - j,
                )
                lp = F.log_softmax(logits, -1)
                selected = B[idx, :, j].float()
                match = (actions[None] == selected[:, None]).all(-1)
                if not bool(match.any(-1).all()):
                    raise ValueError("Trajectory has an invalid column")
                action = match.long().argmax(-1)
                term = lp.gather(2, action[None, :, None].expand(len(beta), -1, 1)).squeeze(-1)
                out = out.index_add(1, idx, term)
                if return_entropy:
                    entropy = entropy.index_add(1, idx, -(lp.exp() * lp.clamp_min(-100)).sum(-1))
            row = row + B[:, :, j].float()
            state = state.clone()
            state[:, :, j] = B[:, :, j]
            edges = edges + degree.float()
            k2 = k2 + (degree == 2).float()
        return (out, entropy.mean(1) / 32) if return_entropy else out
