"""Five actors in the independent publication implementation.

Semantic module names and arithmetic order are part of the numerical profile.
The graph supplies task-specific features, masks, terminal count and STOP bias.
"""

from ..potentials import basis, flexible_field
import hashlib
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def mlp(widths, activation=nn.SiLU, last_activation=False):
    layers = []
    for i, (n, m) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(n, m))
        if i < len(widths) - 2 or last_activation:
            layers.append(activation())
    return nn.Sequential(*layers)


class LogZ(nn.Module):
    def __init__(self, terminal_count):
        super().__init__()
        self.hZ = mlp([1, 64, 64, 1], nn.LeakyReLU)
        self.z_ref = nn.Parameter(torch.tensor(math.log(terminal_count)))

    def forward(self, beta):
        x = beta.reshape(-1, 1) / 12
        return self.z_ref + (self.hZ(x) - self.hZ(torch.zeros_like(x))).squeeze(-1)


class Policy(nn.Module):
    def __init__(self, graph, method):
        super().__init__()
        self.grid, self.method = graph, method
        actions, features = graph.actions, graph.ft.shape[1]
        if method in ("p0", "c0", "logit"):
            self.encoder = mlp([features, 128, 128], last_activation=True)
        if method in ("p0", "c0"):
            self.base = mlp([128, 128, actions])
        if method == "p0":
            self.q_raw = nn.Linear(128, 1)
            self.r_raw = mlp([129, 128, 128, 1])
        if method == "c0":
            self.eta = mlp([128, 128, 128, 14])
            self.register_buffer("mu", torch.tensor([0.5, 1, 2, 3, 4, 6, 8, 12, 16, 20, 28, 40]))
        if method in ("layer", "logit", "hybrid"):
            self.E = mlp([1, 32, 32], nn.LeakyReLU, last_activation=True)
        if method in ("layer", "hybrid"):
            self.enc1 = nn.Linear(features + 32, 128)
            self.enc2 = nn.Linear(160, 128)
            self.fc1 = nn.Linear(160, 128)
            self.fc2 = nn.Linear(160, 128)
            self.fc_out = nn.Linear(160, actions)
        if method == "logit":
            self.alpha = mlp([128, 160, 160, actions])
        if method in ("logit", "hybrid"):
            self.T_raw = mlp([32, 32, 1], nn.LeakyReLU)

    @property
    def features(self):
        return self.grid.ft

    @property
    def valid(self):
        return self.grid.mt

    def basis(self, beta):
        return basis(beta, self.mu, getattr(self, "dictionary_tau", None))

    def coefficients(self, eta):
        if hasattr(self, "ablation"):
            from .ablations import coefficients

            return coefficients(eta, self.ablation)
        return torch.softmax(eta, -1)

    def scale(self, embedding):
        return F.softplus(self.T_raw(embedding)) + 1e-4

    def field_from_h(self, h, beta):
        if self.method == "c0":
            return self.basis(beta) @ self.coefficients(self.eta(h)).T
        if self.method != "p0":
            raise ValueError("Only C0 and P0 have a shared child field")
        return flexible_field(h, beta, self.q_raw, self.r_raw)

    def field(self, children, beta):
        return self.field_from_h(self.encoder(self.grid.ft[children]), beta)

    def logits(self, parents, beta, deduplicate=True):
        g = self.grid
        parents = torch.as_tensor(parents, device=g.device, dtype=torch.long)
        beta = torch.as_tensor(beta, device=g.device, dtype=g.ft.dtype).reshape(-1)
        if self.method in ("p0", "c0"):
            children = g.ct[parents]
            if deduplicate:
                allids, inv = torch.unique(
                    torch.cat([parents, children.reshape(-1)]), return_inverse=True
                )
                h = self.encoder(g.ft[allids])
                hp = h[inv[: len(parents)]]
                cids, cinv = torch.unique(children.reshape(-1), return_inverse=True)
                hc = h[torch.searchsorted(allids, cids)]
                field = self.field_from_h(hc, beta)[:, cinv].reshape(
                    len(beta), len(parents), g.actions
                )
            else:
                hp = self.encoder(g.ft[parents])
                hc = self.encoder(g.ft[children.reshape(-1)])
                field = self.field_from_h(hc, beta).reshape(len(beta), len(parents), g.actions)
            logits = self.base(hp)[None, :, :] + field
        elif self.method == "logit":
            e = self.E(beta[:, None] / 12)
            logits = self.alpha(self.encoder(g.ft[parents]))[None, :, :] / self.scale(e)[:, None, :]
        else:
            e = self.E(beta[:, None] / 12)
            ee = e[:, None, :].expand(-1, len(parents), -1)
            h = g.ft[parents][None, :, :].expand(len(beta), -1, -1)
            for layer in [self.enc1, self.enc2, self.fc1, self.fc2]:
                h = F.silu(layer(torch.cat([h, ee], -1)))
            logits = self.fc_out(torch.cat([h, ee], -1))
            if self.method == "hybrid":
                logits = logits / self.scale(e)[:, None, :]
        return logits.masked_fill(~g.mt[parents][None, :, :], -torch.inf)

    def paired_logits(self, parents, beta):
        g = self.grid
        if self.method in ("p0", "c0"):
            hp = self.encoder(g.ft[parents])
            hc = self.encoder(g.ft[g.ct[parents]])
            if self.method == "c0":
                field = (self.coefficients(self.eta(hc)) * self.basis(beta)[:, None, :]).sum(-1)
            else:
                t = beta / (beta + 12)
                tt = t[:, None, None].expand(-1, g.actions, 1)
                field = beta[:, None] * torch.sigmoid(self.q_raw(hc)).squeeze(-1)
                field = field + t[:, None] * 8 * torch.tanh(
                    self.r_raw(torch.cat([hc, tt], -1))
                ).squeeze(-1)
            logits = self.base(hp) + field
        elif self.method == "logit":
            e = self.E(beta[:, None] / 12)
            logits = self.alpha(self.encoder(g.ft[parents])) / self.scale(e)
        else:
            e = self.E(beta[:, None] / 12)
            h = g.ft[parents]
            for layer in [self.enc1, self.enc2, self.fc1, self.fc2]:
                h = F.silu(layer(torch.cat([h, e], -1)))
            logits = self.fc_out(torch.cat([h, e], -1))
            if self.method == "hybrid":
                logits = logits / self.scale(e)
        return logits.masked_fill(~g.mt[parents], -torch.inf)


class Model(nn.Module):
    def __init__(self, graph, method, seed, namespace=4):
        super().__init__()
        method = method.lower()
        if method not in ("c0", "p0", "layer", "logit", "hybrid"):
            raise ValueError(method)
        # Constructors consume only a forked CPU stream. Actual initial tensors
        # are generated below from semantic names, independent of constructor order.
        with torch.random.fork_rng(devices=[]):
            self.policy = Policy(graph, method)
            self.logZ = LogZ(graph.t)
            derived = int(
                np.random.SeedSequence([91802, namespace, seed]).generate_state(1, np.uint64)[0]
            ) % (2**63 - 1)
            self.initialize(derived)
        self.to(graph.device)

    def initialize(self, seed):
        for name, layer in self.named_modules():
            if not isinstance(layer, nn.Linear):
                continue
            label = f"{seed}:{name}:{tuple(layer.weight.shape)}"
            key = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little") % (
                2**63 - 1
            )
            gen = torch.Generator().manual_seed(key)
            nn.init.xavier_uniform_(layer.weight, generator=gen)
            nn.init.zeros_(layer.bias)
            last = name in ("policy.q_raw", "policy.fc_out") or any(
                name == f"policy.{n}.{i}"
                for n, i in [("base", 2), ("r_raw", 4), ("eta", 4), ("alpha", 4)]
            )
            if last:
                nn.init.normal_(layer.weight, 0, 0.01, generator=gen)
        p = self.policy
        out = p.base[-1] if hasattr(p, "base") else p.alpha[-1] if hasattr(p, "alpha") else p.fc_out
        with torch.no_grad():
            out.bias[-1] = p.grid.stop_bias
            if hasattr(p, "T_raw"):
                p.T_raw[-1].weight.zero_()
                p.T_raw[-1].bias.fill_(math.log(math.expm1(1 - 1e-4)))
            self.logZ.hZ[-1].weight.zero_()
            self.logZ.hZ[-1].bias.zero_()

    @property
    def actor(self):
        return self.policy

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())


def make_model(graph, method, seed, pb="fixed"):
    if pb == "fixed":
        return Model(graph, method, seed, namespace=graph.namespace)
    if pb == "learned":
        from .backward import Model as LearnedModel

        return LearnedModel(graph, method, seed, namespace=graph.namespace)
    raise ValueError(f"Unknown backward policy: {pb}")
