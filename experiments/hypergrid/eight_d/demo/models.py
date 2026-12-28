"""Five frozen actor definitions, sharing only reproducible initial tensors."""

import hashlib
import math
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
    def __init__(self, n):
        super().__init__()
        self.hZ = mlp([1, 64, 64, 1], nn.LeakyReLU)
        self.z_ref = nn.Parameter(torch.tensor(math.log(n)))

    def forward(self, beta):
        x = beta.reshape(-1, 1) / 12
        return self.z_ref + (self.hZ(x) - self.hZ(torch.zeros_like(x))).squeeze(-1)


class Policy(nn.Module):
    def __init__(self, grid, method):
        super().__init__()
        self.grid, self.method = grid, method
        D, f = grid.D, 7 * grid.D + 1
        if method in ("p0", "c0", "logit"):
            self.encoder = mlp([f, 128, 128], last_activation=True)
        if method in ("p0", "c0"):
            self.base = mlp([128, 128, D + 1])
        if method == "p0":
            self.q_raw = nn.Linear(128, 1)
            self.r_raw = mlp([129, 128, 128, 1])
        if method == "c0":
            self.eta = mlp([128, 128, 128, 14])
            self.register_buffer("mu", torch.tensor([0.5, 1, 2, 3, 4, 6, 8, 12, 16, 20, 28, 40]))
        if method in ("layer", "logit", "hybrid"):
            self.E = mlp([1, 32, 32], nn.LeakyReLU, last_activation=True)
        if method in ("layer", "hybrid"):
            self.enc1 = nn.Linear(f + 32, 128)
            self.enc2 = nn.Linear(160, 128)
            self.fc1 = nn.Linear(160, 128)
            self.fc2 = nn.Linear(160, 128)
            self.fc_out = nn.Linear(160, D + 1)
        if method == "logit":
            self.alpha = mlp([128, 160, 160, D + 1])
        if method in ("logit", "hybrid"):
            self.T_raw = mlp([32, 32, 1], nn.LeakyReLU)

    def basis(self, beta):
        # Float64 avoids cancellation very near beta=0; cast back, no clamp.
        x = beta.double().reshape(-1, 1)
        mu = self.mu.double()
        tau = 0.5 + 0.25 * mu
        a = torch.sigmoid(-mu / tau)
        b = (tau * (F.softplus((x - mu) / tau) - F.softplus(-mu / tau)) - x * a) / (1 - a)
        return torch.cat([x, b, torch.zeros_like(x)], -1).to(beta.dtype)

    def scale(self, embedding):
        return F.softplus(self.T_raw(embedding)) + 1e-4

    def field_from_h(self, h, beta):
        """All beta by all children, preserving differentiable reuse."""
        if self.method == "c0":
            return self.basis(beta) @ torch.softmax(self.eta(h), -1).T
        t = beta / (beta + 12)
        hh = h.unsqueeze(0).expand(len(beta), -1, -1)
        tt = t[:, None, None].expand(-1, len(h), 1)
        r = 8 * torch.tanh(self.r_raw(torch.cat([hh, tt], -1))).squeeze(-1)
        return beta[:, None] * torch.sigmoid(self.q_raw(h)).squeeze(-1)[None, :] + t[:, None] * r

    def field(self, children, beta):
        return self.field_from_h(self.encoder(self.grid.ft[children]), beta)

    def logits(self, parents, beta, deduplicate=True):
        """Shape [conditions, parents, actions]. No reward or oracle access."""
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
                # Evaluate each unique child only; parent-only rows do not need fields.
                cids, cinv = torch.unique(children.reshape(-1), return_inverse=True)
                hc = h[torch.searchsorted(allids, cids)]
                field = self.field_from_h(hc, beta)[:, cinv].reshape(
                    len(beta), len(parents), g.D + 1
                )
            else:
                hp = self.encoder(g.ft[parents])
                hc = self.encoder(g.ft[children.reshape(-1)])
                field = self.field_from_h(hc, beta).reshape(len(beta), len(parents), g.D + 1)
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
        """One temperature per parent, used only in on-policy sampling."""
        g = self.grid
        if self.method in ("p0", "c0"):
            hp = self.encoder(g.ft[parents])
            hc = self.encoder(g.ft[g.ct[parents]])
            if self.method == "c0":
                field = (torch.softmax(self.eta(hc), -1) * self.basis(beta)[:, None, :]).sum(-1)
            else:
                t = beta / (beta + 12)
                tt = t[:, None, None].expand(-1, g.D + 1, 1)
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
    def __init__(self, grid, method, seed):
        super().__init__()
        self.policy = Policy(grid, method)
        self.logZ = LogZ(grid.n)
        self.initialize(seed)
        self.to(grid.device)

    def initialize(self, seed):
        # Semantic module name + tensor shape pairing; independent of creation order.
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
            out.bias[-1] = -math.log(p.grid.H / 2)
            if hasattr(p, "T_raw"):
                p.T_raw[-1].weight.zero_()
                p.T_raw[-1].bias.fill_(math.log(math.expm1(1 - 1e-4)))
            self.logZ.hZ[-1].weight.zero_()
            self.logZ.hZ[-1].bias.zero_()

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())
