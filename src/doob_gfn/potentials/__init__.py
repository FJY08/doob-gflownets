"""Shared-child Doob potentials. Beta is a vector of physical inverse temperatures."""

from __future__ import annotations
import torch
from torch import Tensor, nn
from torch.nn import functional as F

CENTERS = (0.5, 1, 2, 3, 4, 6, 8, 12, 16, 20, 28, 40)


def basis(beta: Tensor, mu: Tensor, widths: Tensor | None = None) -> Tensor:
    """Linear, anchored soft hinges and zero reserve. Evaluate cancellations in FP64."""
    x = beta.double().reshape(-1, 1)
    mu = mu.double()
    tau = 0.5 + 0.25 * mu if widths is None else widths.double()
    a = torch.sigmoid(-mu / tau)
    b = (tau * (F.softplus((x - mu) / tau) - F.softplus(-mu / tau)) - x * a) / (1 - a)
    return torch.cat([x, b, torch.zeros_like(x)], -1).to(beta.dtype)


def flexible_field(h, beta, q_raw, r_raw):
    """Linear asymptote and a bounded temperature-dependent residual."""
    t = beta / (beta + 12)
    hh = h.unsqueeze(0).expand(len(beta), -1, -1)
    tt = t[:, None, None].expand(-1, len(h), 1)
    r = 8 * torch.tanh(r_raw(torch.cat([hh, tt], -1))).squeeze(-1)
    return beta[:, None] * torch.sigmoid(q_raw(h)).squeeze(-1)[None, :] + t[:, None] * r


def head(dim, hidden, out):
    return nn.Sequential(
        nn.Linear(dim, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, out),
    )


class ConvexDoob(nn.Module):
    """Convex potential with derivative in [0,1]. Maps [..., D] to [T, ...]."""

    def __init__(self, dim: int, hidden: int = 128, centers=CENTERS):
        super().__init__()
        mu = torch.as_tensor(centers, dtype=torch.float32)
        if mu.ndim != 1 or not len(mu) or not torch.isfinite(mu).all() or (mu < 0).any():
            raise ValueError("Supply a nonempty vector of finite nonnegative centers")
        self.register_buffer("mu", mu)
        self.eta = head(dim, hidden, len(mu) + 2)

    def forward(self, children: Tensor, beta: Tensor) -> Tensor:
        beta = torch.as_tensor(beta, device=children.device, dtype=children.dtype).reshape(-1)
        weights = torch.softmax(self.eta(children.reshape(-1, children.size(-1))), -1)
        return (basis(beta, self.mu) @ weights.T).reshape(len(beta), *children.shape[:-1])


class FlexibleDoob(nn.Module):
    """Flexible child potential, with the same shapes as ConvexDoob."""

    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.q_raw = nn.Linear(dim, 1)
        self.r_raw = head(dim + 1, hidden, 1)

    def forward(self, children: Tensor, beta: Tensor) -> Tensor:
        beta = torch.as_tensor(beta, device=children.device, dtype=children.dtype).reshape(-1)
        h = children.reshape(-1, children.size(-1))
        return flexible_field(h, beta, self.q_raw, self.r_raw).reshape(
            len(beta), *children.shape[:-1]
        )


def doob_log_probs(base: Tensor, potentials: Tensor, legal: Tensor) -> Tensor:
    """Combine [B,A] parent logits, [T,B,A] potentials and a [B,A] boolean mask."""
    if base.ndim != 2 or legal.shape != base.shape or legal.dtype != torch.bool:
        raise ValueError("Expected [batch, actions] logits and a matching boolean mask")
    if potentials.ndim != 3 or potentials.shape[1:] != base.shape:
        raise ValueError("Expected [temperatures, batch, actions] potentials")
    if not legal.any(-1).all():
        raise ValueError("Every parent must have a legal action")
    return F.log_softmax((base[None] + potentials).masked_fill(~legal, -torch.inf), dim=-1)
