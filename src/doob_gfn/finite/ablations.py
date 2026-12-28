"""Slope constraints from Appendix C.2. All variants retain the reserve logit."""

import math
import torch
from torch.nn import functional as F


def slope_matrix(dtype=torch.float64, device="cpu"):
    p = torch.arange(1, 14, dtype=dtype, device=device) / 14
    indicator = (
        torch.arange(14, device=device)[None, :] < torch.arange(1, 14, device=device)[:, None]
    ).to(dtype)
    return (indicator - p[:, None]) / (14 * p * (1 - p))[:, None], torch.logit(p)


def unbounded_coefficients(eta):
    A, _ = slope_matrix(eta.dtype, eta.device)
    p = torch.arange(1, 14, dtype=eta.dtype, device=eta.device) / 14
    q = p + p * (1 - p) * ((eta - eta[..., :1]) @ A.T)
    return torch.cat([q[..., :1], q[..., 1:] - q[..., :-1], 1 - q[..., -1:]], -1)


BIAS = math.log(math.expm1(1 / 14))
SCALE = 1 / (14 * (1 - math.exp(-1 / 14)))


def monotone(eta):
    # Retain the 14-output head; centered coordinates span all 13 effective logits.
    z = eta - eta.mean(-1, keepdim=True)
    active = F.softplus(BIAS + SCALE * z[..., :13])
    return torch.cat([active, torch.zeros_like(active[..., :1])], -1)


def coefficients(eta, variant):
    if variant == "UF":
        return unbounded_coefficients(eta)
    if variant == "CM":
        return monotone(eta)
    if variant != "SF":
        raise ValueError(variant)
    A, b = slope_matrix(eta.dtype, eta.device)
    q = torch.sigmoid((eta - eta[..., :1]) @ A.T + b)
    return torch.cat([q[..., :1], q[..., 1:] - q[..., :-1], 1 - q[..., -1:]], -1)
