"""K scan and fixed-width / uniform-center controls from Appendix D.4."""

import hashlib
import numpy as np
import torch
from torch import nn
from .models import make_model
from ..potentials import CENTERS

MU = np.asarray(CENTERS, dtype=np.float64)


def dictionary(variant):
    if variant == "uniform_centers":
        return np.linspace(0.5, 40, 12), 0.5 + 0.25 * MU
    if variant == "fixed_width":
        return MU, np.full(12, 2.25)
    if variant not in [f"k{i}" for i in range(1, 25)]:
        raise ValueError(variant)
    k = int(variant[1:])
    positions = np.array([0.5]) if k == 1 else np.linspace(0, 1, k)
    mu = np.interp(positions, np.linspace(0, 1, 12), MU)
    tau = 0.5 + 0.25 * mu
    return mu, tau


def build(graph, variant, seed):
    mu, tau = dictionary(variant)
    model = make_model(graph, "c0", seed, "fixed")
    k = len(mu)
    if k != 12:
        # Follow the release's semantic name+shape initializer, including the
        # discarded Xavier draw preceding its small normal output weights.
        derived = int(
            np.random.SeedSequence([91802, graph.namespace, seed]).generate_state(1, np.uint64)[0]
        ) % (2**63 - 1)
        label = f"{derived}:policy.eta.4:{(k + 2, 128)}"
        key = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little") % (2**63 - 1)
        gen = torch.Generator().manual_seed(key)
        with torch.random.fork_rng(devices=[]):
            head = nn.Linear(128, k + 2)
            nn.init.xavier_uniform_(head.weight, generator=gen)
            nn.init.zeros_(head.bias)
            nn.init.normal_(head.weight, 0, 0.01, generator=gen)
        model.policy.eta[-1] = head.to(graph.device)
    model.policy.mu = torch.as_tensor(mu, dtype=torch.float64, device=graph.device)
    model.policy.register_buffer(
        "dictionary_tau", torch.as_tensor(tau, dtype=torch.float64, device=graph.device)
    )
    return model
