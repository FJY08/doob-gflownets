"""Temperature-dependent child backward policy.

No PF encoder parameters are shared. All PB parameters live inside policy and
therefore participate in the original policy/global clipping and Adam update.
"""

import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .models import mlp

PB_SPEC = "learned_independent_child_mlp_v1"


class Backward(nn.Module):
    def __init__(self, graph, seed):
        super().__init__()
        self.grid = graph
        # Constructor RNG is isolated; initialization has no method label.
        with torch.random.fork_rng(devices=[]):
            self.encoder = mlp([graph.ft.shape[1], 128, 128], last_activation=True)
            self.head = mlp([129, 64, graph.dag.backward_mask.shape[1]])
            derived = int(
                np.random.SeedSequence([92802, graph.namespace, seed]).generate_state(1, np.uint64)[
                    0
                ]
            ) % (2**63 - 1)
            for name, layer in self.named_modules():
                if isinstance(layer, nn.Linear):
                    label = f"{derived}:backward.{name}:{tuple(layer.weight.shape)}"
                    key = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little") % (
                        2**63 - 1
                    )
                    generator = torch.Generator().manual_seed(key)
                    nn.init.xavier_uniform_(layer.weight, generator=generator)
                    nn.init.zeros_(layer.bias)
            with torch.no_grad():
                self.head[-1].weight.zero_()
                self.head[-1].bias.zero_()
        mask = graph.dag.backward_mask.copy()
        mask[graph.root, 0] = True  # unused root padding, never an actual reverse edge
        self.register_buffer("mask", torch.as_tensor(mask, device=graph.device), persistent=False)
        self.to(graph.device)

    def log_probs(self, children, beta):
        g = self.grid
        children = torch.as_tensor(children, device=g.device, dtype=torch.long).reshape(-1)
        b = torch.as_tensor(beta, device=g.device, dtype=g.ft.dtype).reshape(-1)
        h = self.encoder(g.ft[children])
        hh = h[None].expand(len(b), -1, -1)
        bb = (b / 12)[:, None, None].expand(-1, len(children), 1)
        logits = self.head(torch.cat([hh, bb], -1))
        return F.log_softmax(logits.masked_fill(~self.mask[children][None], -torch.inf), -1)
