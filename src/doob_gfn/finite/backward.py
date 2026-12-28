"""Temperature-independent child-state PB. No temperature feature is permitted.

No PF encoder parameters are shared. All PB parameters live inside policy and
therefore participate in the original policy/global clipping and Adam update.
"""

import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .models import Model as OriginalModel, mlp

PB_SPEC = "learned_state_only_child_mlp_v2"


class Backward(nn.Module):
    def __init__(self, graph, seed):
        super().__init__()
        self.grid = graph
        # Constructor RNG is isolated; initialization has no method label.
        with torch.random.fork_rng(devices=[]):
            self.encoder = mlp([graph.ft.shape[1], 128, 128], last_activation=True)
            self.head = mlp([128, 64, graph.dag.backward_mask.shape[1]])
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
        # beta is used ONLY to preserve the caller's leading batch dimension.
        # Values never enter the encoder, head, logits, or backward probabilities.
        n_beta = torch.as_tensor(beta).numel()
        h = self.encoder(g.ft[children])
        logits = self.head(h)
        logp = F.log_softmax(logits.masked_fill(~self.mask[children], -torch.inf), -1)
        return logp.unsqueeze(0).expand(n_beta, -1, -1)


class Model(OriginalModel):
    def __init__(self, graph, method, seed, namespace=4):
        super().__init__(graph, method, seed, namespace)
        self.policy.backward = Backward(graph, seed)


def trajectory_log_pb(model, paths, beta):
    g = model.policy.grid
    valid = paths.valid & (paths.actions != g.actions - 1)
    # Terminal-copy STOP and padding contribute exactly zero, with no PB gradient.
    children = g.children[paths.parents, paths.actions]
    reverse = g.dag.reverse_actions[paths.parents, paths.actions]
    safe_children = np.where(valid, children, g.root)
    safe_reverse = np.where(valid, reverse, 0)
    ids, inverse = np.unique(safe_children.reshape(-1), return_inverse=True)
    logp = model.policy.backward.log_probs(ids, beta)
    inverse = torch.as_tensor(inverse.reshape(paths.parents.shape), device=g.device)
    reverse = torch.as_tensor(safe_reverse, device=g.device)
    selected = logp[:, inverse, reverse]
    mask = torch.as_tensor(valid, device=g.device)
    return torch.where(mask[None], selected, 0.0).sum(-1)


def tb_loss(model, paths, beta, utility):
    g = model.policy.grid
    ids, inverse = np.unique(paths.parents.reshape(-1), return_inverse=True)
    logp = F.log_softmax(model.policy.logits(ids, beta), dim=-1)
    inverse = torch.as_tensor(inverse.reshape(paths.parents.shape), device=g.device)
    actions = torch.as_tensor(paths.actions, device=g.device)
    selected = logp[:, inverse, actions]
    valid = torch.as_tensor(paths.valid, device=g.device)
    sums = torch.where(valid[None], selected, 0.0).sum(-1)
    b = torch.as_tensor(beta, dtype=torch.float32, device=g.device)
    pb = trajectory_log_pb(model, paths, beta)
    u = torch.as_tensor(utility, dtype=torch.float32, device=g.device)
    delta = model.logZ(b)[:, None] + sums - pb - b[:, None] * u[None]
    return delta.square().mean(), delta


def update(model, optimizer, paths, beta, utility):
    optimizer.zero_grad(set_to_none=True)
    loss, _ = tb_loss(model, paths, beta, utility)
    if not torch.isfinite(loss):
        raise FloatingPointError("NONFINITE_LOSS")
    loss.backward()
    norms = {
        name: float(torch.nn.utils.clip_grad_norm_(module.parameters(), 5, error_if_nonfinite=True))
        for name, module in [("policy", model.policy), ("logZ", model.logZ)]
    }
    norms["global"] = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    )
    optimizer.step()
    if not torch.isfinite(torch.cat([p.detach().reshape(-1) for p in model.parameters()])).all():
        raise FloatingPointError("NONFINITE_PARAMETERS")
    return dict(loss=float(loss.detach()), grad_norms=norms)
