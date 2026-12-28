"""State-only control: identical conditional-PB tensors, temperature feature zero.

PF, initialization, sampler, joint four-temperature TB and optimizer settings
remain frozen. Only learned PB replaces the uniform reverse-edge probability.
"""

import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from demo.models import Model as OriginalModel, mlp

PB_SPEC = "learned_state_only_pb_matched_zero_temperature_feature_v1"


class Backward(nn.Module):
    def __init__(self, grid, seed):
        super().__init__()
        self.grid = grid
        with torch.random.fork_rng(devices=[]):
            self.encoder = mlp([7 * grid.D + 1, 128, 128], last_activation=True)
            self.head = mlp([129, 64, grid.D])
            derived = int(
                np.random.SeedSequence([92802, grid.D, seed]).generate_state(1, np.uint64)[0]
            ) % (2**63 - 1)
            for name, layer in self.named_modules():
                if isinstance(layer, nn.Linear):
                    label = f"{derived}:backward.{name}:{tuple(layer.weight.shape)}"
                    key = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little") % (
                        2**63 - 1
                    )
                    gen = torch.Generator().manual_seed(key)
                    nn.init.xavier_uniform_(layer.weight, generator=gen)
                    nn.init.zeros_(layer.bias)
            self.head[-1].weight.data.zero_()
            self.head[-1].bias.data.zero_()
        self.to(grid.device)

    def log_probs(self, children, beta):
        g = self.grid
        children = torch.as_tensor(children, device=g.device, dtype=torch.long).reshape(-1)
        # Only the number of beta conditions is used; no beta value enters PB.
        n_beta = torch.as_tensor(beta).numel()
        h = self.encoder(g.ft[children])
        dummy = torch.zeros((len(children), 1), device=g.device, dtype=h.dtype)
        logits = self.head(torch.cat([h, dummy], -1))
        mask = g.coordinates(children) > 0
        # Unused root/padding has one dummy reverse action to avoid log-softmax NaN.
        mask[:, 0] |= children == 0
        return F.log_softmax(logits.masked_fill(~mask, -torch.inf), -1)[None].expand(n_beta, -1, -1)


class Model(OriginalModel):
    def __init__(self, grid, method, seed):
        if method != "logit":
            raise ValueError("This isolated experiment permits Logit only")
        super().__init__(grid, method, seed)
        self.policy.backward = Backward(grid, seed)


def trajectory_log_pb(model, paths, beta):
    g = model.policy.grid
    valid = paths.valid & (paths.actions != g.D)
    strides = np.r_[g.H ** np.arange(g.D - 1, -1, -1), 0]
    children = np.where(valid, paths.parents + strides[paths.actions], 0)
    reverse = np.where(valid, paths.actions, 0)
    ids, inverse = np.unique(children.reshape(-1), return_inverse=True)
    logp = model.policy.backward.log_probs(ids, beta)
    inverse = torch.as_tensor(inverse.reshape(paths.parents.shape), device=g.device)
    reverse = torch.as_tensor(reverse, device=g.device)
    selected = logp[:, inverse, reverse]
    mask = torch.as_tensor(valid, device=g.device)
    return torch.where(mask[None], selected, 0.0).sum(-1)


def tb_loss(model, paths, beta, terminal_u):
    g = model.policy.grid
    ids, inverse = np.unique(paths.parents.reshape(-1), return_inverse=True)
    logp = F.log_softmax(model.policy.logits(ids, beta), -1)
    inverse = torch.as_tensor(inverse.reshape(paths.parents.shape), device=g.device)
    actions = torch.as_tensor(paths.actions, device=g.device)
    valid = torch.as_tensor(paths.valid, device=g.device)
    selected = logp[:, inverse, actions]
    sums = torch.where(valid[None], selected, 0.0).sum(-1)
    b = torch.as_tensor(beta, device=g.device, dtype=torch.float32)
    u = torch.as_tensor(terminal_u, device=g.device, dtype=torch.float32)
    delta = (
        model.logZ(b)[:, None] + sums - trajectory_log_pb(model, paths, beta) - b[:, None] * u[None]
    )
    return delta.square().mean(), delta


def update(model, optimizer, paths, beta, terminal_u):
    optimizer.zero_grad(set_to_none=True)
    loss, _ = tb_loss(model, paths, beta, terminal_u)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 5, error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(model.logZ.parameters(), 5, error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    if not bool(torch.isfinite(loss)):
        raise ArithmeticError("nonfinite TB loss")
    optimizer.step()
    return float(loss.detach())
