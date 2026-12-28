"""Fixed-budget BG sampling and FP32 cross-temperature trajectory balance."""

from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F
from .recipes import Streams as Streams


@dataclass
class Paths:
    parents: np.ndarray
    actions: np.ndarray
    valid: np.ndarray
    terminals: np.ndarray
    log_pb: np.ndarray


class Sampler:
    def __init__(self, policy, capture=True):
        self.policy, self.grid = policy, policy.grid
        g = self.grid
        self.beta = torch.zeros(4, device=g.device)
        self.uniforms = torch.zeros((128, g.max_length), dtype=torch.float64, device=g.device)
        self.graph = None
        if capture and g.ft.is_cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.no_grad():
                self._execute()
                self._execute()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph), torch.no_grad():
                self.outputs = self._execute()

    def _execute(self):
        g = self.grid
        beta = self.beta.repeat_interleave(32)
        state = torch.full((128,), g.root, dtype=torch.long, device=g.device)
        alive = torch.ones(128, dtype=torch.bool, device=g.device)
        terminal = torch.full_like(state, -1)
        corrections = torch.zeros((), dtype=torch.int64, device=g.device)
        slots = torch.arange(g.actions, device=g.device)
        parents, actions, valid, backward = [], [], [], []
        for t in range(g.max_length):
            logits = self.policy.paired_logits(state, beta)
            prob = 0.98 * torch.softmax(logits, dim=-1) + 0.02 * g.mt[state] / g.mt[state].sum(
                -1, keepdim=True
            )
            raw = (self.uniforms[:, t, None] >= prob.cumsum(-1)[:, :-1]).sum(-1)
            last_legal = torch.where(g.mt[state], slots, -1).amax(-1)
            corrections = corrections + (alive & (raw > last_legal)).sum()
            action = torch.minimum(raw, last_legal)
            action = torch.where(alive, action, g.actions - 1)
            parents.append(state)
            actions.append(action)
            valid.append(alive)
            backward.append(torch.where(alive, g.pbt[state, action], 0.0))
            stop = alive & (action == g.actions - 1)
            terminal = torch.where(stop, g.ct[state, action] - g.n, terminal)
            alive = alive & ~stop
            state = torch.where(alive, g.ct[state, action] % g.n, g.root)
        self._corrections = corrections
        return (
            torch.stack(parents, 1),
            torch.stack(actions, 1),
            torch.stack(valid, 1),
            terminal,
            torch.stack(backward, 1).sum(-1),
        )

    @torch.no_grad()
    def __call__(self, beta, uniforms):
        self.beta.copy_(torch.as_tensor(beta, device=self.beta.device))
        self.uniforms.copy_(torch.as_tensor(uniforms, device=self.uniforms.device))
        if self.graph is None:
            output = self._execute()
        else:
            self.graph.replay()
            output = self.outputs
        result = Paths(*(tensor.cpu().numpy().copy() for tensor in output))
        if np.any(result.terminals < 0) or np.any(result.terminals >= self.grid.t):
            raise RuntimeError("Trajectory did not terminate within registered bound")
        self.last_corrections = int(self._corrections.item())
        return result


def make_optimizer(model, lr=0.001):
    if lr not in (0.001, 0.0003):
        raise ValueError("Unregistered learning rate")
    return torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)


def tb_loss(model, paths, beta, utility):
    if hasattr(model.policy, "backward"):
        from .backward import tb_loss as learned_loss

        return learned_loss(model, paths, beta, utility)
    g = model.policy.grid
    ids, inverse = np.unique(paths.parents.reshape(-1), return_inverse=True)
    logp = F.log_softmax(model.policy.logits(ids, beta), dim=-1)
    inverse = torch.as_tensor(inverse.reshape(paths.parents.shape), device=g.device)
    actions = torch.as_tensor(paths.actions, device=g.device)
    selected = logp[:, inverse, actions]
    valid = torch.as_tensor(paths.valid, device=g.device)
    sums = torch.where(valid[None], selected, 0.0).sum(-1)
    b = torch.as_tensor(beta, dtype=torch.float32, device=g.device)
    pb = torch.as_tensor(paths.log_pb, dtype=torch.float32, device=g.device)
    u = torch.as_tensor(utility, dtype=torch.float32, device=g.device)
    delta = model.logZ(b)[:, None] + sums - pb[None] - b[:, None] * u[None]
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
