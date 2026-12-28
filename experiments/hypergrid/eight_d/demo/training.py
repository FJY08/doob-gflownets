"""Sampling and standard joint trajectory balance; no exact target access."""

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class Trajectories:
    parents: np.ndarray
    actions: np.ndarray
    valid: np.ndarray
    terminals: np.ndarray
    log_pb: np.ndarray


class Streams:
    def __init__(self, seed, D):
        self.temperature = np.random.default_rng(np.random.SeedSequence([seed, D, 7001]))
        self.rollout = np.random.default_rng(np.random.SeedSequence([seed, D, 7002]))

    def draw(self, B, max_length):
        draws = self.temperature.random((2, 4))
        beta = np.where(draws[0] < 0.1, 0.0, draws[1] * B).astype(np.float32)
        # Preserve generator precision: casting a draw just below 1 to float32
        # can round it to 1 and violate inverse-CDF sampling's [0,1) contract.
        uniforms = self.rollout.random((128, max_length))
        return beta, uniforms

    def state_dict(self):
        return {k: getattr(self, k).bit_generator.state for k in ("temperature", "rollout")}

    def load_state_dict(self, state):
        for k, v in state.items():
            getattr(self, k).bit_generator.state = v


def legal_inverse_cdf(prob, mask, uniforms):
    """Preserve old draws; only retract a candidate beyond the last legal edge.

    The 8D graph always has legal STOP in its final slot, so this protection
    does not change its old sampler. It covers FP32 tail gaps in generic masks
    without renormalizing the CDF or changing any in-support random draws.
    """
    cdf = prob.cumsum(-1)
    candidate = (uniforms[..., None] >= cdf[..., :-1]).sum(-1)
    slots = torch.arange(mask.shape[-1], device=mask.device)
    last_legal = torch.where(mask, slots, -1).max(-1).values
    return torch.minimum(candidate, last_legal)


def sample_table(policy, beta, uniforms):
    """Small 2D graph: no-gradient policy table, then CPU DAG rollout."""
    from scipy.special import softmax

    g = policy.grid
    batch = len(uniforms)
    with torch.no_grad():
        logits = policy.logits(np.arange(g.n), beta).double().cpu().numpy()
    p = 0.98 * softmax(logits, axis=-1) + 0.02 * g.mask / g.mask.sum(-1, keepdims=True)
    state = np.zeros(batch, np.int64)
    alive = np.ones(batch, bool)
    parents = np.zeros_like(uniforms, dtype=np.int64)
    actions = np.full_like(parents, g.D)
    valid = np.zeros_like(parents, bool)
    terminals = np.full(batch, -1, np.int64)
    pb = np.zeros(uniforms.shape, np.float32)
    ci = np.repeat(np.arange(4), batch // 4)
    for step in range(g.max_length):
        parents[:, step] = state
        valid[:, step] = alive
        cdf = np.cumsum(p[ci, state], -1)
        cdf[:, -1] = 1
        a = (uniforms[:, step, None] >= cdf[:, :-1]).sum(-1)
        a = np.where(alive, a, g.D)
        actions[:, step] = a
        pb[:, step] = np.where(alive, g.log_pb[state, a], 0)
        stop = alive & (a == g.D)
        terminals[stop] = state[stop]
        alive = alive & ~stop
        state = np.where(alive, g.children[state, a] % g.n, 0)
    if alive.any() or (terminals < 0).any():
        raise ArithmeticError("missing STOP")
    return Trajectories(parents, actions, valid, terminals, pb.sum(-1))


class DeviceSampler:
    """Fixed-size 4D rollout; optional CUDA graph replays the same operations.

    All random draws are explicit inputs, capture consumes no RNG. Parameters
    remain live: graph replay reads their current storage after Adam updates.
    """

    def __init__(self, policy, capture=True, exploration=0.02):
        self.policy = policy
        self.exploration = exploration
        g = policy.grid
        self.beta = torch.zeros(4, device=g.device)
        self.uniforms = torch.zeros((128, g.max_length), device=g.device, dtype=torch.float64)
        self.graph = None
        if capture and g.device.type == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.no_grad():
                for _ in range(2):
                    self._execute()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(self.graph):
                self.outputs = self._execute()

    def _execute(self):
        g = self.policy.grid
        device = g.device
        beta = self.beta.repeat_interleave(32)
        state = torch.zeros(128, dtype=torch.long, device=device)
        alive = torch.ones(128, dtype=torch.bool, device=device)
        terminals = torch.full_like(state, -1)
        ps, aa, vv, pbs = [], [], [], []
        for t in range(g.max_length):
            logits = self.policy.paired_logits(state, beta)
            prob = (1 - self.exploration) * torch.softmax(logits, -1) + self.exploration * g.mt[
                state
            ] / g.mt[state].sum(-1, keepdim=True)
            a = legal_inverse_cdf(prob, g.mt[state], self.uniforms[:, t])
            a = torch.where(alive, a, g.D)
            ps.append(state)
            aa.append(a)
            vv.append(alive)
            pbs.append(torch.where(alive, g.pbt[state, a], 0.0))
            stop = alive & (a == g.D)
            terminals = torch.where(stop, state, terminals)
            alive = alive & ~stop
            state = torch.where(alive, g.ct[state, a] % g.n, 0)
        return (
            torch.stack(ps, 1),
            torch.stack(aa, 1),
            torch.stack(vv, 1),
            terminals,
            torch.stack(pbs, 1).sum(-1),
        )

    def __call__(self, beta, uniforms):
        self.beta.copy_(torch.as_tensor(beta, device=self.beta.device))
        self.uniforms.copy_(torch.as_tensor(uniforms, device=self.beta.device))
        with torch.no_grad():
            if self.graph is not None:
                self.graph.replay()
                outputs = self.outputs
            else:
                outputs = self._execute()
        result = Trajectories(*(x.cpu().numpy().copy() for x in outputs))
        if (result.terminals < 0).any() or (result.valid.sum(1) < 1).any():
            raise ArithmeticError("invalid trajectory termination")
        return result


def tb_loss(model, paths, beta, terminal_u, deduplicate=True):
    g = model.policy.grid
    parents = paths.parents.reshape(-1)
    if deduplicate:
        ids, inverse = np.unique(parents, return_inverse=True)
    else:
        ids, inverse = parents, np.arange(len(parents))
    logp = torch.log_softmax(model.policy.logits(ids, beta), -1)
    inverse = torch.as_tensor(inverse.reshape(paths.parents.shape), device=g.device)
    actions = torch.as_tensor(paths.actions, device=g.device)
    selected = logp[:, inverse, actions]
    valid = torch.as_tensor(paths.valid, device=g.device)
    sums = torch.where(valid[None, :, :], selected, 0.0).sum(-1)
    b = torch.as_tensor(beta, dtype=torch.float32, device=g.device)
    log_pb = torch.as_tensor(paths.log_pb, device=g.device)
    u = torch.as_tensor(terminal_u, dtype=torch.float32, device=g.device)
    delta = model.logZ(b)[:, None] + sums - log_pb[None, :] - b[:, None] * u[None, :]
    return delta.square().mean(), delta


def update(model, optimizer, paths, beta, terminal_u):
    optimizer.zero_grad(set_to_none=True)
    loss, delta = tb_loss(model, paths, beta, terminal_u)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 5, error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(model.logZ.parameters(), 5, error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    if not bool(torch.isfinite(loss)):
        raise ArithmeticError("nonfinite TB loss")
    optimizer.step()
    return float(loss.detach())
