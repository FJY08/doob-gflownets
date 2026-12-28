"""Complete terminal laws, FP64 depth/action push, no repair or sampling."""

import numpy as np
import torch


def softmax(x, axis=-1):
    w = np.exp(x - x.max(axis=axis, keepdims=True))
    return w / w.sum(axis=axis, keepdims=True)


def eval_betas():
    return np.unique(
        np.concatenate(
            (
                np.arange(0.0, 48.0001, 0.5),
                np.geomspace(48.0, 2000.0, 65),
                [96.0, 192.0, 384.0, 768.0, 1000.0, 1250.0, 1500.0, 2000.0],
            )
        )
    )


def ordered_push(probabilities, graph):
    dag = graph.dag
    if probabilities.shape != (graph.n, graph.actions):
        raise ValueError("Wrong probability shape")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise FloatingPointError("Invalid probabilities")
    if np.any(probabilities[~graph.mask] != 0) or np.max(abs(probabilities.sum(-1) - 1)) > 1e-12:
        raise FloatingPointError("Invalid action mass/support")
    arriving = np.zeros(dag.m, dtype=np.float64)
    arriving[dag.root] = 1.0
    for depth in np.unique(dag.rank[: dag.n]):
        layer = np.flatnonzero(dag.rank[: dag.n] == depth)
        for start in range(0, len(layer), 4096):
            ids = layer[start : start + 4096]
            mass = arriving[ids].copy()
            # STOP first, then each increment slot: preserves original grid order.
            for action in [graph.actions - 1, *range(graph.actions - 1)]:
                legal = graph.mask[ids, action]
                child = graph.children[ids[legal], action]
                np.add.at(arriving, child, mass[legal] * probabilities[ids[legal], action])
    terminal = arriving[graph.n :]
    if not np.isfinite(terminal).all() or abs(terminal.sum() - 1) > 1e-10:
        raise FloatingPointError("Terminal mass failure")
    return terminal


def target_law(graph, beta):
    reward = float(beta) * graph.utility
    return softmax(reward - reward.max())


def metrics(policy, target, utility):
    p, q = policy > 0, target > 0
    return dict(
        full_terminal_tv=float(0.5 * np.abs(policy - target).sum()),
        policy_mass=float(policy.sum()),
        target_mass=float(target.sum()),
        mean_utility=float(policy @ utility),
        target_mean_utility=float(target @ utility),
        entropy=float(-np.sum(policy[p] * np.log(policy[p]))),
        target_entropy=float(-np.sum(target[q] * np.log(target[q]))),
        policy_zero_states=int((policy == 0).sum()),
        target_zero_states=int((target == 0).sum()),
    )


@torch.no_grad()
def full_laws(model, betas=None):
    g = model.policy.grid
    betas = eval_betas() if betas is None else np.asarray(betas, dtype=np.float64)
    laws, rows = [], []
    previous = None
    for lower in range(0, len(betas), 8):
        block = betas[lower : lower + 8]
        prob = np.empty((len(block), g.n, g.actions), dtype=np.float64)
        for start in range(0, g.n, 4096):
            ids = torch.arange(start, min(start + 4096, g.n), device=g.device)
            logits = model.policy.logits(ids, block.astype(np.float32)).double().cpu().numpy()
            if not np.isfinite(logits[:, g.mask[start : start + len(ids)]]).all():
                raise FloatingPointError("Nonfinite legal logits")
            prob[:, start : start + len(ids)] = softmax(
                logits - logits.max(-1, keepdims=True), axis=-1
            )
        for offset, beta in enumerate(block):
            law = ordered_push(prob[offset], g)
            target = target_law(g, beta)
            row = dict(
                beta=float(beta),
                **metrics(law, target, g.utility),
                legal_probability_underflows=int(((prob[offset] == 0) & g.mask).sum()),
                adjacent_target_tv=0.0
                if previous is None
                else float(0.5 * np.abs(target - previous).sum()),
            )
            laws.append(law)
            rows.append(row)
            previous = target
    return np.asarray(laws), rows
