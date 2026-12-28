"""CPU example on a small two-dimensional grid. No files or data downloads needed."""

import math
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
import numpy as np
from doob_gfn.finite import training, models, evaluation
from doob_gfn.finite.dag import FiniteDAG
from doob_gfn.finite.graph import Graph


def grid(side=5):
    n = side**2
    ids = np.arange(n)
    xy = np.column_stack(np.unravel_index(ids, (side, side)))
    moves = xy < side - 1
    children = np.column_stack([np.where(moves, ids[:, None] + [side, 1], -1), ids + n])
    reverse = np.column_stack([np.where(moves, [0, 1], -1), np.zeros(n, dtype=int)])
    incoming = np.zeros((2 * n, 2), dtype=bool)
    incoming[:n] = xy > 0
    incoming[n:, 0] = True
    features = np.column_stack([np.tile(xy / (side - 1), (2, 1)), np.repeat([0, 1], n)])
    rank = np.r_[xy.sum(1), np.full(n, 2 * side - 1)]
    utility = np.exp(-((xy - [side - 2, 1]) ** 2).sum(1) / 2)
    dag = FiniteDAG(features, children, reverse, incoming, rank, utility)
    return Graph.from_dag(dag, namespace=2, stop_bias=-math.log(4), max_length=2 * side - 1)


def main():
    torch.set_num_threads(1)
    g = grid()
    model = models.make_model(g, "c0", 7)
    optimizer = training.make_optimizer(model)
    sampler = training.Sampler(model.policy)
    streams = training.Streams(7, g.namespace, g.max_length, "narrow_uniform")
    _, initial = evaluation.full_laws(model, [0.0, 8.0, 24.0])
    for _ in range(300):
        beta, uniforms = streams.draw()
        paths = sampler(beta, uniforms)
        training.update(model, optimizer, paths, beta, g.utility[paths.terminals])
    with TemporaryDirectory() as folder:
        path = Path(folder) / "weights.pt"
        torch.save(model.state_dict(), path)
        restored = models.make_model(g, "c0", 0)
        restored.load_state_dict(torch.load(path, weights_only=True))
        _, final = evaluation.full_laws(restored, [0.0, 8.0, 24.0])
    for a, b in zip(initial, final):
        print(
            f"beta={b['beta']:4g}  exact TV: {a['full_terminal_tv']:.4f} -> {b['full_terminal_tv']:.4f}"
        )


if __name__ == "__main__":
    main()
