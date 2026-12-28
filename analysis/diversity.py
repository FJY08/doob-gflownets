"""Degree-composition entropy and WL Vendi score for a library of base graphs."""

from collections import Counter
import hashlib
import numpy as np
import networkx as nx


def entropy(vals):
    p = np.array(list(Counter(vals).values()), float)
    p /= p.sum()
    return float(-sum(p * np.log2(p)))


def graph(b):
    g = nx.Graph()
    g.add_nodes_from((i, {"kind": "c" if i < 8 else "v"}) for i in range(24))
    g.add_edges_from((int(i), int(j + 8)) for i, j in zip(*np.where(b)))
    return g


def features(g):
    labels = {i: g.nodes[i]["kind"] for i in g}
    feat = Counter()
    result = []
    for depth in range(4):
        feat.update((depth, l) for l in labels.values())
        result.append(feat.copy())
        labels = {
            i: hashlib.sha256(
                repr((labels[i], sorted(labels[j] for j in g[i]))).encode()
            ).hexdigest()
            for i in g
        }
    return result


def vendi(ff):
    keys = {k: j for j, k in enumerate(set().union(*(f.keys() for f in ff)))}
    x = np.zeros((len(ff), len(keys)))
    for i, f in enumerate(ff):
        for k, v in f.items():
            x[i, keys[k]] = v
    x /= np.linalg.norm(x, axis=1)[:, None]
    k = x @ x.T
    assert np.allclose(np.diag(k), 1)
    e = np.linalg.eigvalsh(k / len(k))
    assert e.min() > -1e-9
    e = e[e > 1e-14]
    return float(np.exp(-sum(e * np.log(e))))


def diversity(matrices):
    """Analyze all proposals, including any that fail the lifted rank check."""
    batch = np.asarray(matrices)
    if (
        batch.ndim != 3
        or batch.shape[1:] != (8, 16)
        or len(batch) == 0
        or not np.isin(batch, [0, 1]).all()
    ):
        raise ValueError("Expected a nonempty library of binary 8 x 16 matrices")
    batch = batch.astype(int)
    return dict(
        degree_entropy=entropy([tuple(np.bincount(b.sum(0), minlength=9)) for b in batch]),
        wl_vendi_h2=vendi([features(graph(b))[2] for b in batch]),
    )
