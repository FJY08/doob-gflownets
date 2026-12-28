"""Explicit finite action DAGs, including parallel edges and terminal copies."""

from dataclasses import dataclass, field
from pathlib import Path
import json
import numpy as np


@dataclass
class FiniteDAG:
    features: np.ndarray
    children: np.ndarray
    reverse_actions: np.ndarray
    backward_mask: np.ndarray
    rank: np.ndarray
    terminal_utility: np.ndarray
    terminal_log_base: np.ndarray | None = None
    root: int = 0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.features = np.asarray(self.features, dtype=np.float32)
        self.children = np.asarray(self.children, dtype=np.int64)
        self.reverse_actions = np.asarray(self.reverse_actions, dtype=np.int64)
        self.backward_mask = np.asarray(self.backward_mask, dtype=bool)
        self.rank = np.asarray(self.rank, dtype=np.int64)
        self.terminal_utility = np.asarray(self.terminal_utility, dtype=np.float64)
        if self.terminal_log_base is None:
            self.terminal_log_base = np.zeros_like(self.terminal_utility)
        self.terminal_log_base = np.asarray(self.terminal_log_base, dtype=np.float64)

    @property
    def n(self):
        return self.children.shape[0]

    @property
    def t(self):
        return self.terminal_utility.size

    @property
    def m(self):
        return self.n + self.t

    @property
    def actions(self):
        return self.children.shape[1]

    def validate(self):
        assert self.children.ndim == 2 and self.n > 0 and self.t > 0
        assert self.features.ndim == 2 and self.features.shape[0] == self.m
        assert self.features.shape[1] > 0 and np.isfinite(self.features).all()
        assert np.all(self.features[: self.n, -1] == 0)
        assert np.all(self.features[self.n :, -1] == 1)
        assert self.rank.shape == (self.m,) and np.all(self.rank >= 0)
        assert self.reverse_actions.shape == self.children.shape
        assert self.backward_mask.ndim == 2 and self.backward_mask.shape[0] == self.m
        assert self.backward_mask.shape[1] > 0 and 0 <= self.root < self.n
        assert self.terminal_utility.shape == self.terminal_log_base.shape == (self.t,)
        assert (
            np.isfinite(self.terminal_utility).all() and np.isfinite(self.terminal_log_base).all()
        )
        assert np.all((self.terminal_utility >= 0) & (self.terminal_utility <= 1))
        valid = self.children >= 0
        assert np.all(self.children[~valid] == -1) and valid.any(axis=1).all()
        assert np.all(self.reverse_actions[~valid] == -1)
        parents, actions = np.nonzero(valid)
        child = self.children[valid]
        rev = self.reverse_actions[valid]
        assert np.all(child < self.m) and np.all((rev >= 0) & (rev < self.backward_mask.shape[1]))
        assert np.all(self.rank[child] > self.rank[parents])
        assert np.array_equal(child >= self.n, actions == self.actions - 1)
        incoming = np.bincount(child, minlength=self.m)
        assert incoming[self.root] == 0
        assert np.all(np.delete(incoming, self.root) > 0), "Only root may have no incoming edge"
        assert np.all(incoming[self.n :] == 1) and np.all(rev[child >= self.n] == 0)
        keys = child * self.backward_mask.shape[1] + rev
        assert np.unique(keys).size == keys.size, (
            "Every incoming action edge needs its own reverse slot"
        )
        expected = np.zeros_like(self.backward_mask)
        expected[child, rev] = True
        assert np.array_equal(self.backward_mask, expected)
        json.dumps(self.metadata, allow_nan=False)
        # Strict rank plus a unique source and no dead internal node imply all
        # nodes are root-reachable and every path terminates at a terminal copy.
        return dict(
            nodes=self.m,
            internal=self.n,
            terminals=self.t,
            edges=int(valid.sum()),
            max_rank=int(self.rank.max()),
            status="PASS",
        )

    def save(self, path):
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez_compressed(
                stream,
                features=self.features,
                children=self.children,
                reverse_actions=self.reverse_actions,
                backward_mask=self.backward_mask,
                rank=self.rank,
                terminal_utility=self.terminal_utility,
                terminal_log_base=self.terminal_log_base,
                root=np.array(self.root),
                metadata=np.array(json.dumps(self.metadata, sort_keys=True)),
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            values = {
                k: data[k]
                for k in (
                    "features",
                    "children",
                    "reverse_actions",
                    "backward_mask",
                    "rank",
                    "terminal_utility",
                    "terminal_log_base",
                )
            }
            graph = cls(
                **values, root=int(data["root"]), metadata=json.loads(str(data["metadata"]))
            )
        graph.validate()
        return graph
