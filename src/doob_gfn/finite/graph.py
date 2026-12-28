"""Explicit adapter: generic DAG structure with the original numeric conventions."""

import math
import numpy as np
import torch
from .dag import FiniteDAG


class Graph:
    @classmethod
    def from_dag(cls, dag, namespace=4, stop_bias=-math.log(8), max_length=61, device="cpu"):
        dag.validate()
        if np.any(dag.terminal_log_base != 0):
            raise ValueError("This original-recipe batch requires logR0=0")
        self = cls()
        self.dag = dag
        self.n, self.t, self.actions = dag.n, dag.t, dag.actions
        self.root, self.namespace = dag.root, int(namespace)
        self.max_length, self.stop_bias = int(max_length), float(stop_bias)
        self.device = torch.device(device)
        valid = dag.children >= 0
        children = np.where(valid, dag.children, np.arange(dag.n)[:, None])
        incoming = dag.backward_mask.sum(-1)
        backward = (-np.log(np.maximum(incoming[children], 1))).astype(np.float32)
        # Incoming-action count is exact integer -> float64 log -> one FP32 cast.
        self.ft = torch.as_tensor(dag.features, device=device)
        self.ct = torch.as_tensor(children, dtype=torch.long, device=device)
        self.mt = torch.as_tensor(valid, dtype=torch.bool, device=device)
        self.pbt = torch.as_tensor(backward, device=device)
        self.utility = dag.terminal_utility
        self.mask = valid
        self.children = children
        return self

    @classmethod
    def load(cls, path, device="cpu"):
        dag = FiniteDAG.load(path)
        profile = dag.metadata["original_recipe"]
        return cls.from_dag(dag, device=device, **profile)
