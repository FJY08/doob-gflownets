"""Explicit backward-policy selection and experiment-specific frozen backends."""

from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "convex_doob": "c0",
    "flexible_doob": "p0",
    "layer": "layer",
    "logit": "logit",
    "hybrid": "hybrid",
}
PB_MODES = ("fixed", "state_only", "temperature_conditioned")
PB_FROM_CAMPAIGN = {
    "fixed": "fixed",
    "learned": "state_only",
    "conditional": "temperature_conditioned",
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_spec(experiment):
    if experiment not in ("hg6", "hg12", "hg24", "hg1000", "tfbind8"):
        raise ValueError("Unknown experiment")
    folder = "tfbind8" if experiment == "tfbind8" else "hypergrid"
    return json.loads((ROOT / "configs" / folder / (experiment + ".json")).read_text())


def load_backend(experiment):
    from doob_gfn.finite import models, graph, training, runtime, evaluation

    return read_spec(experiment), dict(
        models=models, graph=graph, training=training, runtime=runtime, evaluation=evaluation
    )


def load_graph(modules, spec, task, device):
    import numpy as np
    from doob_gfn.finite.dag import FiniteDAG

    topo = spec["topology"]
    if sha(ROOT / topo["path"]) != topo["sha256"]:
        raise ValueError("DAG topology checksum mismatch")
    record = spec["data"][task]
    path = ROOT / record["path"]
    if task == "tfbind8":
        from experiments.tfbind8.data import rewards

        u = rewards(path, record["sha256"])
    else:
        if sha(path) != record["sha256"]:
            raise ValueError("Reward checksum mismatch")
        u = np.load(path, allow_pickle=False)
    with np.load(ROOT / topo["path"], allow_pickle=False) as arrays:
        dag = FiniteDAG(**dict(arrays), terminal_utility=u)
        dag.root = int(dag.root)
    return modules["graph"].Graph.from_dag(dag, device=device, **record["profile"])


def validate_pb(method, pb, *, control=False):
    method = METHODS.get(method, method)
    if method not in METHODS.values() or pb not in PB_MODES:
        raise ValueError("Unknown method or backward policy")
    if method in ("c0", "p0") and pb == "temperature_conditioned" and not control:
        raise ValueError("Use --pb-control for the separate Appendix G diagnostic")
    return method


def build_model(modules, graph, method, seed, pb, *, control=False):
    method = validate_pb(method, pb, control=control)
    mode = "learned" if pb == "state_only" else "fixed"
    model = modules["models"].make_model(graph, method, seed, mode)
    if pb == "temperature_conditioned":
        from doob_gfn.finite.conditional import Backward

        model.policy.backward = Backward(graph, seed)
    return model


def make_streams(modules, graph, spec, seed, recipe):
    streams = modules["training"].Streams(seed, graph.namespace, graph.max_length, recipe)
    if recipe == "narrow_uniform" and spec["B"] != 24:
        import numpy as np

        draw = np.random.SeedSequence([91541, seed]).spawn(3)[0]
        u = np.random.default_rng(draw).random((15000, 4, 2), dtype=np.float64)
        streams.table = np.where(u[:, :, 0] < 0.1, 0.0, spec["B"] * u[:, :, 1])
    if spec.get("temperature_scale", 1) != 1:
        streams.table *= spec["temperature_scale"]
    return streams


def allocation(device, threads):
    import os

    limit = os.environ.get("SLURM_CPUS_PER_TASK")
    if limit and threads > int(limit):
        raise ValueError("Requested threads exceed the allocated cores")
    return dict(device=device, threads=threads)


def pb_check(model, pb):
    import numpy as np
    import torch

    if pb == "fixed":
        assert not hasattr(model.policy, "backward")
        return dict(mode=pb, temperature_independent=True)
    g = model.policy.grid
    network = model.policy.backward
    ids = np.flatnonzero(g.dag.backward_mask.sum(-1) > 1)
    ids = ids[:: max(1, len(ids) // 128)][:128]
    if not len(ids):
        raise ValueError("No multi-parent state for PB verification")
    b = torch.tensor([0.0, 1.0, 12.0, 48.0, 384.0, 2000.0], device=g.device, requires_grad=True)
    lp = network.log_probs(ids, b)
    mask = network.mask[ids]
    assert torch.isfinite(lp[:, mask]).all()
    assert torch.allclose(lp.exp().sum(-1), torch.ones_like(lp[:, :, 0]), atol=3e-7, rtol=0)
    delta = float((lp[:, mask] - lp[0:1, mask]).abs().max().detach())
    derivative = torch.autograd.grad(lp[:, mask].sum(), b, allow_unused=True)[0]
    if pb == "state_only":
        assert network.head[0].in_features == 128 and delta == 0
        assert derivative is None or torch.equal(derivative, torch.zeros_like(derivative))
    else:
        assert network.head[0].in_features == 129 and derivative is not None
    return dict(
        mode=pb,
        temperature_independent=pb == "state_only",
        max_beta_logprob_difference=delta,
        temperature_input_present=pb == "temperature_conditioned",
        normalized=True,
    )
