"""Read reference metrics and enforce the paper's aggregation hierarchy."""

from pathlib import Path
import csv
import json
from collections import defaultdict
from statistics import mean, stdev
from experiments.backend import ROOT, read_spec
from experiments.integrity import complete_curve, read_metrics, require_fields

RESULTS = ROOT / "paper/results"


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def group(rows, *keys):
    buckets = defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in keys)].append(r)
    return buckets


def by_seed(rows, metric, *, repeats=1, n=3):
    """Aggregate within each training seed before reporting variation across seeds."""
    batches = group(rows, "seed")
    if len(batches) != n or any(len(b) != repeats for b in batches.values()):
        raise ValueError(f"Expected {n} seeds with {repeats} observations each for {metric}")
    return [mean(float(r[metric]) for r in b) for _, b in sorted(batches.items())]


def hg_curves(suite, runs=None):
    spec = read_spec(suite)
    grid = spec["paper_betas"]
    reference = group(read(suite + "/tv.csv"), "task", "method", "seed") if runs is None else {}
    data = defaultdict(lambda: defaultdict(list))
    for index, c in enumerate(spec["confirmation"]):
        if runs is None:
            rows = reference.pop((c["task"], c["method"], str(c["seed"])))
            curve = complete_curve(rows, grid, str(index))
        else:
            folder = Path(runs) / f"{index:04d}"
            status = json.loads((folder / "status.json").read_text())
            expected = dict(
                c,
                experiment=suite,
                train_upper_bound=spec["B"],
                data_sha256=spec["data"][c["task"]]["sha256"],
                mode="training",
                steps=spec["steps"],
                ablation=None,
                bound=None,
                dictionary=None,
                topology_sha256=spec["topology"]["sha256"],
            )
            if status["status"] != "COMPLETE" or status["step"] != spec["steps"]:
                raise ValueError(f"Incomplete run {index}")
            require_fields(status["config"], expected, expected.keys(), str(index))
            full = read_metrics(
                folder / "metrics.json", spec["evaluation_betas"], status["metrics_sha256"]
            )
            lookup = {round(b, 10): v for b, v in full.items()}
            curve = {b: lookup[round(b, 10)] for b in grid}
        data[c["family"], c["method"]][c["task"]].append(curve)
    if reference:
        raise ValueError("Unregistered confirmation runs")
    for (family, method), maps in data.items():
        if len(maps) != 4 or any(len(rows) != 5 for rows in maps.values()):
            raise ValueError("Need four maps and five seeds per map")
        for beta in grid:
            means = [mean(run[beta] for run in runs_) for runs_ in maps.values()]
            yield dict(
                family=family, method=method, beta=beta, mean_tv=mean(means), map_sd=stdev(means)
            )


def mismatch():
    """Each difference uses PPO at the same seed and channel."""
    data = {
        k: by_seed(rows, "selected_bler", repeats=4)
        for k, rows in group(read("ecc/mismatch.csv"), "method", "ratio", "mode").items()
    }
    for (m, r, lam), values in data.items():
        ppo = data["ppo", "", lam]
        delta = [100 * (v - p) for v, p in zip(values, ppo)]
        yield dict(method=m, ratio=r, mode=float(lam), delta_pp=mean(delta), sd=stdev(delta))
