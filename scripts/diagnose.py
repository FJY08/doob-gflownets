"""Measure finite slope error and oracle-increment TV on a trained coverage model."""

import argparse, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.backend import sha, load_graph, load_backend, build_model
from experiments.integrity import validate_checkpoint
from analysis.slopes import diagnose


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    saved = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    c = saved["meta"]["config"]
    if (
        c["experiment"] != "hg24"
        or c["task"] not in ("k4_equal", "k16_equal")
        or c["method"] not in ("c0", "p0")
        or c["pb"] != "fixed"
        or c["dictionary"]
        or c["recipe"] != "narrow_uniform"
    ):
        p.error("Expected a fixed-PB, default-dictionary Doob or ablation run on a development map")
    spec, mods = load_backend("hg24")
    task = c["task"]
    expected = dict(
        c,
        data_sha256=spec["data"][task]["sha256"],
        topology_sha256=spec["topology"]["sha256"],
        train_upper_bound=c["bound"] or 24,
    )
    validate_checkpoint(saved, expected, spec=spec)
    g = load_graph(mods, spec, task, "cpu")
    model = build_model(mods, g, c["method"], c["seed"], "fixed")
    if c["ablation"]:
        model.policy.ablation = c["ablation"]
    model.load_state_dict(saved["model"])
    results = diagnose(model, c["ablation"] or c["method"].upper(), c["train_upper_bound"])
    results.update(
        task=task, seed=c["seed"], step=saved["meta"]["step"], checkpoint_sha256=sha(a.checkpoint)
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print("Slope RMSE", results["slope"]["sibling_centered_rmse"])
    for key, v in results["variants"].items():
        print(key, v["tv"])


if __name__ == "__main__":
    main()
