"""Plan/run complete registered matrices, then perform strictly ID-only selection."""

from pathlib import Path
import argparse, json, statistics, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from experiments.backend import METHODS, PB_MODES, read_spec, validate_pb


def select(experiment, directory, output):
    spec = read_spec(experiment)
    expected = spec["development"]
    records = []
    if output.exists():
        raise ValueError("Selection output already exists")
    for i, c in enumerate(expected):
        d = directory / f"{i:04d}"
        config = json.loads((d / "config.json").read_text())
        status = json.loads((d / "status.json").read_text())
        from experiments.integrity import read_metrics, require_fields

        if (
            status["status"] != "COMPLETE"
            or status["step"] != spec["steps"]
            or status["config"] != config
        ):
            raise ValueError(f"Incomplete or inconsistent run {i}")
        expected_config = dict(
            c,
            experiment=experiment,
            train_upper_bound=spec["B"],
            data_sha256=spec["data"][c["task"]]["sha256"],
            mode="training",
            steps=spec["steps"],
            ablation=None,
            bound=None,
            dictionary=None,
            topology_sha256=spec["topology"]["sha256"],
        )
        require_fields(config, expected_config, expected_config.keys(), str(i))
        vals = read_metrics(d / "metrics.json", spec["id_betas"], status["metrics_sha256"])
        score = statistics.mean(vals.values())
        records.append(dict(c, score=score))
    chosen = []
    candidates = []
    for family in sorted({r["family"] for r in records}):
        for method in METHODS.values():
            group = [r for r in records if r["family"] == family and r["method"] == method]
            cells = []
            for pb in PB_MODES:
                if method in ["c0", "p0"] and pb == "temperature_conditioned":
                    continue
                for lr in [0.001, 0.0003]:
                    rr = [r for r in group if r["pb"] == pb and r["lr"] == lr]
                    assert len(rr) == 3 and len({r["seed"] for r in rr}) == 3
                    cells.append(
                        dict(
                            family=family,
                            method=method,
                            pb=pb,
                            lr=lr,
                            recipe=rr[0]["recipe"],
                            mean_J=statistics.mean(r["score"] for r in rr),
                            seed_sd_J=statistics.stdev(r["score"] for r in rr),
                            seeds=sorted(r["seed"] for r in rr),
                        )
                    )
            best = min(r["mean_J"] for r in cells)
            chosen.append(
                min(
                    (r for r in cells if r["mean_J"] <= best + 1e-12),
                    key=lambda r: (PB_MODES.index(r["pb"]), r["lr"] != 0.001),
                )
            )
            candidates.extend(cells)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            dict(
                status="PASS",
                experiment=experiment,
                id_only=True,
                selected=chosen,
                candidates=candidates,
                records=records,
                id_betas=spec["id_betas"],
            ),
            indent=2,
        )
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True)
    p.add_argument("--stage", choices=["development", "confirmation", "select"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--runs", type=Path, help="Development directory for --stage select")
    p.add_argument(
        "--selection",
        type=Path,
        help="Fresh ID-only selection for confirmation; default is the supplied frozen choice",
    )
    p.add_argument("--index", type=int, help="Only one matrix index, useful for Slurm arrays")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    spec = read_spec(a.experiment)
    if a.stage == "select":
        if not a.runs:
            p.error("--runs required for selection")
        select(a.experiment, a.runs, a.output)
        return
    configs = [dict(c) for c in spec[a.stage]]
    if a.selection:
        if a.stage != "confirmation":
            p.error("Fresh selection only applies to confirmation")
        selection = json.loads(a.selection.read_text())
        if (
            selection["status"] != "PASS"
            or not selection["id_only"]
            or selection["experiment"] != a.experiment
        ):
            p.error("Selection and suite disagree")
        for c in configs:
            s = next(
                r
                for r in selection["selected"]
                if r["family"] == c["family"] and r["method"] == c["method"]
            )
            for k in ["pb", "lr", "recipe"]:
                c[k] = s[k]
    indices = range(len(configs)) if a.index is None else [a.index]
    for i in indices:
        if not 0 <= i < len(configs):
            p.error("Index outside matrix")
        c = configs[i]
        validate_pb(c["method"], c["pb"])
        method = next(k for k, v in METHODS.items() if v == c["method"])
        cmd = [
            sys.executable,
            str(ROOT / "scripts/train.py"),
            "--experiment",
            a.experiment,
            "--map",
            c["task"],
            "--method",
            method,
            "--seed",
            str(c["seed"]),
            "--pb",
            c["pb"],
            "--lr",
            str(c["lr"]),
            "--recipe",
            c["recipe"],
            "--steps",
            "15000",
            "--device",
            a.device,
            "--threads",
            str(a.threads),
            "--betas",
            "id" if a.stage == "development" else "full",
            "--output",
            str(a.output / f"{i:04d}"),
        ]
        if a.dry_run:
            print(json.dumps(dict(index=i, config=c, command=cmd)))
        else:
            subprocess.run(cmd, check=True)
    print(
        json.dumps(dict(status="PLAN" if a.dry_run else "COMPLETE", conditions=len(list(indices))))
    )


if __name__ == "__main__":
    main()
