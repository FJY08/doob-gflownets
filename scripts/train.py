"""Train or evaluate one registered HyperGrid/TF-Bind-8 configuration."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import argparse, csv, json, sys, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from experiments.backend import (
    METHODS,
    PB_MODES,
    build_model,
    load_backend,
    load_graph,
    make_streams,
    pb_check,
    sha,
    validate_pb,
)
from experiments.backend import allocation
from experiments.integrity import validate_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True)
    p.add_argument("--map", dest="task", required=True)
    p.add_argument("--method", choices=list(METHODS), required=True)
    p.add_argument("--pb", choices=PB_MODES, default="fixed")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--lr", type=float, choices=[0.001, 0.0003], default=0.001)
    p.add_argument("--recipe", help="Omit to use the recorded method/family recipe")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument(
        "--betas", default="full", help="full, id, or comma-separated physical beta values"
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--checkpoint", type=Path, help="Evaluate saved weights without training")
    p.add_argument(
        "--resume-from",
        type=Path,
        help="Explicitly resume full optimizer/RNG state into a NEW directory",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--pb-control",
        action="store_true",
        help="Allow conditioned backward policy for Doob in Appendix G only",
    )
    p.add_argument("--ablation", choices=["UF", "SF", "CM"])
    p.add_argument(
        "--dictionary", choices=["uniform_centers", "fixed_width"] + [f"k{i}" for i in range(1, 25)]
    )
    p.add_argument(
        "--bound",
        type=int,
        choices=list(range(2, 25, 2)),
        help="Fixed-PB development-map coverage sweep",
    )
    a = p.parse_args()
    if (a.ablation or a.dictionary or a.bound) and (
        a.experiment != "hg24"
        or a.pb != "fixed"
        or not a.task.endswith("_equal")
        or a.method not in ("convex_doob", "flexible_doob")
        or a.lr != 0.001
    ):
        p.error(
            "Coverage and dictionary studies use hg24 development maps with fixed PB, Doob and LR=.001"
        )
    if (a.ablation or a.dictionary) and (
        a.method != "convex_doob" or (a.dictionary and (a.ablation or a.bound))
    ):
        p.error("Use one Convex intervention at a time")
    validate_pb(a.method, a.pb, control=a.pb_control)
    if a.checkpoint and a.resume_from:
        p.error("Choose weight evaluation or exact resume, not both")
    if not 1 <= a.steps <= 15000 or not 1 <= a.threads <= 24:
        p.error("steps: 1..15000; threads: 1..24")
    if a.output.exists():
        p.error("Output must be a new directory")
    receipt = allocation(a.device, a.threads)
    spec, mod = load_backend(a.experiment)
    if a.bound:
        spec["B"] = a.bound
    import numpy as np
    import torch

    mod["runtime"].configure_torch(a.threads)
    method = METHODS[a.method]
    family = "tfbind8" if a.task == "tfbind8" else a.task.split("_")[0]
    if a.task not in spec["data"]:
        p.error("Map does not belong to this experiment")
    recipe = a.recipe or spec["recipes"][family][method]
    if recipe != spec["recipes"][family][method]:
        p.error("Temperature recipe does not match this family and method")
    identity = dict(
        experiment=a.experiment,
        task=a.task,
        method=method,
        pb=a.pb,
        seed=a.seed,
        lr=a.lr,
        recipe=recipe,
        train_upper_bound=spec["B"],
        data_sha256=spec["data"][a.task]["sha256"],
    )
    identity.update(
        bound=a.bound,
        ablation=a.ablation,
        dictionary=a.dictionary,
        topology_sha256=spec["topology"]["sha256"],
    )
    checkpoint_check = None
    if a.checkpoint or a.resume_from:
        checkpoint_path = a.checkpoint or a.resume_from
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        checkpoint_check = validate_checkpoint(saved, identity, spec=spec)
    g = load_graph(mod, spec, a.task, a.device)
    model = build_model(mod, g, method, a.seed, a.pb, control=a.pb_control)
    if a.ablation:
        model.policy.ablation = a.ablation
    if a.dictionary:
        from doob_gfn.finite.dictionary import build

        model = build(g, a.dictionary, a.seed)
    optimizer = mod["training"].make_optimizer(model, a.lr)
    streams = make_streams(mod, g, spec, a.seed, recipe)
    start_step = 0
    if a.checkpoint:
        model.load_state_dict(saved["model"])
        start_step = checkpoint_check["step"]
    if a.resume_from:
        old = mod["runtime"].checkpoint_load(a.resume_from, model, optimizer, streams)
        start_step = int(old["step"])
        if start_step >= a.steps:
            p.error("Requested final step must exceed checkpoint step")
        if streams.next_index != start_step:
            raise ValueError("Checkpoint stream cursor does not match its step")
    a.output.mkdir(parents=True)
    sources = {
        str(f.relative_to(ROOT)): sha(f) for f in sorted((ROOT / "experiments").rglob("*.py"))
    }
    sources.update({str(f.relative_to(ROOT)): sha(f) for f in sorted((ROOT / "src").rglob("*.py"))})
    sources["scripts/train.py"] = sha(__file__)
    config = dict(
        experiment=a.experiment,
        task=a.task,
        family=family,
        method=method,
        public_method=a.method,
        pb=a.pb,
        seed=a.seed,
        lr=a.lr,
        recipe=recipe,
        steps=a.steps,
        batch=128,
        beta_count=4,
        train_upper_bound=spec["B"],
        mode="evaluation" if a.checkpoint else "training",
        data_sha256=spec["data"][a.task]["sha256"],
        sources=sources,
        checkpoint_sha256=sha(a.checkpoint or a.resume_from)
        if a.checkpoint or a.resume_from
        else None,
    )
    config.update(identity)
    write = lambda name, value: (a.output / name).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )
    write("config.json", config)
    meta = dict(
        config=config,
        step=start_step,
        status="RUNNING",
        training_seconds=0.0,
        allocation=receipt,
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=a.device,
        checkpoint_identity_check=checkpoint_check,
    )
    if a.device == "cuda":
        meta["gpu"] = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
    save = lambda name: mod["runtime"].checkpoint_save(
        a.output / name, model, optimizer, streams, meta
    )
    try:
        if not a.checkpoint:
            sample = mod["training"].Sampler(model.policy)
            save("initial.pt")
            with (a.output / "train.jsonl").open("w") as log:
                for step in range(start_step + 1, a.steps + 1):
                    if a.device == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    b, u = streams.draw()
                    paths = sample(b, u)
                    info = mod["training"].update(
                        model, optimizer, paths, b, g.utility[paths.terminals]
                    )
                    if a.device == "cuda":
                        torch.cuda.synchronize()
                    meta.update(
                        step=step,
                        training_seconds=meta["training_seconds"] + time.perf_counter() - start,
                    )
                    if step % 100 == 0 or step == a.steps:
                        log.write(json.dumps(dict(step=step, **info), allow_nan=False) + "\n")
                        log.flush()
                        write("status.json", meta)
                    if step % 1000 == 0:
                        save("last.pt")
                    if step in [5000, 10000]:
                        save(f"step{step}.pt")
            save("final.pt")
        if a.betas == "id":
            betas = np.array(spec["id_betas"])
        elif a.betas == "full" and (a.bound or a.ablation):
            betas = np.arange(0, 96.01, 0.5)
        elif a.betas == "full" and a.dictionary:
            betas = np.arange(0, 96.01, 2)
        elif a.betas == "full":
            betas = np.array(spec["evaluation_betas"])
        else:
            betas = np.array([float(x) for x in a.betas.split(",")])
        if not np.isfinite(betas).all() or np.any(betas < 0) or len(np.unique(betas)) != len(betas):
            raise ValueError("Require finite, nonnegative, unique beta values")
        betas = np.sort(betas)
        laws, rows = mod["evaluation"].full_laws(model, betas)
        if a.experiment == "tfbind8":
            raw = np.load(ROOT / spec["raw_rewards"])
            for law, row, b in zip(laws, rows, betas):
                target = mod["evaluation"].target_law(g, b)
                row.update(
                    mean_raw_reward=float(law @ raw), target_mean_raw_reward=float(target @ raw)
                )
        mass = float(np.max(abs(laws.sum(1) - 1)))
        error = max(
            abs(
                float(0.5 * abs(law - mod["evaluation"].target_law(g, b)).sum())
                - r["full_terminal_tv"]
            )
            for law, r, b in zip(laws, rows, betas)
        )
        assert mass < 1e-10 and error < 1e-12
        np.save(a.output / "laws.npy", laws)
        write("metrics.json", rows)
        with (a.output / "metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        meta.update(
            status="COMPLETE",
            pb_check=pb_check(model, a.pb),
            mass_error=mass,
            tv_recompute_error=error,
            metrics_sha256=sha(a.output / "metrics.json"),
        )
        if not a.checkpoint:
            meta["checkpoint_sha256"] = sha(a.output / "final.pt")
        if a.device == "cuda":
            meta["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        write("status.json", meta)
        print(json.dumps(dict(status="COMPLETE", output=str(a.output), step=meta["step"])))
    except BaseException as exc:
        meta.update(status="FAILED", error=repr(exc))
        write("status.json", meta)
        raise


if __name__ == "__main__":
    main()
