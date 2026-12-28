"""Independent ECC paper runner. Preflight uses full training MC budgets."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
CORE = HERE / "core"
sys.path.insert(0, str(CORE / "experiments/ecc_temperature_dynamic"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import train
from c0_bases import basis_spec
from policy import LOG_SCALE

BMAX = LOG_SCALE / 0.01
PROFILE = "ecc_wide48_v1"


def configuration(smoke=False):
    bank = sorted(set([BMAX * i / 32 for i in range(33)] + [BMAX / 128, BMAX / 64, 2 * BMAX / 3]))
    return train.Config(
        c0_basis=basis_spec(PROFILE),
        betas=tuple(bank),
        monitor_betas=tuple(BMAX * x for x in (0, 1 / 16, 1 / 4, 1 / 2, 2 / 3, 7 / 8, 1)),
        beta_schedule="wide_quartiles_v1",
        steps=3 if smoke else 5000,
        batch=4 if smoke else 32,
        train_trials=64 if smoke else 16384,
        monitor_trials=64 if smoke else 16384,
        eval_k=4 if smoke else 64,
        workers=2 if smoke else 8,
        eval_every=3 if smoke else 100,
        save_every=1 if smoke else 25,
        init_z_steps=2 if smoke else 200,
    )


from environment import Oracle
from mismatch import interference

METHODS = ("c0", "p0", "layer", "logit", "hybrid")
CHANNELS = {"rayleigh": 5.5, "awgn": 4.0}


def hashes():
    return {
        p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(HERE.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def config(method, channel, seed, smoke=False):
    cfg = configuration(smoke)
    cfg.method, cfg.channel, cfg.snr, cfg.seed = method, channel, CHANNELS[channel], seed
    cfg.workers = 0 if smoke else 2
    if smoke:
        cfg.device = "cpu"
    if method != "c0":
        cfg.c0_basis = None
    return cfg


def run_gfn(args):
    out = args.out
    if out.exists() and not args.resume:
        raise FileExistsError(out)
    cfg = config(args.method, args.channel, args.seed, args.cpu_smoke)
    if args.resume:
        saved = json.loads((out / "config.json").read_text())
        if saved != json.loads(json.dumps(asdict(cfg))):
            raise ValueError("Resume configuration changed")
    started = time.perf_counter()
    trainer = train.Trainer(cfg, out, resume=args.resume)
    torch.set_num_threads(2)
    try:
        if not args.resume:
            train.atomic_json(out / "paper_sources.json", hashes())
            trainer.initialize()
            trainer.evaluate()
            trainer.save()
        elif json.loads((out / "paper_sources.json").read_text()) != hashes():
            raise ValueError("Resume source identity changed")
        stop = min(cfg.steps, args.stop_after or cfg.steps)
        while trainer.step < stop:
            row = trainer.update()
            if not math.isfinite(row["loss"]):
                raise FloatingPointError(row)
            if trainer.step % 10 == 0 or trainer.step == 1:
                print(
                    args.method,
                    args.channel,
                    trainer.step,
                    row["seconds"],
                    row["mean_bler"],
                    flush=True,
                )
            if trainer.step % cfg.eval_every == 0 or trainer.step == cfg.steps:
                trainer.evaluate()
            if trainer.step % cfg.save_every == 0 or trainer.step == stop:
                trainer.save()
        if trainer.step == cfg.steps:
            assert trainer.oracle.counts["requests"] == (cfg.steps + 1) * cfg.batch
            assert (
                trainer.oracle.counts["mc_frames"] <= (cfg.steps + 1) * cfg.batch * cfg.train_trials
            )
            assert trainer.monitor.counts["requests"] <= 22848
            train.atomic_save(
                out / "final.pt",
                dict(
                    config=asdict(cfg),
                    step=trainer.step,
                    policy=trainer.policy.state_dict(),
                    source_hashes=trainer.hashes,
                ),
            )
        train.atomic_json(
            out / "session.json",
            dict(
                wall_seconds=time.perf_counter() - started,
                step=trainer.step,
                gpu=torch.cuda.get_device_name() if not args.cpu_smoke else None,
                torch=torch.__version__,
                peak_allocated=torch.cuda.max_memory_allocated() if not args.cpu_smoke else 0,
                peak_reserved=torch.cuda.max_memory_reserved() if not args.cpu_smoke else 0,
            ),
        )
    finally:
        trainer.close()


def preflight(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    train.atomic_json(args.out / "source_manifest.json", hashes())
    rows = []
    for channel in CHANNELS:
        for method in METHODS:
            cfg = config(method, channel, args.seed)
            path = args.out / f"{channel}_{method}"
            t = train.Trainer(cfg, path)
            torch.set_num_threads(2)
            torch.cuda.reset_peak_memory_stats()
            try:
                start = time.perf_counter()
                t.initialize()
                initialization = time.perf_counter() - start
                timings = []
                for _ in range(8):
                    row = t.update()
                    assert math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"])
                    timings.append(row["seconds"])
                # Exact resume, including optimizer, sampler and oracle RNG.
                t.save()
                expected = t.update()
                state = {k: v.detach().clone() for k, v in t.policy.state_dict().items()}
                t.close()
                t = train.Trainer(cfg, path, resume=True)
                torch.set_num_threads(2)
                restored = t.update()
                train.atomic_json(
                    path / "resume_diagnostic.json",
                    dict(
                        expected=expected,
                        restored=restored,
                        parameter_max_delta=max(
                            float((state[k] - v).abs().max())
                            for k, v in t.policy.state_dict().items()
                        ),
                    ),
                )
                assert expected["loss"] == restored["loss"], "Resume loss differs"
                assert all(torch.equal(state[k], v) for k, v in t.policy.state_dict().items()), (
                    "Resume weights differ"
                )
                start = time.perf_counter()
                t.evaluate()
                monitoring = time.perf_counter() - start
                # Real generated/lifted candidates, not synthetic matrices.
                B, *_ = t.policy.sample_variable_degrees(
                    degree_choices=[2, 3, 4],
                    action_masks_by_degree=t.masks,
                    batch_size=4,
                    temperature=1.0,
                    generator=t.sampler,
                    stability_eta=0.7,
                    stability_bhat=0.3,
                    reward_tau=0.01,
                )
                H = t.oracle.stable_lift(B)
                results = []
                for rho in (None, 0.0, 0.5):
                    oracle = Oracle(
                        device="cuda",
                        seed=91817,
                        channel=channel,
                        snr=CHANNELS[channel],
                        trials=256,
                    )
                    try:
                        if rho is None:
                            result = oracle.evaluate(H)[0]
                        else:
                            with interference(rho, 71237) as calls:
                                result = oracle.evaluate(H)[0]
                            if rho:
                                assert calls["calls"] > 0, "Interference bypassed evaluator"
                        results.append(result)
                    finally:
                        oracle.close()
                assert torch.allclose(results[0], results[1], rtol=0, atol=0, equal_nan=True), (
                    "Zero mismatch changed BLER"
                )
                record = dict(
                    channel=channel,
                    method=method,
                    initialization_seconds=initialization,
                    update_seconds=timings,
                    steady_mean_seconds=sum(timings[2:]) / len(timings[2:]),
                    monitor_seconds=monitoring,
                    projected_training_seconds=5000 * sum(timings[2:]) / len(timings[2:]),
                    projected_monitors_seconds=51 * monitoring,
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved(),
                    resume_exact=True,
                    zero_mismatch_exact=True,
                    interference_active=True,
                    oracle_counts=t.oracle.counts,
                    initialization_counts=t.initial_counts,
                )
                rows.append(record)
                train.atomic_json(args.out / "timings.json", rows)
                print(json.dumps(record), flush=True)
            finally:
                t.close()
    # Independent processes isolate baseline imports and timing state.
    for channel in CHANNELS:
        for method in ("ppo", "evolution"):
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "baseline.py"),
                    "--channel",
                    channel,
                    "--method",
                    method,
                    "--out",
                    str(args.out / f"{channel}_{method}"),
                    "--pilot",
                ],
                check=True,
            )
    train.atomic_json(
        args.out / "PASS.json",
        dict(
            passed=True,
            gfn_conditions=10,
            baseline_conditions=4,
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),
            source_manifest=hashes(),
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["preflight", "train"], required=True)
    p.add_argument("--method", choices=METHODS, default="c0")
    p.add_argument("--channel", choices=CHANNELS, default="rayleigh")
    p.add_argument("--seed", type=int, default=97271)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="Three updates with four candidates and 64 frames on CPU",
    )
    a = p.parse_args()
    a.out = a.out.resolve()
    if a.cpu_smoke and a.mode != "train":
        p.error("--cpu-smoke requires --mode train")
    if not a.cpu_smoke and not torch.cuda.is_available():
        p.error("Use --cpu-smoke or a CUDA machine")
    torch.use_deterministic_algorithms(True)
    if a.mode == "preflight":
        preflight(a)
    else:
        run_gfn(a)


if __name__ == "__main__":
    main()
