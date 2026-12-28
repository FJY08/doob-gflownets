"""Training adapter for the full-rank PPO and evolution implementations."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
CORE = HERE / "core"
sys.path[:0] = [str(CORE), str(CORE / "examples/rayleigh_protograph_upper")]
sys.path.insert(0, str(CORE / "experiments/ecc_temperature_dynamic"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import run_policy_search_baseline as engine
from environment import Oracle
from train import atomic_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["ppo", "evolution"], required=True)
    p.add_argument("--channel", choices=["awgn", "rayleigh"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=97271)
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--cpu-smoke", action="store_true", help="Two short updates with 64 frames on CPU"
    )
    a = p.parse_args()
    if a.cpu_smoke and a.pilot:
        p.error("Choose only one reduced run")
    device = "cpu" if a.cpu_smoke else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        p.error("Use --cpu-smoke or a CUDA machine")
    trials = 64 if a.cpu_smoke else 16384

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    torch.use_deterministic_algorithms(True)
    if a.out.exists():
        raise FileExistsError(a.out)
    values = json.loads(
        (HERE.parents[1] / "configs/qc_ldpc" / f"{a.method}_{a.channel}.json").read_text()
    )
    values = {k: v for k, v in values.items() if not k.startswith("_")}
    values.update(
        out_dir=a.out,
        seed=a.seed,
        lift_workers=2,
        steps=8 if a.pilot else 5000,
        eval_every=100,
        cache_capacity=0,
        baseline_k=4,
        save_eval_checkpoints=True,
    )
    if a.cpu_smoke:
        values.update(device=device, eval_trials=trials, lift_workers=0, steps=2)
    original_parse = argparse.ArgumentParser.parse_args

    def parse(parser, *unused, **kwargs):
        known = {act.dest for act in parser._actions}
        if set(values) - known:
            raise ValueError(set(values) - known)
        ns = argparse.Namespace()
        for act in parser._actions:
            v = values.get(act.dest, act.default)
            if v is argparse.SUPPRESS:
                continue
            if act.type is Path and v not in (None, ""):
                v = Path(v)
            setattr(ns, act.dest, v)
        return ns

    times = []
    oracles = {
        phase: Oracle(
            device=device,
            seed=a.seed + offset,
            channel=a.channel,
            snr=5.5 if a.channel == "rayleigh" else 4.0,
            trials=trials,
            workers=0,
        )
        for phase, offset in [("training", 101), ("monitor", 1000101)]
    }
    original_lift = engine.upper.lift_base_batch

    def timed(*args, **kwargs):
        sync()
        start = time.perf_counter()
        B = args[0]
        cfg = kwargs["args"]
        phase = kwargs.get("budget_phase", "training")
        H = original_lift(
            B,
            z=kwargs["z"],
            seed_base=kwargs["seed_base"],
            device=kwargs["device"],
            lift_mode=cfg.lift_mode,
            lift_executor=kwargs["executor"],
            lift_workers=cfg.lift_workers,
            lift_chunk_size=cfg.lift_chunk_size,
            lift_worker_batch_size=cfg.lift_worker_batch_size,
        )
        bler, valid, _ = oracles[phase].evaluate(H)
        result = (H, bler)
        sync()
        times.append(
            dict(
                seconds=time.perf_counter() - start,
                candidates=len(args[0]),
                valid=int(valid.sum()),
                phase=phase,
            )
        )
        for name, oracle in oracles.items():
            cap = values["steps"] * 32 if name == "training" else 22848
            if oracle.counts["requests"] > cap or oracle.counts["mc_frames"] > cap * trials:
                raise RuntimeError("Oracle budget exceeded: " + name)
        return result

    engine.lift_and_bler = timed
    # PEG is evaluated separately under the common frozen-library protocol.
    engine.write_baselines = lambda **kwargs: None
    torch.set_num_threads(2)
    argparse.ArgumentParser.parse_args = parse
    start = time.perf_counter()
    try:
        engine.main()
    finally:
        argparse.ArgumentParser.parse_args = original_parse
        for oracle in oracles.values():
            oracle.close()
    report = dict(
        cpu_smoke=a.cpu_smoke,
        pilot=a.pilot,
        method=a.method,
        channel=a.channel,
        steps=values["steps"],
        batch=32,
        trials=trials,
        wall_seconds=time.perf_counter() - start,
        lift_evaluation_calls=times,
        budgets={k: v.counts for k, v in oracles.items()},
        peak_allocated=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        torch=torch.__version__,
    )
    assert report["budgets"]["training"]["requests"] == values["steps"] * 32
    atomic_json(
        a.out / ("SMOKE.json" if a.cpu_smoke else "PILOT.json" if a.pilot else "BUDGET.json"),
        report,
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
