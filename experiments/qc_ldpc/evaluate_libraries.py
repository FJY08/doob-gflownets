"""Generate frozen 64-code libraries and reselect using the high-MC protocol."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from contextlib import contextmanager
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch
from runner import CHANNELS, METHODS, hashes
from environment import Oracle
from evaluate import load_policy, first_unique_valid
from train import atomic_json
from run_autoregressive_upper import action_masks_for_degrees
from run_redline import batch_gf2_rank
from gfn_ecc_core.eval.peg import peg_construct_irregular

RATIOS = (0, 0.25, 0.5, 1, 2, 4, 8)
MISMATCH_RATIOS = (1, 8)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def state_digest(policy):
    h = hashlib.sha256()
    for key, value in sorted(policy.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def matched_peg(B, seed):
    matrices = []
    for b in B.cpu().long():
        degrees = [int(d) for d in b.sum(0) for _ in range(4)]
        key = int.from_bytes(hashlib.sha256(b.numpy().tobytes()).digest()[:4], "little")
        matrices.append(
            peg_construct_irregular(
                32,
                64,
                degrees,
                seed=(seed + key) % 2147483647,
                device=torch.device("cpu"),
                order_by_degree=True,
            )
        )
    return torch.stack(matrices).to(B.device)


import gfn_ecc_core.rayleigh_low_iter as ray

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.diversity import diversity


def profile(mode, device):
    lam = float(mode)
    p = torch.full((64,), 1 + lam / 3, device=device)
    p[:16] = 1 - lam
    assert abs(float(p.mean()) - 1) < 1e-6
    return p


@contextmanager
def mismatch_channel(mode):
    old = ray.rayleigh_awgn_bpsk
    common = ray._rayleigh_from_common_samples
    calls = [0]

    def apply(bits, sigma, **kw):
        out = old(bits, sigma, **kw)
        calls[0] += 1
        if float(mode) != 0:
            h = out.extra["h"]
            newh = h * profile(mode, bits.device).sqrt()
            y = out.extra["y"] + (newh - h) * (1 - 2 * bits.float())
            out.extra.update(h=newh, y=y)
            out.llr = 2 * newh * y / sigma**2
            out.hard = (y < 0).long()
        return out

    def forbidden(*a, **kw):
        raise RuntimeError("Unexpected common-random path")

    ray.rayleigh_awgn_bpsk = apply
    ray._rayleigh_from_common_samples = forbidden
    try:
        yield calls
    finally:
        ray.rayleigh_awgn_bpsk = old
        ray._rayleigh_from_common_samples = common


def simulate(h, kind, mode, frames, seed):
    oracle = Oracle(device=h.device, seed=seed, channel=kind, snr=CHANNELS[kind], trials=frames)
    try:
        if mode:
            if kind != "rayleigh":
                raise ValueError("The mismatch sweep uses Rayleigh")
            with mismatch_channel(mode) as calls:
                values, valid, _ = oracle.evaluate(h)
            if calls[0] == 0:
                raise RuntimeError("Mismatch was bypassed")
        else:
            values, valid, _ = oracle.evaluate(h)
        if not valid.all() or not torch.isfinite(values).all():
            raise ValueError("Invalid candidate reached simulation")
        return values.cpu().numpy()
    finally:
        oracle.close()


def select_libraries(h, kind, mode, base, *, k=64, smoke=False):
    # Cache calibration by lifted matrix over all libraries. Keep raw slots,
    # including repeats and failures, for independent within-library selection.
    valid = batch_gf2_rank(h) == 32
    keep = first_unique_valid(h, valid)
    calibration = np.full(len(h), np.nan)
    test_frames = 64 if smoke else (262144 if kind == "rayleigh" else 1048576)
    cal_frames = 64 if smoke else 65536
    if keep:
        values = simulate(h[keep], kind, mode, cal_frames, base)
        keys = [z.numpy().tobytes() for z in h.cpu().to(torch.uint8)]
        lookup = {keys[i]: v for i, v in zip(keep, values)}
        calibration = np.array([lookup.get(key, np.nan) for key in keys])
    results = []
    for j in range(0, len(h), k):
        subset = calibration[j : j + k]
        idx = int(np.nanargmin(subset)) if np.isfinite(subset).any() else None
        results.append(
            dict(
                repeat=j // k,
                valid=int(valid[j : j + k].sum()),
                winner=idx,
                calibration=float(subset[idx]) if idx is not None else None,
                test_bler=None,
                score=1.0,
            )
        )
    winners = [j * k + x["winner"] for j, x in enumerate(results) if x["winner"] is not None]
    if winners:
        vals = simulate(h[winners], kind, mode, test_frames, base + 500000)
        for i, v in zip(winners, vals):
            results[i // k].update(test_bler=float(v), score=float(v))
    return dict(
        rows=results,
        calibration_frames=cal_frames,
        test_frames=test_frames,
        unique_valid=len(keep),
        calibration_seed=base,
        test_seed=base + 500000,
        mean_score=float(np.mean([x["score"] for x in results])),
    )


def evaluation_seed(kind, method, ratio, seed, mode):
    cases = [(m, b) for m in METHODS for b in RATIOS]
    controls = [("c0", 1), ("c0", 8), ("ppo", None), ("evolution", None)]
    if kind == "awgn":
        start = 1400000000
        cases += controls[-2:]
    elif (method, ratio) in controls:
        start = 700000000 if mode else 180000000
        cases = controls
    else:
        start = 400000000
        cases = [c for c in cases if c not in controls] + [("peg", 1)]
    return start + (len(cases) * (seed - 97271) + cases.index((method, ratio))) * 1000000


@torch.no_grad()
def run(args):
    device = "cpu" if args.smoke else "cuda"
    if not args.smoke and not torch.cuda.is_available():
        raise RuntimeError("Use --smoke or a CUDA machine")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    name = args.method
    trainroot = args.run
    checkpoint = trainroot / (
        "final.pt"
        if name in METHODS
        else "final_policy.pt"
        if name == "ppo"
        else "final_population.pt"
    )
    checkpoint_hash = digest(checkpoint)
    if name in METHODS:
        policy, cfg, step = load_policy(checkpoint, torch.device(device))
        if not args.smoke and step != 5000:
            raise ValueError("Require a full training run")
        bank = None
    else:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = saved["config"]
        if not args.smoke and cfg["steps"] != 5000:
            raise ValueError("Require a full training run")
        if name == "ppo":
            import run_policy_search_baseline as engine

            policy = engine.make_policy(argparse.Namespace(**cfg), torch.device(device))
            policy.load_state_dict(saved["policy_state_dict"])
            bank = None
        else:
            policy = None
            bank = saved["archive_base_matrices"]
    if policy is not None:
        policy.eval()
        policy.requires_grad_(False)
    before = state_digest(policy) if policy is not None else None
    channel = cfg["channel"]
    seed = int(cfg["seed"])

    if cfg.get("method" if name in METHODS else "algorithm") != name:
        raise ValueError("Checkpoint method mismatch")
    if seed not in (97271, 97272, 97273):
        raise ValueError("Use a registered training seed")
    ratios = ((1,) if args.smoke else RATIOS) if name in METHODS else (None,)
    atomic_json(
        out / "identity.json",
        dict(
            method=name,
            checkpoint_sha256=checkpoint_hash,
            channel=channel,
            seed=seed,
            ratios=ratios,
            smoke=args.smoke,
            sources=hashes(),
        ),
    )
    repeats = 1 if args.smoke else 4
    k = 4 if args.smoke else 64
    masks = action_masks_for_degrees(8, [2, 3, 4], torch.device(device))
    lift = Oracle(
        device=device,
        seed=seed,
        channel=channel,
        snr=CHANNELS[channel],
        trials=1,
        workers=0 if args.smoke else 2,
    )
    units = out / "units"
    units.mkdir()
    try:
        for ratio in ratios:
            include_peg = channel == "rayleigh" and name == "c0" and ratio == 1
            libraries = []
            for repeat in range(repeats):
                key = f"b{ratio}_r{repeat}"
                base = 19626173 + 100003 * repeat + 10000019 * (seed - 97271)
                archive = units / (key + ".pt")
                if archive.exists():
                    payload = torch.load(archive, map_location=device, weights_only=False)
                else:
                    gen = torch.Generator(device=device).manual_seed(base)
                    if name in METHODS:
                        B, logp, *_ = policy.sample_variable_degrees(
                            degree_choices=[2, 3, 4],
                            action_masks_by_degree=masks,
                            batch_size=k,
                            temperature=1.0,
                            generator=gen,
                            stability_eta=0.7,
                            stability_bhat=0.3,
                            reward_tau=0.01 / ratio if ratio else float("inf"),
                        )
                    elif name == "ppo":
                        B, logp, *_ = policy.sample_variable_degrees(
                            degree_choices=[2, 3, 4],
                            action_masks_by_degree=masks,
                            batch_size=k,
                            temperature=1.0,
                            generator=gen,
                            stability_eta=0.7,
                            stability_bhat=0.3,
                        )
                    else:
                        indices = torch.randint(
                            len(bank), (k,), generator=torch.Generator().manual_seed(base)
                        )
                        B = bank[indices].to(device)
                        logp = None
                    payload = dict(
                        B=B,
                        H=lift.stable_lift(B),
                        PEG=matched_peg(B, base) if include_peg else None,
                        logp=logp,
                    )
                    torch.save(
                        {key: v.cpu() if v is not None else None for key, v in payload.items()},
                        archive,
                    )

                libraries.append(payload)
            for method in [name, "peg"] if include_peg else [name]:
                h = torch.cat([lib["PEG" if method == "peg" else "H"] for lib in libraries])
                modes = [0.0]
                if (
                    args.mismatch
                    and channel == "rayleigh"
                    and (name == "c0" and ratio in MISMATCH_RATIOS or name not in METHODS)
                    and method != "peg"
                ):
                    modes += [0.15, 0.30, 0.45, 0.60, 0.75, 0.90]
                for mode in modes:
                    rng = evaluation_seed(channel, method, ratio, seed, mode)
                    record = select_libraries(h, channel, mode, rng, k=k, smoke=args.smoke)
                    if not mode and method != "peg":
                        for row, lib in zip(record["rows"], libraries):
                            row.update(diversity(lib["B"].cpu().numpy()))
                    record.update(method=method, ratio=ratio, seed=seed, mode=mode)
                    atomic_json(out / f"{method}_b{ratio}_m{mode}.json", record)
                    print(method, ratio, mode, record["mean_score"], flush=True)
        if policy is not None and before != state_digest(policy):
            raise RuntimeError("Policy changed")
    finally:
        lift.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--method", choices=(*METHODS, "ppo", "evolution"), required=True)
    p.add_argument("--mismatch", action="store_true")
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
