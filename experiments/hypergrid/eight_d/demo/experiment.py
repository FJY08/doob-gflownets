"""Bounded experiment entry points; reference never enters the learner."""

import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from .grid import Grid, RewardAPI, make_landscape, score_numpy, score_torch
from .models import Model
from .training import DeviceSampler
from .workflow import run_dir
from .runtime import atomic_json, sha, source_hash, run_lock

ROOT = Path(".")
DEVICE = "cuda"
CONFIG = Path(__file__).resolve().parents[4] / "configs/hypergrid/eight_d/experiment.json"


def reference(config):
    path = ROOT / "data/grid8d_utility.npz"
    landscape = make_landscape(**config["environments"]["grid8d"], seed=config["landscape_seed"])
    if path.exists():
        old = dict(np.load(path))
        assert set(old) == set(landscape)
        for k in old:
            np.testing.assert_array_equal(old[k], landscape[k])
    else:
        np.savez(path, **landscape)
    output = ROOT / "data/reference.npz"
    if output.exists():
        info = json.loads((ROOT / "data/reference.json").read_text())
        assert info["map_hash"] == sha(path) and info["config_hash"] == sha(CONFIG)
        return
    g = Grid(**config["environments"]["grid8d"], device=DEVICE)
    betas = np.array(config["evaluation_betas"], dtype=np.float64)
    bins = config["histogram_bins"]
    edges = np.linspace(0, 1, bins + 1)
    hists = np.zeros((4, bins))
    moments = np.zeros((4, 3))
    seen = 0
    lo, hi = 1.0, 0.0
    partial = ROOT / "data/reference_partial.npz"
    if partial.exists():
        saved = np.load(partial)
        assert str(saved["map_hash"]) == sha(path) and str(saved["config_hash"]) == sha(CONFIG)
        hists, moments, seen = saved["hists"], saved["moments"], int(saved["seen"])
        lo, hi = float(saved["lo"]), float(saved["hi"])
    started = time.monotonic()
    last = started
    for begin in range(seen, g.n, config["reference_chunk"]):
        stop = min(begin + config["reference_chunk"], g.n)
        coords = g.coordinates(torch.arange(begin, stop, device=DEVICE))
        u = score_torch(coords, landscape).cpu().numpy()
        assert np.isfinite(u).all() and u.min() >= 0 and u.max() <= 1
        lo, hi = min(lo, float(u.min())), max(hi, float(u.max()))
        indices = np.minimum((u * bins).astype(int), bins - 1)
        for i, beta in enumerate(betas):
            weights = np.exp(beta * (u - 1))
            hists[i] += np.bincount(indices, weights=weights, minlength=bins)
            moments[i] += [weights.sum(), weights @ u, weights @ (u * u)]
        seen = stop
        if time.monotonic() - last >= 45 or stop == g.n:
            with (ROOT / "data/reference_partial.tmp").open("wb") as stream:
                np.savez(
                    stream,
                    hists=hists,
                    moments=moments,
                    seen=seen,
                    lo=lo,
                    hi=hi,
                    map_hash=sha(path),
                    config_hash=sha(CONFIG),
                )
            os.replace(ROOT / "data/reference_partial.tmp", partial)
            print(f"REFERENCE {seen}/{g.n} elapsed={time.monotonic() - started:.1f}", flush=True)
            last = time.monotonic()
    np.testing.assert_allclose(hists.sum(1), moments[:, 0], rtol=2e-13)
    means = moments[:, 1] / moments[:, 0]
    assert moments[0, 0] == g.n and np.all(np.diff(means) >= 0) and means[-1] - means[0] >= 0.1
    hist = hists / moments[:, :1]
    np.savez(
        output,
        betas=betas,
        edges=edges,
        probabilities=hist,
        moments=moments,
        means=means,
        logZ=np.log(moments[:, 0]) + betas,
        min_u=lo,
        max_u=hi,
        n=g.n,
    )
    # Visible permutation counterexamples; not a proof against every possible encoding.
    examples = []
    for j in range(1, g.D):
        x = np.arange(g.D) % g.H
        y = x.copy()
        y[[0, j]] = y[[j, 0]]
        values = score_numpy(np.stack([x, y]), landscape)
        assert abs(values[0] - values[1]) > 1e-9
        examples.append(
            dict(
                x=x.tolist(),
                permuted=y.tolist(),
                U=values.tolist(),
                same_coordinate_sum=True,
                same_coordinate_histogram=True,
            )
        )
    info = dict(
        status="PASS",
        n_terminals=g.n,
        map_hash=sha(path),
        config_hash=sha(CONFIG),
        reference_hash=sha(output),
        source_hash=source_hash(),
        means=means.tolist(),
        min_U=lo,
        max_U=hi,
        current_segment_seconds=time.monotonic() - started,
        reference="Full terminal weighted enumeration; no network or quotient propagation.",
        nonquotient_scope="Full coordinates; counterexamples rule out the tested permutation/sum/histogram shortcuts only.",
        examples=examples,
    )
    atomic_json(ROOT / "data/reference.json", info)
    print("REFERENCE_COMPLETE " + json.dumps(info), flush=True)


def evaluation(config, key):
    directory = run_dir(ROOT, key)
    output = directory / "samples.npz"
    if not (directory / "final.pt").exists():
        return
    with run_lock(directory):
        checkpoint_hash = sha(directory / "final.pt")
        if output.exists() and (directory / "sample_summary.json").exists():
            old = json.loads((directory / "sample_summary.json").read_text())
            assert old["checkpoint_hash"] == checkpoint_hash and old["source_hash"] == source_hash()
            return
        g = Grid(**config["environments"]["grid8d"], device=DEVICE)
        env, r, method, seed = key
        model = Model(g, method, seed)
        checkpoint = torch.load(directory / "final.pt", map_location=DEVICE, weights_only=False)
        assert checkpoint["metadata"]["step"] == 15000 and not checkpoint["metadata"]["smoke"]
        model.load_state_dict(checkpoint["model"])
        model.eval()
        sampler = DeviceSampler(model.policy, exploration=0.0)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 8, 914099]))
        initial_rng = rng.bit_generator.state
        ids = []
        betas = np.asarray(config["evaluation_betas"], dtype=np.float32)
        started = time.monotonic()
        for i in range(config["samples_per_beta"] // 32):
            sampled = sampler(betas, rng.random((128, g.max_length)))
            ids.append(sampled.terminals.reshape(4, 32))
        ids = np.concatenate(ids, axis=1)
        coords = ((ids[..., None] // (g.H ** np.arange(g.D - 1, -1, -1))) % g.H).astype(np.uint8)
        api = RewardAPI(ROOT / "data/grid8d_utility.npz")
        u = api.query(ids.reshape(-1)).reshape(ids.shape)
        assert ids.shape == (4, config["samples_per_beta"]) and np.isfinite(u).all()
        temp = directory / "samples.tmp"
        with temp.open("wb") as stream:
            np.savez_compressed(
                stream, terminal_ids=ids, coordinates=coords, reward_score=u, betas=betas
            )
        os.replace(temp, output)
        ref = np.load(ROOT / "data/reference.npz")
        rows = []
        for i, beta in enumerate(betas):
            probability = np.histogram(u[i], bins=ref["edges"])[0] / u.shape[1]
            assert abs(probability.sum() - 1) < 1e-14
            rows.append(
                dict(
                    beta=float(beta),
                    mean_reward=float(u[i].mean()),
                    reward_SD=float(u[i].std(ddof=1)),
                    binned_reward_TV=float(
                        0.5 * np.abs(probability - ref["probabilities"][i]).sum()
                    ),
                    target_mean=float(ref["means"][i]),
                    histogram=probability.tolist(),
                    n_samples=u.shape[1],
                )
            )
        atomic_json(
            directory / "sample_summary.json",
            dict(
                status="COMPLETE",
                method=method,
                seed=seed,
                checkpoint_hash=checkpoint_hash,
                source_hash=source_hash(),
                samples_hash=sha(output),
                map_hash=sha(ROOT / "data/grid8d_utility.npz"),
                reference_hash=sha(ROOT / "data/reference.npz"),
                exploration=0.0,
                rng_initial=initial_rng,
                rng_final=rng.bit_generator.state,
                evaluation_reward_requests=api.requests,
                evaluation_seconds=time.monotonic() - started,
                rows=rows,
            ),
        )
        print(f"EVALUATED {method}/{seed}: " + json.dumps(rows), flush=True)
        del sampler, model, checkpoint, g
        torch.cuda.empty_cache()
