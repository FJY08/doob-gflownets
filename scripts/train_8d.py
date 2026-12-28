"""Train an 8D HyperGrid model from scratch and evaluate its reward marginal."""

import argparse, json, os, shutil, sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
R = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    "--method",
    choices=("logit", "convex_doob", "flexible_doob", "layer", "hybrid"),
    default="logit",
)
p.add_argument("--pb", choices=("fixed", "state_only", "conditional"), default="fixed")
p.add_argument("--resume-from", type=Path)
p.add_argument("--seed", type=int, default=71)
p.add_argument("--steps", type=int, default=15000)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--reference", choices=("bundled", "enumerate"), default="bundled")
p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
a = p.parse_args()
if a.method != "logit" and a.pb != "fixed":
    p.error("The learned PB comparison is specific to Logit")
if not 1 <= a.steps <= 15000:
    p.error("steps must be 1..15000")
if a.output.exists():
    p.error("Output directory must be new")
EXP = R / "experiments/hypergrid/eight_d"
sys.path.insert(0, str(EXP))
from demo.runtime import configure

os.environ.setdefault("SLURM_CPUS_PER_TASK", "4")
configure()
import torch
from demo.grid import Grid, RewardAPI
from demo.models import Model
from demo.training import Streams, DeviceSampler, update
from demo.workflow import load_config, save_checkpoint, run_dir
import demo.experiment as demo
from demo.runtime import source_hash, sha

if a.device == "cuda" and not torch.cuda.is_available():
    p.error("No GPU detected. Use --device cpu for a short run.")
# Exact frozen adapters; the temperature feature is zero in the state-only arm.
if a.pb == "state_only":
    from state_only_pb import Model, update
elif a.pb == "conditional":
    from conditional_pb import Model, update
demo.Model = Model
demo.DEVICE = a.device
config = load_config(demo.CONFIG)
a.output = a.output.resolve()
demo.ROOT = a.output
for folder in ("data", "audits", "results", "runs"):
    (a.output / folder).mkdir(parents=True, exist_ok=True)


if a.reference == "enumerate":
    demo.reference(config)
else:
    for name in ("grid8d_utility.npz", "reference.npz"):
        shutil.copyfile(demo.CONFIG.parent / name, a.output / "data" / name)
method = {"convex_doob": "c0", "flexible_doob": "p0"}.get(a.method, a.method)
key = ("grid8d", "main", method, a.seed)
out = run_dir(a.output, key)
out.mkdir(parents=True)
g = Grid(D=8, H=10, device=a.device)
m = Model(g, method, a.seed)
opt = torch.optim.Adam(m.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
streams = Streams(a.seed, 8)
sampler = DeviceSampler(m.policy)
api = RewardAPI(a.output / "data/grid8d_utility.npz")
meta = dict(
    step=0,
    method=method,
    public_method=a.method,
    seed=a.seed,
    smoke=a.steps != 15000,
    pb=a.pb,
    adapter_hash=sha(EXP / (a.pb + "_pb.py")) if a.pb != "fixed" else None,
    source_hash=source_hash(),
    map_hash=sha(a.output / "data/grid8d_utility.npz"),
)
(out / "config.json").write_text(
    json.dumps(
        dict(
            method=a.method,
            seed=a.seed,
            steps=a.steps,
            train_beta=[0, 24],
            recipe="0.1 delta(0) + 0.9 uniform",
            batch=128,
            beta_count=4,
            pb=a.pb,
            lr=0.001,
        ),
        indent=2,
    )
)
save_checkpoint(out / "step_00000.pt", m, opt, streams, meta)
if a.resume_from:
    from demo.workflow import restore_checkpoint

    loaded = restore_checkpoint(a.resume_from, m, opt, streams)
    for field in ("method", "seed", "pb", "adapter_hash", "source_hash", "map_hash", "smoke"):
        if loaded.get(field) != meta[field]:
            raise RuntimeError("Resume metadata mismatch: " + field)
    if not 0 <= loaded["step"] < a.steps:
        raise RuntimeError("Resume step must precede requested endpoint")
    meta = loaded

with (out / "train.jsonl").open("x") as f:
    for step in range(meta["step"] + 1, a.steps + 1):
        beta, u = streams.draw(24, g.max_length)
        paths = sampler(beta, u)
        loss = update(m, opt, paths, beta, api.query(paths.terminals))
        meta["step"] = step
        if step % 100 == 0 or step == a.steps:
            f.write(json.dumps(dict(step=step, loss=loss)) + "\n")
            f.flush()
        if step in (5000, 10000, 15000):
            save_checkpoint(out / f"step_{step:05d}.pt", m, opt, streams, meta)
        if step % 1000 == 0:
            save_checkpoint(out / "last.pt", m, opt, streams, meta)
save_checkpoint(out / "final.pt", m, opt, streams, meta)
save_checkpoint(out / "last.pt", m, opt, streams, meta)
if a.steps == 15000:
    demo.evaluation(config, key)
print("PASS", out, flush=True)
