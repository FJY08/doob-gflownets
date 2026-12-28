"""Resumable full-space ECC temperature training with online channel rewards."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from policy import DynamicPolicy, LOG_SCALE, METHODS, CORE
from environment import Oracle, reward_components, summarize
from run_autoregressive_upper import action_masks_for_degrees
from c0_bases import PROFILES, basis_spec, validate_spec


@dataclass
class Config:
    method: str = "c0"
    c0_basis: dict | None = None
    width: int = 128
    seed: int = 71
    device: str = "cuda"
    steps: int = 5000
    batch: int = 32
    tau: float = 0.02
    taus: tuple = (0.02, 0.015, 0.01)
    betas: tuple | None = None
    monitor_betas: tuple | None = None
    beta_schedule: str = "iid"
    scoring_draws: int = 4
    lr: float = 0.0003
    z_lr_scale: float = 5.0
    ema: float = 0.02
    ema_start: int = 20
    z_fit_steps: int = 4
    init_z_steps: int = 200
    grad_clip: float = 10.0
    train_trials: int = 16384
    monitor_trials: int = 16384
    eval_k: int = 64
    eval_every: int = 100
    save_every: int = 25
    channel: str = "rayleigh"
    snr: float = 5.5
    workers: int = 8
    tf32: bool = True


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_save(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def source_hashes(snapshot=None):
    files = list(Path(__file__).parent.glob("*.py"))
    files += [
        CORE / "examples/rayleigh_protograph_upper" / name
        for name in ("run_autoregressive_upper.py", "run_redline.py")
    ]
    files += list((CORE / "gfn_ecc_core").rglob("*.py"))
    hashes = {}
    for path in files:
        key = path.relative_to(CORE).as_posix()
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        if snapshot:
            target = Path(snapshot) / key
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    return hashes


def tb_loss(logp, logz, log_r, conditional):
    """Center each scoring-temperature row, never a mixed-temperature batch."""
    residual = logz[:, None] + logp - log_r
    centered = residual - residual.detach().mean(1, keepdim=True)
    policy_loss = centered.square().mean()
    z_residual = logz[:, None] + logp.detach() - log_r
    z_loss = z_residual.square().mean() if conditional else z_residual.mean().square()
    return policy_loss + z_loss, policy_loss, z_loss


class Trainer:
    def __init__(self, config, out, resume=False):
        self.c, self.out = config, Path(out)
        c = self.c
        if c.batch % c.scoring_draws or c.batch <= 0:
            raise ValueError("Batch size must be positive and divisible by scoring_draws")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = c.tf32
        torch.backends.cudnn.allow_tf32 = c.tf32
        random.seed(c.seed)
        np.random.seed(c.seed)
        torch.manual_seed(c.seed)
        self.device = torch.device(c.device)
        if c.c0_basis is not None:
            if c.method != "c0":
                raise ValueError("A C0 dictionary can only be used by method c0")
            c.c0_basis = validate_spec(c.c0_basis)
        self.policy = DynamicPolicy(c.method, c.width, c.seed, c0_basis=c.c0_basis).to(self.device)
        self.actor_params = list(self.policy.actor_parameters())
        self.z_params = self.policy.z_parameters()
        self.actor_opt = torch.optim.Adam(self.actor_params, lr=c.lr)
        self.z_opt = torch.optim.Adam(self.z_params, lr=c.lr * c.z_lr_scale)
        self.masks = action_masks_for_degrees(8, [2, 3, 4], self.device)
        if c.betas is not None:
            if c.method == "gfn" or len(set(c.betas)) != len(c.betas) or not c.betas:
                raise ValueError(
                    "Explicit beta bank requires a conditional method and unique beta values"
                )
            if not all(math.isfinite(b) and b >= 0 for b in c.betas):
                raise ValueError("Physical beta must be finite and nonnegative")
            self.betas = torch.tensor(c.betas, device=self.device, dtype=torch.float32)
            self.taus = LOG_SCALE / self.betas
        else:
            self.taus = torch.tensor(c.taus if c.method != "gfn" else [c.tau], device=self.device)
            self.betas = LOG_SCALE / self.taus
        self.sampler = torch.Generator(device=self.device).manual_seed(c.seed + 303)
        self.oracle = Oracle(
            device=self.device,
            seed=c.seed + 101,
            channel=c.channel,
            snr=c.snr,
            trials=c.train_trials,
            workers=c.workers,
        )
        self.monitor = Oracle(
            device=self.device,
            seed=c.seed + 1000101,
            channel=c.channel,
            snr=c.snr,
            trials=c.monitor_trials,
            workers=0,
        )
        # Share only deterministic lifting workers, not channel generators.
        self.monitor.executor = self.oracle.executor
        gen = torch.Generator().manual_seed(c.seed + 909)
        self.schedule = torch.randint(len(self.taus), (c.steps, c.scoring_draws), generator=gen)
        self.ema_rates = torch.full_like(self.betas, c.ema)
        if c.beta_schedule == "wide_quartiles_v1":
            if c.betas is None or c.scoring_draws != 4 or min(c.betas) != 0:
                raise ValueError(
                    "Wide schedule requires four scoring rows and an explicit bank starting at zero"
                )
            maximum = max(c.betas)
            for band in range(4):
                members = [
                    i
                    for i, b in enumerate(c.betas)
                    if band / 4 <= b / maximum and (b / maximum < (band + 1) / 4 or band == 3)
                ]
                if not members:
                    raise ValueError("Empty beta stratum")
                endpoint = (
                    c.betas.index(0) if band == 0 else c.betas.index(maximum) if band == 3 else None
                )
                interior = [i for i in members if i != endpoint]
                if not interior:
                    raise ValueError("Beta stratum needs interior anchors")
                sampled = torch.tensor(interior)[
                    torch.randint(len(interior), (c.steps,), generator=gen)
                ]
                if endpoint is not None:
                    sampled[::4] = endpoint
                self.schedule[:, band] = sampled
            # Preserve the old EMA decay per optimizer update when each anchor
            # is visited less frequently than one of the old three anchors.
            visits = torch.stack(
                [(self.schedule == i).any(1).float().mean() for i in range(len(self.betas))]
            )
            old_visit_probability = 1 - (2 / 3) ** 4
            self.ema_rates = (
                1 - (1 - c.ema) ** (old_visit_probability / visits.clamp_min(1 / c.steps))
            ).to(self.device)
        elif c.beta_schedule != "iid":
            raise ValueError("Unknown beta schedule")
        self.ema_targets = torch.zeros_like(self.betas)
        self.step = 0
        self.history, self.evaluations = [], []
        self.elapsed = 0.0
        self.best_score = float("inf")
        self.initial_counts = {}
        self.initial_z_rmse = None
        self.out.mkdir(parents=True, exist_ok=True)
        self.hashes = source_hashes()
        if resume:
            self.load(self.out / "latest.pt")
        else:
            if (self.out / "config.json").exists():
                raise FileExistsError(f"Use --resume or a new output directory: {self.out}")
            self.hashes = source_hashes(self.out / "source_snapshot")
            atomic_json(self.out / "config.json", asdict(c))
            atomic_json(
                self.out / "manifest.json",
                dict(
                    source_hashes=self.hashes,
                    policy_parameters=sum(p.numel() for p in self.actor_params),
                    logz_parameters=sum(p.numel() for p in self.z_params),
                    torch=torch.__version__,
                    numpy=np.__version__,
                    sampling_temperature=1.0,
                    reward_floor=1 / 32768,
                    invalid_log_reward=-50,
                    initialization_requests=c.batch,
                    training_requests=c.steps * c.batch,
                    monitor_is_separate_rng=True,
                    monitor_lifting="stable B hash + 123",
                    z_calibration="empirical offsets, per-anchor EMA, four Adam fit steps; not exact logZ",
                    ema_rates=self.ema_rates.tolist(),
                    beta_schedule=c.beta_schedule,
                    support="all 16 columns; variable degree 2/3/4; no global catalogue",
                ),
            )

    @torch.no_grad()
    def sample(self, count, tau, generator, temperature=1.0):
        if isinstance(tau, torch.Tensor) and tau.ndim == 0:
            tau = float(tau)
        return self.policy.sample_variable_degrees(
            degree_choices=[2, 3, 4],
            action_masks_by_degree=self.masks,
            batch_size=count,
            temperature=temperature,
            generator=generator,
            stability_eta=0.7,
            stability_bhat=0.3,
            reward_tau=tau,
        )[0]

    def fit_z(self, optimizer, targets, steps):
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = (self.policy.logz_beta(self.betas) - targets).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.z_params, self.c.grad_clip, error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            return float((self.policy.logz_beta(self.betas) - targets).square().mean().sqrt())

    def initialize(self):
        c = self.c
        gen = torch.Generator(device=self.device).manual_seed(c.seed + 707)
        with torch.no_grad():
            B = self.sample(c.batch, c.tau, gen)
            H = self.oracle.lift(B, c.seed + 10707)
            bler, valid, _ = self.oracle.evaluate(H)
            utility, log_r0 = reward_components(bler, valid)
            logp = self.policy.score_temperatures(B, self.betas, self.masks)
            targets = (log_r0[None] + self.betas[:, None] * utility[None] - logp).mean(1)
            self.ema_targets.copy_(targets)
            self.policy.logz.copy_(targets[0])
        if c.method != "gfn":
            # Initialize the anchored readout and intercept jointly. Starting
            # z_ref at a positive-beta offset and only fitting the slope leaves
            # a large avoidable intercept error at the other temperatures.
            with torch.no_grad():
                x = self.betas[:, None] / 12
                hidden = self.policy.hZ[:-1](x) - self.policy.hZ[:-1](torch.zeros_like(x))
                design = torch.cat([torch.ones_like(x), hidden], 1).double().cpu()
                coeff = torch.linalg.lstsq(
                    design, targets.double().cpu(), rcond=1e-5, driver="gelsd"
                ).solution.to(self.device, dtype=torch.float32)
                self.policy.logz.copy_(coeff[0])
                self.policy.hZ[-1].weight.copy_(coeff[1:][None])
                self.policy.hZ[-1].bias.zero_()
                best_error = float(
                    (self.policy.logz_beta(self.betas) - targets).square().mean().sqrt()
                )
                best_values = [p.detach().clone() for p in self.z_params]
            if best_error > 0.01:
                warm_opt = torch.optim.Adam(self.z_params, lr=c.lr * c.z_lr_scale)
                for _ in range(c.init_z_steps):
                    error = self.fit_z(warm_opt, targets, 1)
                    if error < best_error:
                        best_error = error
                        best_values = [p.detach().clone() for p in self.z_params]
                with torch.no_grad():
                    for p, value in zip(self.z_params, best_values):
                        p.copy_(value)
            self.initial_z_rmse = best_error
        else:
            self.initial_z_rmse = 0.0
        self.initial_counts = dict(self.oracle.counts)
        self.save()

    def update(self):
        c = self.c
        started = time.perf_counter()
        indices = self.schedule[self.step].to(self.device)
        scoring_beta = self.betas[indices] if c.method != "gfn" else self.betas
        tau = self.taus[indices].repeat_interleave(c.batch // c.scoring_draws)
        self.policy.train()
        B = self.sample(c.batch, tau, self.sampler)
        H = self.oracle.lift(B, c.seed + 50000 + self.step * 1000)
        bler, valid, _ = self.oracle.evaluate(H)
        utility, log_r0 = reward_components(bler, valid)
        logp, entropy = self.policy.score_temperatures(
            B, scoring_beta, self.masks, return_entropy=True
        )
        log_r = log_r0[None] + scoring_beta[:, None] * utility[None]
        z = self.policy.logz_beta(scoring_beta)
        loss, policy_loss, z_loss = tb_loss(logp, z, log_r, c.method != "gfn")
        offset = (log_r - logp.detach()).mean(1).detach()
        self.actor_opt.zero_grad(set_to_none=True)
        self.z_opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.actor_params + self.z_params, c.grad_clip, error_if_nonfinite=True
        )
        self.actor_opt.step()
        self.z_opt.step()
        fit_rmse = None
        if self.step >= c.ema_start and c.ema > 0:
            if c.method == "gfn":
                with torch.no_grad():
                    self.policy.logz.lerp_(offset[0], c.ema)
                    self.ema_targets.copy_(self.policy.logz)
            else:
                with torch.no_grad():
                    for idx in indices.unique():
                        self.ema_targets[idx].lerp_(
                            offset[indices == idx].mean(), self.ema_rates[idx]
                        )
                fit_rmse = self.fit_z(self.z_opt, self.ema_targets, c.z_fit_steps)
        self.step += 1
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        row = dict(
            step=self.step,
            loss=float(loss.detach()),
            policy_loss=float(policy_loss.detach()),
            z_loss=float(z_loss.detach()),
            grad_norm=float(grad_norm),
            entropy=float(entropy.detach().mean()),
            seconds=time.perf_counter() - started,
            z_fit_rmse=fit_rmse,
            observed_logz_targets=offset.tolist(),
            scoring_tau=[LOG_SCALE / b if b else None for b in scoring_beta.tolist()],
            scoring_beta=scoring_beta.tolist(),
            logz=self.policy.logz_beta(self.betas).detach().tolist(),
            **summarize(B, H, bler, valid),
            budget=dict(self.oracle.counts),
        )
        if c.betas is not None:
            group = c.batch // c.scoring_draws
            row["sampling_groups"] = [
                dict(
                    beta=float(scoring_beta[i]),
                    **summarize(
                        B[i * group : (i + 1) * group],
                        H[i * group : (i + 1) * group],
                        bler[i * group : (i + 1) * group],
                        valid[i * group : (i + 1) * group],
                    ),
                )
                for i in range(c.scoring_draws)
            ]
        self.elapsed += row["seconds"]
        self.history.append(row)
        return row

    @torch.no_grad()
    def evaluate(self):
        self.policy.eval()
        rows = []
        raw = []
        monitor_taus = (
            self.taus
            if self.c.monitor_betas is None
            else LOG_SCALE
            / torch.tensor(self.c.monitor_betas, device=self.device, dtype=torch.float32)
        )
        for i, tau in enumerate(monitor_taus):
            gen = torch.Generator(device=self.device).manual_seed(
                self.c.seed + 2000001 + self.step * 1009 + i
            )
            B = self.sample(self.c.eval_k, tau, gen)
            H = self.monitor.stable_lift(B)
            bler, valid, rank = self.monitor.evaluate(H)
            tau_value = float(tau) if torch.isfinite(tau) else None
            rows.append(
                dict(
                    step=self.step,
                    tau=tau_value,
                    beta=float(LOG_SCALE / tau),
                    sampling_temperature=1.0,
                    **summarize(B, H, bler, valid),
                    budget=dict(self.monitor.counts),
                )
            )
            raw.append(
                dict(
                    tau=tau_value,
                    beta=float(LOG_SCALE / tau),
                    B=B.cpu(),
                    H=H.cpu(),
                    bler=bler.cpu(),
                    valid=valid.cpu(),
                    rank=rank.cpu(),
                )
            )
        self.evaluations.extend(rows)
        # Invalid draws receive worst BLER in development checkpoint selection.
        score = float(np.mean([float(torch.nan_to_num(r["bler"], nan=1.0).mean()) for r in raw]))
        ckpt = dict(
            config=asdict(self.c),
            step=self.step,
            policy=self.policy.state_dict(),
            source_hashes=self.hashes,
            development_score=score,
        )
        path = self.out / "checkpoints"
        path.mkdir(exist_ok=True)
        atomic_save(path / f"policy_{self.step:05d}.pt", ckpt)
        atomic_save(path / f"monitor_{self.step:05d}.pt", raw)
        if score < self.best_score:
            self.best_score = score
            atomic_save(self.out / "best_development.pt", ckpt)
        print(
            "monitor",
            self.step,
            [(round(r["beta"], 3), r["mean_bler"], r["valid_count"]) for r in rows],
            flush=True,
        )
        self.policy.train()
        return rows

    def save(self):
        state = dict(
            config=asdict(self.c),
            step=self.step,
            policy=self.policy.state_dict(),
            actor_opt=self.actor_opt.state_dict(),
            z_opt=self.z_opt.state_dict(),
            ema_targets=self.ema_targets,
            schedule=self.schedule,
            sampler=self.sampler.get_state(),
            oracle=self.oracle.state_dict(),
            monitor=self.monitor.state_dict(),
            random=random.getstate(),
            numpy=np.random.get_state(),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
            source_hashes=self.hashes,
            initial_counts=self.initial_counts,
            initial_z_rmse=self.initial_z_rmse,
            history=self.history,
            evaluations=self.evaluations,
            elapsed=self.elapsed,
            best_score=self.best_score,
        )
        atomic_save(self.out / "latest.pt", state)
        atomic_json(self.out / "history.json", self.history)
        atomic_json(self.out / "evaluation.json", self.evaluations)
        atomic_json(
            self.out / "status.json",
            dict(
                step=self.step,
                total_steps=self.c.steps,
                complete=self.step == self.c.steps,
                updated=time.time(),
                training_seconds=self.elapsed,
                training_budget=self.oracle.counts,
                initialization_budget=self.initial_counts,
                monitor_budget=self.monitor.counts,
                initial_z_rmse=self.initial_z_rmse,
            ),
        )

    def load(self, path):
        # Adam's non-capturable step counters live on CPU. Loading every tensor
        # straight onto CUDA changes that state even when model values agree.
        # Optimizer.load_state_dict moves moment tensors to their parameters.
        s = torch.load(path, map_location="cpu", weights_only=False)
        if json.dumps(s["config"], sort_keys=True) != json.dumps(asdict(self.c), sort_keys=True):
            raise ValueError(
                "Resume requires the saved configuration, including the original steps"
            )
        if s["source_hashes"] != self.hashes:
            raise ValueError(
                "Source hashes changed. Use the saved source snapshot to resume exactly."
            )
        self.policy.load_state_dict(s["policy"])
        self.actor_opt.load_state_dict(s["actor_opt"])
        self.z_opt.load_state_dict(s["z_opt"])
        self.ema_targets.copy_(s["ema_targets"])
        self.schedule = s["schedule"].cpu()
        self.sampler.set_state(s["sampler"].cpu())
        self.oracle.load_state_dict(s["oracle"])
        self.monitor.load_state_dict(s["monitor"])
        random.setstate(s["random"])
        np.random.set_state(s["numpy"])
        torch.set_rng_state(s["torch"].cpu())
        if s["cuda"] is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in s["cuda"]])
        for key in (
            "step",
            "initial_counts",
            "initial_z_rmse",
            "history",
            "evaluations",
            "elapsed",
            "best_score",
        ):
            setattr(self, key, s[key])

    def close(self):
        self.monitor.executor = None
        self.monitor.close()
        self.oracle.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int)
    p.add_argument("--method", choices=METHODS, default="c0")
    p.add_argument("--c0-basis", choices=PROFILES, default="original")
    for key, typ, default in [
        ("width", int, 128),
        ("seed", int, 71),
        ("steps", int, 5000),
        ("batch", int, 32),
        ("workers", int, 8),
        ("train-trials", int, 16384),
        ("monitor-trials", int, 16384),
        ("eval-k", int, 64),
        ("eval-every", int, 100),
        ("save-every", int, 25),
        ("tau", float, 0.02),
        ("snr", float, None),
    ]:
        p.add_argument("--" + key, type=typ, default=default)
    p.add_argument("--channel", choices=["rayleigh", "awgn"], default="rayleigh")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.resume:
        cfg = Config(**json.loads((args.out / "config.json").read_text(encoding="utf-8")))
    else:
        values = {k: v for k, v in vars(args).items() if k in Config.__dataclass_fields__}
        if args.method != "c0" and args.c0_basis != "original":
            p.error("--c0-basis is only applicable to C0")
        values["c0_basis"] = basis_spec(args.c0_basis) if args.method == "c0" else None
        values["snr"] = (
            args.snr if args.snr is not None else (5.5 if args.channel == "rayleigh" else 4.0)
        )
        cfg = Config(**values)
    t = Trainer(cfg, args.out, resume=args.resume)
    try:
        if not args.resume:
            t.initialize()
            t.evaluate()
            t.save()
        end = min(cfg.steps, args.stop_after) if args.stop_after is not None else cfg.steps
        while t.step < end:
            row = t.update()
            if t.step % 10 == 0 or t.step == 1:
                print(
                    f"step {t.step} loss={row['loss']:.4g} train_bler={row['mean_bler']} seconds={row['seconds']:.2f}",
                    flush=True,
                )
            if t.step % cfg.eval_every == 0 or t.step == cfg.steps:
                t.evaluate()
            if t.step % cfg.save_every == 0 or t.step == end:
                t.save()
        if t.step == cfg.steps:
            atomic_save(
                t.out / "final.pt",
                dict(
                    config=asdict(cfg),
                    step=t.step,
                    policy=t.policy.state_dict(),
                    source_hashes=t.hashes,
                ),
            )
    finally:
        t.close()


if __name__ == "__main__":
    main()
