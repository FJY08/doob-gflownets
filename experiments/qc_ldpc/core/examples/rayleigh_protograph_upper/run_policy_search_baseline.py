from __future__ import annotations

import argparse
import csv
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch import Tensor

import run_autoregressive_upper as upper
from run_redline import (
    build_irregular_peg_batch,
    compress_degree_spec_to_base,
    degree_spec_text,
    evaluate_terminal_bler,
    make_balanced_base,
    make_reward,
    parse_degree_spec,
    summarize_H,
    terminal_log_reward,
    write_csv,
    write_config,
)
from gfn_ecc_core.eval.batch import batch_gf2_rank
from gfn_ecc_core.eval.graph import count_4_cycles, count_6_cycles
from gfn_ecc_core.rayleigh_low_iter import RayleighLowIterConfig


def _device(name: str) -> torch.device:
    return torch.device("cuda" if name == "cuda" and torch.cuda.is_available() else "cpu")


def _quantile(x: Tensor, q: float) -> float:
    return float(torch.quantile(x.to(torch.float32), q).item())


@torch.no_grad()
def population_metrics(
    B: Tensor,
    H: Tensor,
    bler: Tensor,
    cfg: RayleighLowIterConfig,
    *,
    stability_bhat: float,
) -> dict[str, float]:
    B_cpu = B.detach().to("cpu", dtype=torch.int64)
    H_dev = H.detach()
    bler_dev = bler.detach().to(torch.float32)
    n4 = count_4_cycles(H_dev).to(torch.float32)
    n6 = count_6_cycles(H_dev).to(torch.float32)
    rank = batch_gf2_rank(H_dev)
    valid = torch.isfinite(bler_dev)
    valid_idx = valid.nonzero(as_tuple=False).flatten()
    valid_bler = bler_dev.index_select(0, valid_idx) if int(valid_idx.numel()) > 0 else bler_dev[:0]
    degrees = B_cpu.sum(dim=1)
    k2 = (degrees == 2).sum(dim=1).to(torch.float32)
    total_edges = degrees.sum(dim=1).to(torch.float32)
    stability = upper.stability_score_from_counts(
        k2=k2,
        total_edges=total_edges,
        mb=int(B_cpu.shape[1]),
        bhat=float(stability_bhat),
    )
    diversity = upper.summarize_base_diversity(B_cpu)
    order = torch.argsort(valid_bler)
    elite_k = (
        max(1, int(math.ceil(0.2 * int(valid_bler.numel())))) if int(valid_bler.numel()) > 0 else 0
    )
    elite_idx = valid_idx.index_select(0, order[:elite_k]) if elite_k > 0 else valid_idx
    elite_B = B_cpu.index_select(0, elite_idx.to("cpu"))
    elite_n4 = n4.index_select(0, elite_idx.to(n4.device))
    elite_diversity = (
        upper.summarize_base_diversity(elite_B)
        if elite_k > 0
        else {
            "base_unique_count": 0.0,
            "base_unique_frac": 0.0,
            "base_degree_sequence_count": 0.0,
            "base_degree_histogram_count": 0.0,
            "base_pairwise_hamming_mean": float("nan"),
            "base_pairwise_hamming_p10": float("nan"),
        }
    )
    sorted_bler = torch.sort(valid_bler).values
    tail_k = min(10, int(sorted_bler.numel()))
    nan = float("nan")
    return {
        "count": float(B_cpu.shape[0]),
        "valid_count": float(valid.sum().item()),
        "invalid_count": float((~valid).sum().item()),
        "valid_frac": float(valid.to(torch.float32).mean().item()),
        "mean_bler": float(valid_bler.mean().item()) if tail_k > 0 else nan,
        "best_bler": float(valid_bler.min().item()) if tail_k > 0 else nan,
        "worst_bler": float(valid_bler.max().item()) if tail_k > 0 else nan,
        "std_bler": float(valid_bler.std(unbiased=False).item()) if tail_k > 0 else nan,
        "p05_bler": _quantile(valid_bler, 0.05) if tail_k > 0 else nan,
        "p10_bler": _quantile(valid_bler, 0.10) if tail_k > 0 else nan,
        "p25_bler": _quantile(valid_bler, 0.25) if tail_k > 0 else nan,
        "p50_bler": _quantile(valid_bler, 0.50) if tail_k > 0 else nan,
        "median_bler": _quantile(valid_bler, 0.50) if tail_k > 0 else nan,
        "p75_bler": _quantile(valid_bler, 0.75) if tail_k > 0 else nan,
        "p90_bler": _quantile(valid_bler, 0.90) if tail_k > 0 else nan,
        "p95_bler": _quantile(valid_bler, 0.95) if tail_k > 0 else nan,
        "top10_mean_bler": float(sorted_bler[:tail_k].mean().item()) if tail_k > 0 else nan,
        "bottom10_mean_bler": float(sorted_bler[-tail_k:].mean().item()) if tail_k > 0 else nan,
        "mean_log_reward": float(
            (-torch.log(valid_bler.clamp_min(cfg.floor())) / cfg.reward_tau).mean().item()
        )
        if tail_k > 0
        else nan,
        "fr": float((rank == H_dev.shape[-2]).to(torch.float32).mean().item()),
        "rank_def": float((H_dev.shape[-2] - rank.to(torch.float32)).clamp_min(0).mean().item()),
        "mean_n4": float(n4.mean().item()),
        "std_n4": float(n4.std(unbiased=False).item()),
        "p10_n4": _quantile(n4, 0.10),
        "p50_n4": _quantile(n4, 0.50),
        "p90_n4": _quantile(n4, 0.90),
        "mean_n6": float(n6.mean().item()),
        "base_mean_degree": float(degrees.to(torch.float32).mean().item()),
        "base_mean_k2": float(k2.mean().item()),
        "base_mean_lambda2": float(((2.0 * k2) / total_edges.clamp_min(1.0)).mean().item()),
        "base_mean_stability": float(stability.mean().item()),
        "elite20_mean_bler": float(bler_dev.index_select(0, elite_idx).mean().item())
        if elite_k > 0
        else nan,
        "elite20_n4_mean": float(elite_n4.mean().item()) if elite_k > 0 else nan,
        "elite20_n4_std": float(elite_n4.std(unbiased=False).item()) if elite_k > 0 else nan,
        "elite20_n4_min": float(elite_n4.min().item()) if elite_k > 0 else nan,
        "elite20_n4_max": float(elite_n4.max().item()) if elite_k > 0 else nan,
        **diversity,
        **{f"elite20_{k}": v for k, v in elite_diversity.items()},
    }


def make_policy(
    args: argparse.Namespace, device: torch.device
) -> upper.AutoregressiveBaseColumnPolicy:
    return upper.AutoregressiveBaseColumnPolicy(
        mb=args.mb,
        nb=args.nb,
        hidden_dim=args.hidden_dim,
        state_mode=args.state_mode,
        graph_rounds=getattr(args, "graph_rounds", 2),
    ).to(device)


def sample_policy(
    policy: upper.AutoregressiveBaseColumnPolicy,
    *,
    args: argparse.Namespace,
    action_masks: dict[int, Tensor],
    generator: torch.Generator,
    batch_size: int,
) -> tuple[Tensor, Tensor, Tensor]:
    B, logp, entropy, _degrees, _stability = policy.sample_variable_degrees(
        degree_choices=args._degree_choices,
        action_masks_by_degree=action_masks,
        batch_size=batch_size,
        temperature=args.temperature,
        generator=generator,
        stability_eta=args.stability_eta,
        stability_bhat=args.stability_bhat,
    )
    return B, logp, entropy


def lift_and_bler(
    B: Tensor,
    *,
    args: argparse.Namespace,
    reward,
    device: torch.device,
    z: int,
    seed_base: int,
    executor: ProcessPoolExecutor | None,
    budget_phase: str = "training",
) -> tuple[Tensor, Tensor]:
    H = upper.lift_base_batch(
        B,
        z=z,
        seed_base=seed_base,
        device=device,
        lift_mode=args.lift_mode,
        lift_executor=executor,
        lift_workers=args.lift_workers,
        lift_chunk_size=args.lift_chunk_size,
        lift_worker_batch_size=args.lift_worker_batch_size,
    )
    bler, _valid, _rank = evaluate_terminal_bler(
        H,
        reward,
        require_full_rank=args.require_full_rank_reward,
    )
    return H, bler


def evaluate_policy(
    policy: upper.AutoregressiveBaseColumnPolicy,
    *,
    args: argparse.Namespace,
    action_masks: dict[int, Tensor],
    reward,
    cfg: RayleighLowIterConfig,
    device: torch.device,
    z: int,
    step: int,
    executor: ProcessPoolExecutor | None,
) -> tuple[dict[str, float], Tensor]:
    generator = torch.Generator(device=device).manual_seed(args.seed + 90_000 + step)
    with torch.no_grad():
        B, _logp, _entropy = sample_policy(
            policy,
            args=args,
            action_masks=action_masks,
            generator=generator,
            batch_size=args.eval_k,
        )
        H, bler = lift_and_bler(
            B,
            args=args,
            reward=reward,
            device=device,
            z=z,
            seed_base=args.seed + 100_000 + step * 1000,
            executor=executor,
            budget_phase="monitor",
        )
        return population_metrics(
            B, H, bler, cfg, stability_bhat=args.stability_bhat
        ), B.detach().to("cpu")


def random_population(
    *,
    args: argparse.Namespace,
    action_masks: dict[int, Tensor],
    device: torch.device,
    generator: torch.Generator,
    count: int,
) -> Tensor:
    policy = make_policy(args, device)
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter.zero_()
        B, _logp, _entropy = sample_policy(
            policy,
            args=args,
            action_masks=action_masks,
            generator=generator,
            batch_size=count,
        )
    return B.detach()


def _stability_score(B: Tensor, *, args: argparse.Namespace) -> float:
    degrees = B.sum(dim=0).to(torch.float32)
    k2 = (degrees == 2).to(torch.float32).sum().view(1)
    total = degrees.sum().view(1)
    return float(
        upper.stability_score_from_counts(
            k2=k2,
            total_edges=total,
            mb=args.mb,
            bhat=args.stability_bhat,
        ).item()
    )


def breed_population(
    population: Tensor,
    fitness: Tensor,
    *,
    args: argparse.Namespace,
    action_masks_cpu: dict[int, Tensor],
    generator: torch.Generator,
) -> Tensor:
    pop_cpu = population.detach().to("cpu", dtype=torch.int64)
    order = torch.argsort(fitness.detach().to("cpu"), descending=True)
    elite_count = min(max(2, args.evo_elites), int(pop_cpu.shape[0]))
    elites = pop_cpu.index_select(0, order[:elite_count])
    children: list[Tensor] = [x.clone() for x in elites]
    choices = list(args._degree_choices)
    max_degree = max(choices)
    while len(children) < args.population_size:
        p1 = elites[int(torch.randint(elite_count, (1,), generator=generator).item())]
        p2 = elites[int(torch.randint(elite_count, (1,), generator=generator).item())]
        choose_p2 = torch.rand((args.nb,), generator=generator) < args.evo_crossover_rate
        child = p1.clone()
        child[:, choose_p2] = p2[:, choose_p2]
        mutate = torch.rand((args.nb,), generator=generator) < args.evo_mutation_rate
        if not bool(mutate.any().item()):
            mutate[int(torch.randint(args.nb, (1,), generator=generator).item())] = True
        for j in mutate.nonzero(as_tuple=False).flatten().tolist():
            degree = choices[int(torch.randint(len(choices), (1,), generator=generator).item())]
            actions = action_masks_cpu[int(degree)]
            action_idx = int(torch.randint(int(actions.shape[0]), (1,), generator=generator).item())
            child[:, j] = actions[action_idx].to(torch.int64)
        while _stability_score(child, args=args) > args.stability_eta + 1e-9:
            degrees = child.sum(dim=0)
            low_cols = (degrees == 2).nonzero(as_tuple=False).flatten()
            if int(low_cols.numel()) == 0:
                break
            j = int(
                low_cols[
                    int(torch.randint(int(low_cols.numel()), (1,), generator=generator).item())
                ].item()
            )
            actions = action_masks_cpu[max_degree]
            action_idx = int(torch.randint(int(actions.shape[0]), (1,), generator=generator).item())
            child[:, j] = actions[action_idx].to(torch.int64)
        children.append(child)
    return torch.stack(children[: args.population_size], dim=0).to(population.device)


def write_checkpoint(
    path: Path,
    *,
    args: argparse.Namespace,
    step: int,
    metrics: dict[str, float],
    B: Tensor,
    policy: upper.AutoregressiveBaseColumnPolicy | None = None,
    resume_state: dict[str, object] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "algorithm": args.algorithm,
        "step": int(step),
        "metrics": metrics,
        "config": vars(args),
        "eval_base_matrices": B.detach().to("cpu"),
    }
    if policy is not None:
        payload["policy_state_dict"] = policy.state_dict()
    if resume_state is not None:
        payload["resume_state"] = resume_state
    torch.save(payload, path)


def read_existing_curve(path: Path, *, through_step: int) -> list[dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [row for row in rows if int(float(row["step"])) <= int(through_step)]


def write_baselines(
    *,
    args: argparse.Namespace,
    cfg: RayleighLowIterConfig,
    reward,
    device: torch.device,
    z: int,
    base_degrees: list[int],
    full_degrees: list[int],
    executor: ProcessPoolExecutor | None,
) -> None:
    H_peg = build_irregular_peg_batch(
        m=args.m,
        n=args.n,
        degrees=full_degrees,
        count=args.baseline_k,
        seed=args.seed + 600_000,
        device=device,
    )
    balanced_B = torch.stack(
        [
            make_balanced_base(
                mb=args.mb,
                nb=args.nb,
                base_degrees=base_degrees,
                seed=args.seed + 610_000 + i,
                max_entry=1,
            )
            for i in range(args.baseline_k)
        ]
    )
    H_balanced = upper.lift_base_batch(
        balanced_B,
        z=z,
        seed_base=args.seed + 620_000,
        device=device,
        lift_mode=args.lift_mode,
        lift_executor=executor,
        lift_workers=args.lift_workers,
        lift_chunk_size=args.lift_chunk_size,
        lift_worker_batch_size=args.lift_worker_batch_size,
    )
    rows = [
        {
            "name": "irregular_peg_same_profile",
            "degree_spec": degree_spec_text(full_degrees),
            **summarize_H(H_peg, reward, cfg, require_full_rank=args.require_full_rank_reward),
            "base_row_std": "",
        },
        {
            "name": "balanced_builder",
            "degree_spec": degree_spec_text(full_degrees),
            **summarize_H(H_balanced, reward, cfg, require_full_rank=args.require_full_rank_reward),
            "base_row_std": upper.mean_row_std(balanced_B),
        },
    ]
    write_csv(args.out_dir / "baselines.csv", rows)


def clip_ppo_gradients(
    policy: torch.nn.Module,
    value: torch.nn.Parameter,
    *,
    max_norm: float,
    mode: str,
) -> Tensor:
    """Keep the scalar value loss from rescaling actor gradients when requested."""
    if mode == "joint":
        return torch.nn.utils.clip_grad_norm_([*policy.parameters(), value], max_norm)
    if mode != "policy":
        raise ValueError(f"Unknown PPO gradient clipping mode: {mode}")
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm)
    torch.nn.utils.clip_grad_norm_([value], max_norm)
    return norm


def train_ppo(
    *,
    args: argparse.Namespace,
    cfg: RayleighLowIterConfig,
    reward,
    device: torch.device,
    z: int,
    action_masks: dict[int, Tensor],
    executor: ProcessPoolExecutor | None,
) -> list[dict[str, object]]:
    policy = make_policy(args, device)
    value = torch.nn.Parameter(torch.tensor(0.0, device=device))
    optimizer = torch.optim.Adam([*policy.parameters(), value], lr=args.lr)
    generator = torch.Generator(device=device).manual_seed(args.seed + 303)
    curve: list[dict[str, object]] = []
    best_mean = math.inf
    best_single = math.inf
    optimizer_updates = 0
    for step in range(args.steps):
        with torch.no_grad():
            B, old_logp, entropy = sample_policy(
                policy,
                args=args,
                action_masks=action_masks,
                generator=generator,
                batch_size=args.batch_size,
            )
        H, bler = lift_and_bler(
            B,
            args=args,
            reward=reward,
            device=device,
            z=z,
            seed_base=args.seed + 50_000 + step * 1000,
            executor=executor,
        )
        valid = torch.isfinite(bler)
        returns = terminal_log_reward(
            bler,
            valid,
            reward_tau=cfg.reward_tau,
            floor=cfg.floor(),
            invalid_log_reward=args.invalid_log_reward,
        ).detach()
        old_logp = old_logp.detach()
        advantage = returns - value.detach()
        advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
        last_loss = torch.tensor(0.0, device=device)
        last_clip_frac = 0.0
        for _ in range(args.ppo_epochs):
            use_categorical_entropy = getattr(args, "ppo_entropy_mode", "legacy") == "categorical"
            logp_result = policy.log_prob_variable_degrees(
                B=B,
                degree_choices=args._degree_choices,
                action_masks_by_degree=action_masks,
                temperature=args.temperature,
                stability_eta=args.stability_eta,
                stability_bhat=args.stability_bhat,
                return_entropy=use_categorical_entropy,
            )
            if use_categorical_entropy:
                new_logp, entropy_bonus = logp_result
            else:
                new_logp = logp_result
                entropy_bonus = -new_logp.mean() / max(1, 2 * args.nb)
            log_ratio = (new_logp - old_logp).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)
            unclipped = ratio * advantage
            clipped = ratio.clamp(1.0 - args.ppo_clip, 1.0 + args.ppo_clip) * advantage
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = 0.5 * (value - returns).square().mean()
            loss = (
                policy_loss
                + args.ppo_value_coef * value_loss
                - args.ppo_entropy_coef * entropy_bonus
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = clip_ppo_gradients(
                policy,
                value,
                max_norm=args.grad_clip,
                mode=getattr(args, "ppo_grad_clip_mode", "joint"),
            )
            optimizer.step()
            optimizer_updates += 1
            last_loss = loss.detach()
            last_clip_frac = float(
                ((ratio - 1.0).abs() > args.ppo_clip).to(torch.float32).mean().item()
            )
        if step % args.eval_every == 0 or step == args.steps - 1:
            metrics, eval_B = evaluate_policy(
                policy,
                args=args,
                action_masks=action_masks,
                reward=reward,
                cfg=cfg,
                device=device,
                z=z,
                step=step,
                executor=executor,
            )
            row: dict[str, object] = {
                "step": step,
                "algorithm": "ppo",
                "loss": float(last_loss.item()),
                "logz": float(value.item()),
                "entropy": float(entropy.detach().item()),
                "train_mean_bler": float(bler[valid].mean().item())
                if bool(valid.any().item())
                else float("nan"),
                "train_best_bler": float(bler[valid].min().item())
                if bool(valid.any().item())
                else float("nan"),
                "train_valid_frac": float(valid.to(torch.float32).mean().item()),
                "ppo_clip_frac": last_clip_frac,
                "ppo_entropy_bonus": float(entropy_bonus.detach().item()),
                "ppo_grad_norm": float(grad_norm),
                "optimizer_updates": optimizer_updates,
                "training_candidate_requests": (step + 1) * args.batch_size,
                **{f"eval_{key}": val for key, val in metrics.items()},
            }
            curve.append(row)
            write_csv(args.out_dir / "train_curve.csv", curve)
            if args.save_eval_checkpoints:
                write_checkpoint(
                    args.out_dir / "checkpoints" / f"eval_step_{step:06d}.pt",
                    args=args,
                    step=step,
                    metrics=metrics,
                    B=eval_B,
                    policy=policy,
                )
            if metrics["mean_bler"] < best_mean:
                best_mean = metrics["mean_bler"]
                write_checkpoint(
                    args.out_dir / "best_mean_policy.pt",
                    args=args,
                    step=step,
                    metrics=metrics,
                    B=eval_B,
                    policy=policy,
                )
            if metrics["best_bler"] < best_single:
                best_single = metrics["best_bler"]
                write_checkpoint(
                    args.out_dir / "best_single_policy.pt",
                    args=args,
                    step=step,
                    metrics=metrics,
                    B=eval_B,
                    policy=policy,
                )
            print(
                f"ppo step {step:4d} loss={float(last_loss):.4g} "
                f"eval={metrics['mean_bler']:.5f}/{metrics['best_bler']:.5f} "
                f"valid={metrics['valid_frac']:.2f} n4={metrics['mean_n4']:.2f} unique={metrics['base_unique_frac']:.2f}",
                flush=True,
            )
    write_checkpoint(
        args.out_dir / "final_policy.pt",
        args=args,
        step=args.steps - 1,
        metrics={},
        B=eval_B,
        policy=policy,
    )
    return curve


def train_evolution(
    *,
    args: argparse.Namespace,
    cfg: RayleighLowIterConfig,
    reward,
    device: torch.device,
    z: int,
    action_masks: dict[int, Tensor],
    executor: ProcessPoolExecutor | None,
) -> list[dict[str, object]]:
    generator_device = torch.Generator(device=device).manual_seed(args.seed + 303)
    generator_cpu = torch.Generator(device="cpu").manual_seed(args.seed + 404)
    start_step = 0
    skip_eval_step: int | None = None
    curve: list[dict[str, object]] = []
    if args.resume_checkpoint is not None:
        payload = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
        if payload.get("algorithm") != "evolution":
            raise ValueError(
                f"resume checkpoint is not an evolution checkpoint: {args.resume_checkpoint}"
            )
        saved_config = payload.get("config", {})
        for key in (
            "m",
            "n",
            "mb",
            "nb",
            "degree_choices",
            "stability_eta",
            "stability_bhat",
            "lift_mode",
            "channel",
        ):
            if str(saved_config.get(key)) != str(getattr(args, key)):
                raise ValueError(
                    f"resume config mismatch for {key}: checkpoint={saved_config.get(key)!r}, current={getattr(args, key)!r}"
                )
        saved_step = int(payload["step"])
        resume_state = payload.get("resume_state")
        if isinstance(resume_state, dict) and "next_population" in resume_state:
            population = torch.as_tensor(
                resume_state["next_population"], dtype=torch.int64, device=device
            )
            start_step = saved_step + 1
            if "generator_cpu_state" in resume_state:
                generator_cpu.set_state(
                    torch.as_tensor(
                        resume_state["generator_cpu_state"], dtype=torch.uint8, device="cpu"
                    )
                )
            resume_kind = "exact"
        else:
            population = torch.as_tensor(
                payload["eval_base_matrices"], dtype=torch.int64, device=device
            )
            start_step = saved_step
            skip_eval_step = saved_step
            generator_cpu.manual_seed(args.seed + 404 + 1_000_003 * saved_step)
            resume_kind = "warm"
        if int(population.shape[0]) != int(args.population_size):
            raise ValueError(
                f"resume population has {population.shape[0]} members, expected {args.population_size}"
            )
        curve = read_existing_curve(args.out_dir / "train_curve.csv", through_step=saved_step)
        print(
            f"resuming evolution ({resume_kind}) from checkpoint step {saved_step}; next loop step={start_step}",
            flush=True,
        )
    else:
        population = random_population(
            args=args,
            action_masks=action_masks,
            device=device,
            generator=generator_device,
            count=args.population_size,
        )
    action_masks_cpu = {degree: masks.detach().to("cpu") for degree, masks in action_masks.items()}
    archive: dict[bytes, tuple[float, Tensor]] = {}
    best_mean = min((float(row["eval_mean_bler"]) for row in curve), default=math.inf)
    best_single = min((float(row["eval_best_bler"]) for row in curve), default=math.inf)
    for step in range(start_step, args.steps):
        H, bler = lift_and_bler(
            population,
            args=args,
            reward=reward,
            device=device,
            z=z,
            seed_base=args.seed + 50_000 + step * 1000,
            executor=executor,
        )
        valid = torch.isfinite(bler)
        fitness = terminal_log_reward(
            bler,
            valid,
            reward_tau=cfg.reward_tau,
            floor=cfg.floor(),
            invalid_log_reward=args.invalid_log_reward,
        )
        for b, score in zip(population[valid].detach().to("cpu"), bler[valid].detach().to("cpu")):
            key = b.numpy().tobytes()
            value = float(score.item())
            if key not in archive or value < archive[key][0]:
                archive[key] = (value, b.clone())
        if len(archive) > args.archive_capacity:
            keep = sorted(archive.items(), key=lambda item: item[1][0])[: args.archive_capacity]
            archive = dict(keep)
        should_eval = (
            step % args.eval_every == 0 or step == args.steps - 1
        ) and step != skip_eval_step
        eval_B: Tensor | None = None
        metrics: dict[str, float] | None = None
        if should_eval:
            eval_H, eval_bler = lift_and_bler(
                population,
                args=args,
                reward=reward,
                device=device,
                z=z,
                seed_base=args.seed + 100_000 + step * 1000,
                executor=executor,
                budget_phase="monitor",
            )
            metrics = population_metrics(
                population,
                eval_H,
                eval_bler,
                cfg,
                stability_bhat=args.stability_bhat,
            )
            row: dict[str, object] = {
                "step": step,
                "algorithm": "evolution",
                "loss": float(bler[valid].mean().item())
                if bool(valid.any().item())
                else float("nan"),
                "logz": 0.0,
                "entropy": float("nan"),
                "train_mean_bler": float(bler[valid].mean().item())
                if bool(valid.any().item())
                else float("nan"),
                "train_best_bler": float(bler[valid].min().item())
                if bool(valid.any().item())
                else float("nan"),
                "train_valid_frac": float(valid.to(torch.float32).mean().item()),
                "archive_size": float(len(archive)),
                **{f"eval_{key}": val for key, val in metrics.items()},
            }
            curve.append(row)
            write_csv(args.out_dir / "train_curve.csv", curve)
            eval_B = population.detach().to("cpu")
            if metrics["mean_bler"] < best_mean:
                best_mean = metrics["mean_bler"]
                write_checkpoint(
                    args.out_dir / "best_mean_population.pt",
                    args=args,
                    step=step,
                    metrics=metrics,
                    B=eval_B,
                )
            if metrics["best_bler"] < best_single:
                best_single = metrics["best_bler"]
                write_checkpoint(
                    args.out_dir / "best_single_population.pt",
                    args=args,
                    step=step,
                    metrics=metrics,
                    B=eval_B,
                )
            print(
                f"evolution step {step:4d} eval={metrics['mean_bler']:.5f}/{metrics['best_bler']:.5f} "
                f"valid={metrics['valid_frac']:.2f} n4={metrics['mean_n4']:.2f} "
                f"unique={metrics['base_unique_frac']:.2f} archive={len(archive)}",
                flush=True,
            )
        next_population = breed_population(
            population,
            fitness,
            args=args,
            action_masks_cpu=action_masks_cpu,
            generator=generator_cpu,
        )
        if should_eval and args.save_eval_checkpoints:
            assert eval_B is not None and metrics is not None
            write_checkpoint(
                args.out_dir / "checkpoints" / f"eval_step_{step:06d}.pt",
                args=args,
                step=step,
                metrics=metrics,
                B=eval_B,
                resume_state={
                    "next_population": next_population.detach().to("cpu"),
                    "generator_cpu_state": generator_cpu.get_state(),
                },
            )
        population = next_population
    archive_rows = sorted(archive.values(), key=lambda item: item[0])
    archive_B = (
        torch.stack([item[1] for item in archive_rows], dim=0)
        if archive_rows
        else population.detach().to("cpu")
    )
    torch.save(
        {
            "algorithm": "evolution",
            "config": vars(args),
            "population": population.detach().to("cpu"),
            "archive_base_matrices": archive_B,
            "archive_observed_bler": torch.tensor([item[0] for item in archive_rows]),
        },
        args.out_dir / "final_population.pt",
    )
    return curve


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Matched PPO/evolution baselines for the protograph upper search MDP."
    )
    parser.add_argument("--algorithm", choices=("ppo", "evolution"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--m", type=int, default=32)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--mb", type=int, default=8)
    parser.add_argument("--nb", type=int, default=16)
    parser.add_argument("--degree-profile", default="2x44+3x8+4x12")
    parser.add_argument(
        "--degree-order", choices=("sorted", "high_first", "interleave"), default="interleave"
    )
    parser.add_argument("--degree-choices", default="2,3,4")
    parser.add_argument("--stability-eta", type=float, default=0.7)
    parser.add_argument("--stability-bhat", type=float, default=0.3)
    parser.add_argument(
        "--lift-mode",
        choices=("peg", "ace_peg", "greedy_n4", "random", "block_peg"),
        default="ace_peg",
    )
    parser.add_argument("--channel", choices=("rayleigh", "awgn"), default="rayleigh")
    parser.add_argument("--snr-db", type=float, default=5.5)
    parser.add_argument("--bp-iter", type=int, default=10)
    parser.add_argument("--bp-alpha", type=float, default=0.65)
    parser.add_argument("--reward-tau", type=float, default=0.02)
    parser.add_argument(
        "--require-full-rank-reward",
        action="store_true",
        help="Skip channel MC for rank-deficient H and exclude them from BLER summaries.",
    )
    parser.add_argument(
        "--invalid-log-reward",
        type=float,
        default=-50.0,
        help="Finite epsilon-support log reward for rank-deficient candidates.",
    )
    parser.add_argument("--eval-trials", type=int, default=16384)
    parser.add_argument(
        "--reward-backend", choices=("torch", "edge-gpu", "cpu-mp"), default="edge-gpu"
    )
    parser.add_argument("--h-chunk-size", type=int, default=32)
    parser.add_argument("--trial-chunk-size", type=int, default=16384)
    parser.add_argument("--cache-capacity", type=int, default=32768)
    parser.add_argument("--codeword-cache-capacity", type=int, default=32768)
    parser.add_argument("--common-random", action="store_true")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-k", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--graph-rounds", type=int, default=2)
    parser.add_argument("--state-mode", choices=("row_load", "matrix", "graph"), default="graph")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--ppo-clip", type=float, default=0.2)
    parser.add_argument("--ppo-value-coef", type=float, default=0.5)
    parser.add_argument("--ppo-entropy-coef", type=float, default=0.0)
    parser.add_argument(
        "--ppo-entropy-mode",
        choices=("legacy", "categorical"),
        default="legacy",
        help="Categorical entropy on visited states, or the historical cross-entropy proxy.",
    )
    parser.add_argument(
        "--ppo-grad-clip-mode",
        choices=("joint", "policy"),
        default="joint",
        help="Clip actor/value jointly (historical) or separately.",
    )
    parser.add_argument("--population-size", type=int, default=32)
    parser.add_argument("--evo-elites", type=int, default=8)
    parser.add_argument("--evo-mutation-rate", type=float, default=0.15)
    parser.add_argument("--evo-crossover-rate", type=float, default=0.5)
    parser.add_argument("--archive-capacity", type=int, default=4096)
    parser.add_argument("--baseline-k", type=int, default=64)
    parser.add_argument("--lift-workers", type=int, default=32)
    parser.add_argument("--lift-chunk-size", type=int, default=1)
    parser.add_argument("--lift-worker-batch-size", type=int, default=1)
    parser.add_argument(
        "--save-eval-checkpoints", dest="save_eval_checkpoints", action="store_true", default=True
    )
    parser.add_argument(
        "--no-save-eval-checkpoints", dest="save_eval_checkpoints", action="store_false"
    )
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.m % args.mb != 0 or args.n % args.nb != 0 or args.m // args.mb != args.n // args.nb:
        raise ValueError("m/mb and n/nb must define the same lifting factor Z")
    if abs(args.temperature - 1.0) > 1e-9:
        print("warning: the matched comparison protocol expects --temperature 1.0", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    z = args.n // args.nb
    full_degrees = parse_degree_spec(args.degree_profile, n=args.n)
    base_degrees = upper.order_base_degrees(
        compress_degree_spec_to_base(full_degrees, z=z), args.degree_order
    )
    args._degree_choices = upper.parse_int_list(args.degree_choices)
    action_masks = upper.action_masks_for_degrees(args.mb, args._degree_choices, device)
    write_config(args.out_dir / "config.json", args)
    cfg = RayleighLowIterConfig(
        snr_db=args.snr_db,
        rate=(args.n - args.m) / args.n,
        bp_max_iter=args.bp_iter,
        bp_alpha=args.bp_alpha,
        n_trials=args.eval_trials,
        random_codewords=True,
        reward_tau=args.reward_tau,
    )
    reward = make_reward(args, cfg, device=device, seed=args.seed + 101)
    executor = ProcessPoolExecutor(max_workers=args.lift_workers) if args.lift_workers > 1 else None
    started = time.perf_counter()
    try:
        if args.algorithm == "ppo":
            train_ppo(
                args=args,
                cfg=cfg,
                reward=reward,
                device=device,
                z=z,
                action_masks=action_masks,
                executor=executor,
            )
        else:
            train_evolution(
                args=args,
                cfg=cfg,
                reward=reward,
                device=device,
                z=z,
                action_masks=action_masks,
                executor=executor,
            )
        write_baselines(
            args=args,
            cfg=cfg,
            reward=reward,
            device=device,
            z=z,
            base_degrees=base_degrees,
            full_degrees=full_degrees,
            executor=executor,
        )
        (args.out_dir / "summary.md").write_text(
            "\n".join(
                [
                    f"# {args.algorithm.upper()} Protograph Search",
                    "",
                    f"- channel: `{args.channel}` at {args.snr_db} dB",
                    f"- sampling temperature: `{args.temperature}`",
                    f"- steps: {args.steps}, batch/population: {args.batch_size if args.algorithm == 'ppo' else args.population_size}",
                    f"- elapsed_s: {time.perf_counter() - started:.3f}",
                    "- objective contains no N4, PEG, or channel-structure heuristic.",
                    "",
                ]
            ),
            encoding="utf-8",
        )
    finally:
        reward.close()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)
    print(f"Wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
