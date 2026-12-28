"""Online ECC oracle. No terminal catalogue or cross-call reward cache."""

from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import torch

from policy import LOG_SCALE
from run_autoregressive_upper import lift_base_batch, _lift_base_matrix_batch_worker
from run_redline import make_reward, evaluate_terminal_bler, _stable_seed_from_tensor
from gfn_ecc_core.rayleigh_low_iter import RayleighLowIterConfig


def reward_components(bler, valid):
    utility = torch.zeros_like(bler)
    utility[valid] = -bler[valid].clamp_min(1 / 32768).log() / LOG_SCALE
    log_r0 = torch.where(valid, 0.0, -50.0).to(bler)
    return utility, log_r0


class Oracle:
    def __init__(
        self,
        *,
        device,
        seed,
        channel="rayleigh",
        snr=5.5,
        trials=16384,
        workers=0,
        bp_iter=10,
        bp_alpha=0.65,
    ):
        self.device = torch.device(device)
        self.channel = channel
        self.workers = workers
        self.executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
        self.cfg = RayleighLowIterConfig(
            snr_db=snr,
            rate=0.5,
            bp_max_iter=bp_iter,
            bp_alpha=bp_alpha,
            n_trials=trials,
            bler_floor=1 / 32768,
            random_codewords=True,
            early_stop=False,
        )
        args = SimpleNamespace(
            channel=channel,
            h_chunk_size=32,
            trial_chunk_size=min(trials, 32768),
            cache_capacity=0,
            codeword_cache_capacity=32768,
            common_random=False,
            reward_backend="edge-gpu",
        )
        self.reward = make_reward(args, self.cfg, device=self.device, seed=seed)
        self.counts = dict(
            requests=0, valid_requests=0, unique_mc_codes=0, evaluated_mc_codes=0, mc_frames=0
        )

    def lift(self, B, seed):
        return lift_base_batch(
            B,
            z=4,
            seed_base=seed,
            device=self.device,
            lift_mode="ace_peg",
            lift_executor=self.executor,
            lift_workers=self.workers,
            lift_worker_batch_size=4,
        )

    def stable_lift(self, B):
        """One deterministic ACE-PEG lift per B, shared across comparisons."""
        b_cpu = B.detach().cpu().long()
        payload = [
            (
                b_cpu[i : i + 4].tolist(),
                4,
                [_stable_seed_from_tensor(b, 123) for b in b_cpu[i : i + 4]],
                "ace_peg",
            )
            for i in range(0, len(B), 4)
        ]
        chunks = (
            list(self.executor.map(_lift_base_matrix_batch_worker, payload))
            if self.executor
            else [_lift_base_matrix_batch_worker(x) for x in payload]
        )
        return torch.cat(chunks).to(self.device)

    @torch.no_grad()
    def evaluate(self, H):
        bler, valid, rank = evaluate_terminal_bler(H, self.reward, require_full_rank=True)
        unique = int(torch.unique(H[valid].flatten(1), dim=0).shape[0])
        self.counts["requests"] += len(H)
        self.counts["valid_requests"] += int(valid.sum())
        self.counts["unique_mc_codes"] += unique
        # The legacy AWGN backend does not deduplicate; count actual work.
        evaluated = unique if self.channel == "rayleigh" else int(valid.sum())
        self.counts["evaluated_mc_codes"] += evaluated
        self.counts["mc_frames"] += evaluated * self.cfg.n_trials
        return bler, valid, rank

    def state_dict(self):
        return dict(generator=self.reward.generator.get_state(), counts=dict(self.counts))

    def load_state_dict(self, state):
        self.reward.generator.set_state(state["generator"].cpu())
        self.counts = dict(state["counts"])

    def close(self):
        self.reward.close()
        if self.executor:
            self.executor.shutdown(wait=True)


def summarize(B, H, bler, valid, good_threshold=0.13):
    values = bler[valid]
    quantile = lambda q: float(torch.quantile(values, q)) if len(values) else None
    return dict(
        raw_k=len(B),
        valid_count=int(valid.sum()),
        valid_fraction=float(valid.float().mean()),
        mean_bler=float(values.mean()) if len(values) else None,
        min_bler=float(values.min()) if len(values) else None,
        p10_bler=quantile(0.1),
        p50_bler=quantile(0.5),
        p90_bler=quantile(0.9),
        good_fraction_raw=float((valid & (bler <= good_threshold)).float().mean()),
        good_threshold=good_threshold,
        unique_B=int(torch.unique(B.flatten(1), dim=0).shape[0]),
        unique_H=int(torch.unique(H.flatten(1), dim=0).shape[0]),
        unique_valid_H=int(torch.unique(H[valid].flatten(1), dim=0).shape[0]),
        mean_degree=float(B.sum(1).float().mean()),
    )
