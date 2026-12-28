"""Utilities for short-code, low-iteration Rayleigh BP experiments.

This module is intentionally narrow and clean: it provides a reusable
Rayleigh/NMS-BP BLER evaluator plus an intermediate reward that can be used by
FL-DB or FL-subTB on partial Tanner states.  Partial states are interpreted as
their currently selected edges, i.e. undecided cells are treated as zeros.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional

import torch
from torch import Tensor

from .base import IntermediateReward
from .eval._compat import gf2_matmul
from .eval.algebraic import generator_matrix, sample_codewords
from .eval.channels import ChannelOutput, rayleigh_awgn_bpsk, snr_db_to_sigma
from .eval.decoders import BPConfig, bp_decode_batched_h, prepare_bp_batched_h


@dataclass(frozen=True)
class RayleighLowIterConfig:
    """Configuration for coherent Rayleigh + low-iteration BP BLER estimates."""

    snr_db: float = 6.0
    rate: float = 0.5
    bp_max_iter: int = 20
    bp_variant: str = "nms"
    bp_alpha: float = 0.75
    bp_beta: float = 0.15
    early_stop: bool = False
    block_length: Optional[int] = None
    n_trials: int = 2048
    random_codewords: bool = True
    bler_floor: Optional[float] = None
    reward_tau: float = 0.002

    def floor(self) -> float:
        if self.bler_floor is not None:
            return float(self.bler_floor)
        return 1.0 / (2.0 * float(self.n_trials))


def state_to_binary_H(state) -> Tensor:
    """Return ``(B,m,n)`` binary H, treating undecided entries as absent edges."""

    if not isinstance(state, Tensor) and hasattr(state, "H01"):
        return state.H01().to(torch.int64)
    H = state.H if (not isinstance(state, Tensor) and hasattr(state, "H")) else state
    return (H == 1).to(torch.int64)


class _MatrixLRU:
    """LRU for CPU-side GF(2) generator matrices keyed by H bytes."""

    def __init__(self, capacity: int):
        self.capacity = max(0, int(capacity))
        self.data: OrderedDict[tuple[tuple[int, ...], bytes], Tensor] = OrderedDict()

    def get(self, key: tuple[tuple[int, ...], bytes]) -> Optional[Tensor]:
        if self.capacity <= 0:
            return None
        val = self.data.get(key)
        if val is None:
            return None
        self.data.move_to_end(key)
        return val

    def put(self, key: tuple[tuple[int, ...], bytes], value: Tensor) -> None:
        if self.capacity <= 0:
            return
        self.data[key] = value.detach().to("cpu", dtype=torch.int64).contiguous()
        self.data.move_to_end(key)
        while len(self.data) > self.capacity:
            self.data.popitem(last=False)

    def clear(self) -> None:
        self.data.clear()

    def __len__(self) -> int:
        return len(self.data)


def _h_cache_key(H: Tensor) -> tuple[tuple[int, ...], bytes]:
    Hc = H.detach().to("cpu", dtype=torch.uint8).contiguous() & 1
    return tuple(Hc.shape), Hc.numpy().tobytes()


def _generator_from_cache(
    H: Tensor,
    cache: Optional[_MatrixLRU],
) -> Tensor:
    """Return a CPU generator matrix for ``ker(H)``.

    ``generator_matrix`` is Python/control-flow heavy.  Computing it on CUDA
    launches many tiny kernels and repeatedly synchronizes the host, so the
    Rayleigh MC path deliberately solves the nullspace on CPU and caches it.
    """

    H_cpu = H.detach().to("cpu", dtype=torch.int64).contiguous() & 1
    if cache is None or cache.capacity <= 0:
        return generator_matrix(H_cpu).to("cpu", dtype=torch.int64).contiguous()
    key = _h_cache_key(H_cpu)
    cached = cache.get(key)
    if cached is not None:
        return cached
    G = generator_matrix(H_cpu).to("cpu", dtype=torch.int64).contiguous()
    cache.put(key, G)
    return G


def _sample_codewords_from_generator(
    G_cpu: Tensor,
    n_samples: int,
    *,
    device: torch.device,
    generator: Optional[torch.Generator],
) -> Tensor:
    n = int(G_cpu.shape[1])
    k = int(G_cpu.shape[0])
    if n_samples == 0:
        return torch.zeros((0, n), dtype=torch.int64, device=device)
    if k == 0:
        return torch.zeros((n_samples, n), dtype=torch.int64, device=device)

    gen_device = getattr(generator, "device", torch.device("cpu"))
    if generator is not None and gen_device.type != device.type:
        messages = torch.randint(
            0,
            2,
            (n_samples, k),
            generator=generator,
            dtype=torch.int64,
            device=torch.device("cpu"),
        ).to(device)
    else:
        messages = torch.randint(
            0,
            2,
            (n_samples, k),
            generator=generator,
            dtype=torch.int64,
            device=device,
        )
    return gf2_matmul(messages, G_cpu.to(device=device, dtype=torch.int64))


def _sample_bits_for_batch(
    H: Tensor,
    n_trials: int,
    random_codewords: bool,
    generator: Optional[torch.Generator],
    codeword_cache: Optional[_MatrixLRU] = None,
) -> Tensor:
    B, _, n = H.shape
    if not random_codewords:
        return torch.zeros((B, n_trials, n), dtype=torch.int64, device=H.device)
    if codeword_cache is not None and codeword_cache.capacity > 0:
        return torch.stack(
            [
                _sample_codewords_from_generator(
                    _generator_from_cache(H[b], codeword_cache),
                    n_trials,
                    device=H.device,
                    generator=generator,
                )
                for b in range(B)
            ],
            dim=0,
        )
    return torch.stack(
        [sample_codewords(H[b], n_trials, generator=generator) for b in range(B)],
        dim=0,
    )


@dataclass
class RayleighChannelSamples:
    """Common channel randomness shared across H matrices for one MC estimator."""

    h: Tensor
    noise: Tensor


class _TensorLRU:
    """Tiny LRU for scalar tensor values keyed by H bytes."""

    def __init__(self, capacity: int):
        self.capacity = max(0, int(capacity))
        self.data: OrderedDict[tuple[tuple[int, ...], bytes], float] = OrderedDict()

    def get(self, key: tuple[tuple[int, ...], bytes]) -> Optional[float]:
        if self.capacity <= 0:
            return None
        val = self.data.get(key)
        if val is None:
            return None
        self.data.move_to_end(key)
        return val

    def put(self, key: tuple[tuple[int, ...], bytes], value: float) -> None:
        if self.capacity <= 0:
            return
        self.data[key] = float(value)
        self.data.move_to_end(key)
        while len(self.data) > self.capacity:
            self.data.popitem(last=False)

    def __len__(self) -> int:
        return len(self.data)


def _make_common_rayleigh_samples(
    *,
    n_trials: int,
    n: int,
    cfg: RayleighLowIterConfig,
    sigma: float,
    device: torch.device,
    generator: Optional[torch.Generator],
) -> RayleighChannelSamples:
    del sigma  # sigma scales only the noise draw, not the cached standard normal.
    if cfg.block_length is None:
        re = torch.randn((n_trials, n), generator=generator, device=device)
        im = torch.randn((n_trials, n), generator=generator, device=device)
        h = torch.sqrt((re**2 + im**2) / 2.0)
    else:
        n_blocks = (n + cfg.block_length - 1) // cfg.block_length
        re = torch.randn((n_trials, n_blocks), generator=generator, device=device)
        im = torch.randn((n_trials, n_blocks), generator=generator, device=device)
        h_blk = torch.sqrt((re**2 + im**2) / 2.0)
        h = h_blk.repeat_interleave(cfg.block_length, dim=-1)[..., :n]
    noise = torch.randn((n_trials, n), generator=generator, device=device)
    return RayleighChannelSamples(h=h, noise=noise)


def _cfg_to_worker_dict(cfg: RayleighLowIterConfig, *, seed: int) -> dict[str, Any]:
    return {
        "snr_db": cfg.snr_db,
        "rate": cfg.rate,
        "bp_max_iter": cfg.bp_max_iter,
        "bp_variant": cfg.bp_variant,
        "bp_alpha": cfg.bp_alpha,
        "bp_beta": cfg.bp_beta,
        "early_stop": cfg.early_stop,
        "block_length": cfg.block_length,
        "n_trials": cfg.n_trials,
        "random_codewords": cfg.random_codewords,
        "bler_floor": cfg.bler_floor,
        "reward_tau": cfg.reward_tau,
        "seed": int(seed),
    }


def _cfg_from_worker_dict(d: dict[str, Any]) -> RayleighLowIterConfig:
    return RayleighLowIterConfig(
        snr_db=float(d["snr_db"]),
        rate=float(d["rate"]),
        bp_max_iter=int(d["bp_max_iter"]),
        bp_variant=str(d["bp_variant"]),
        bp_alpha=float(d["bp_alpha"]),
        bp_beta=float(d["bp_beta"]),
        early_stop=bool(d["early_stop"]),
        block_length=d["block_length"],
        n_trials=int(d["n_trials"]),
        random_codewords=bool(d["random_codewords"]),
        bler_floor=d["bler_floor"],
        reward_tau=float(d["reward_tau"]),
    )


def _cpu_mp_bler_worker(
    payload: tuple[int, Tensor, dict[str, Any], int, int],
) -> tuple[int, Tensor]:
    idx, H, cfg_dict, h_chunk, trial_chunk = payload
    torch.set_num_threads(1)
    cfg = _cfg_from_worker_dict(cfg_dict)
    gen = torch.Generator(device="cpu").manual_seed(int(cfg_dict["seed"]) + 1_000_000 + int(idx))
    bler = rayleigh_low_iter_bler_batch(
        H.to(torch.int64),
        cfg,
        h_chunk_size=h_chunk,
        trial_chunk_size=trial_chunk,
        generator=gen,
    )
    return idx, bler.cpu()


@torch.no_grad()
def rayleigh_low_iter_bler_batch_cpu_mp(
    H_batch: Tensor,
    cfg: RayleighLowIterConfig,
    *,
    workers: int = 24,
    h_per_worker: int = 2,
    h_chunk_size: int = 2,
    trial_chunk_size: int = 2048,
    seed: int = 0,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Tensor:
    """CPU multiprocessing BLER backend for many small Rayleigh BP jobs.

    This is mathematically the same MC estimator as :func:`rayleigh_low_iter_bler_batch`
    but splits the H batch across worker processes.  It is useful for the FL-DB
    prefix reward path, where many small BP decodes can be launch-bound on GPU.
    """

    H_cpu = (H_batch.detach().to("cpu", dtype=torch.int64).contiguous() == 1).to(torch.int64)
    h_per_worker = max(1, int(h_per_worker))
    chunks: list[tuple[int, Tensor, dict[str, Any], int, int]] = []
    cfg_dict = _cfg_to_worker_dict(cfg, seed=int(seed))
    for idx, s in enumerate(range(0, H_cpu.shape[0], h_per_worker)):
        e = min(H_cpu.shape[0], s + h_per_worker)
        chunks.append(
            (idx, H_cpu[s:e].contiguous(), cfg_dict, int(h_chunk_size), int(trial_chunk_size))
        )

    owns_pool = pool is None
    executor = pool if pool is not None else ProcessPoolExecutor(max_workers=max(1, int(workers)))
    try:
        outputs = list(executor.map(_cpu_mp_bler_worker, chunks))
    finally:
        if owns_pool:
            executor.shutdown(wait=True)

    outputs.sort(key=lambda x: x[0])
    out_cpu = torch.cat([x[1] for x in outputs], dim=0)
    return out_cpu.to(device=H_batch.device)


def _rayleigh_from_common_samples(
    bits: Tensor,
    samples: RayleighChannelSamples,
    sigma: float,
    start: int,
    end: int,
) -> ChannelOutput:
    x = 1.0 - 2.0 * bits.to(torch.float32)
    h = samples.h[start:end].unsqueeze(0).to(bits.device)
    noise = samples.noise[start:end].unsqueeze(0).to(bits.device) * sigma
    y = h * x + noise
    L = 2.0 * h * y / (sigma**2)
    hard = (y < 0).to(torch.int64)
    return ChannelOutput(hard=hard, llr=L, extra={"h": h, "y": y, "sigma": sigma})


def _prepare_bp_batched_h_fast(H: Tensor) -> tuple[Tensor, Tensor] | None:
    """Vectorized replacement for the Python-loop edge extraction when possible."""

    if H.ndim != 3:
        raise ValueError(f"H must have shape (H_batch,m,n), got {tuple(H.shape)}")
    H_ = (H == 1).to(torch.int64)
    B = H_.shape[0]
    nz = H_.nonzero(as_tuple=False)
    if nz.numel() == 0:
        empty = torch.empty((B, 0), dtype=torch.int64, device=H.device)
        return empty, empty
    counts = torch.bincount(nz[:, 0], minlength=B)
    if not bool(torch.all(counts == counts[0]).item()):
        return prepare_bp_batched_h(H_)
    E = int(counts[0].item())
    if E == 0:
        empty = torch.empty((B, 0), dtype=torch.int64, device=H.device)
        return empty, empty
    return nz[:, 1].reshape(B, E).contiguous(), nz[:, 2].reshape(B, E).contiguous()


@torch.no_grad()
def rayleigh_low_iter_bler_batch(
    H_batch: Tensor,
    cfg: RayleighLowIterConfig,
    *,
    h_chunk_size: int = 32,
    trial_chunk_size: int = 0,
    common_samples: Optional[RayleighChannelSamples] = None,
    use_common_random: bool = False,
    generator: Optional[torch.Generator] = None,
    codeword_cache: Optional[_MatrixLRU] = None,
) -> Tensor:
    """Estimate BLER for a batch of parity-check matrices.

    Args:
        H_batch: ``(B,m,n)`` binary parity-check matrices.
        cfg: channel/decoder/trial configuration.
        h_chunk_size: number of distinct H matrices per decode chunk.
        trial_chunk_size: split trials to reduce peak memory. A value <= 0 uses
            all trials in one chunk.
        common_samples: optional pre-generated Rayleigh fading/noise samples.
        use_common_random: when True, generate one common channel sample bank
            and share it across all H matrices in this call.
        generator: optional torch RNG for codewords/channel samples.

    Returns:
        ``(B,)`` float tensor of block error rates.
    """

    H_batch = (H_batch == 1).to(torch.int64)
    B, _m, n = H_batch.shape
    out = torch.empty(B, dtype=torch.float32, device=H_batch.device)
    sigma = snr_db_to_sigma(cfg.snr_db, rate=cfg.rate)
    bp_cfg = BPConfig(
        variant=cfg.bp_variant,
        max_iter=cfg.bp_max_iter,
        alpha=cfg.bp_alpha,
        beta=cfg.bp_beta,
        early_stop=cfg.early_stop,
    )
    chunk = max(1, int(h_chunk_size))
    trial_chunk = cfg.n_trials if trial_chunk_size <= 0 else max(1, int(trial_chunk_size))
    if common_samples is None and use_common_random:
        common_samples = _make_common_rayleigh_samples(
            n_trials=cfg.n_trials,
            n=n,
            cfg=cfg,
            sigma=sigma,
            device=H_batch.device,
            generator=generator,
        )
    for s in range(0, B, chunk):
        e = min(B, s + chunk)
        Hc = H_batch[s:e]
        prepared = _prepare_bp_batched_h_fast(Hc)
        err = torch.zeros((e - s,), dtype=torch.float32, device=H_batch.device)
        seen = 0
        for ts in range(0, cfg.n_trials, trial_chunk):
            te = min(cfg.n_trials, ts + trial_chunk)
            tc = te - ts
            bits_tx = _sample_bits_for_batch(
                Hc,
                tc,
                cfg.random_codewords,
                generator,
                codeword_cache=codeword_cache,
            )
            if common_samples is None:
                channel_out = rayleigh_awgn_bpsk(
                    bits_tx,
                    sigma=sigma,
                    block_length=cfg.block_length,
                    generator=generator,
                )
            else:
                channel_out = _rayleigh_from_common_samples(bits_tx, common_samples, sigma, ts, te)
            decoded, _success = bp_decode_batched_h(
                Hc,
                channel_out.llr,
                bp_cfg,
                prepared_edges=prepared,
            )
            block_error = (decoded.to(torch.int64) != bits_tx).any(dim=-1)
            err += block_error.to(torch.float32).sum(dim=-1)
            seen += tc
        out[s:e] = err / max(1, seen)
    return out


class RayleighPrefixBLERReward(IntermediateReward):
    """FL-compatible intermediate reward from direct prefix-H Rayleigh BLER.

    The reward is defined for every state by evaluating the currently selected
    edges as a partial parity-check matrix.  At terminal states this is the real
    terminal MC reward.  At intermediate states it is a construction potential,
    not a terminal value estimator.
    """

    def __init__(
        self,
        cfg: RayleighLowIterConfig,
        *,
        h_chunk_size: int = 32,
        trial_chunk_size: int = 0,
        backend: str = "torch",
        cpu_workers: int = 24,
        cpu_h_per_worker: int = 2,
        cpu_h_chunk_size: int = 2,
        cpu_trial_chunk_size: int = 2048,
        cpu_min_h: int = 64,
        cpu_seed: int = 0,
        cache_capacity: int = 0,
        codeword_cache_capacity: Optional[int] = None,
        deduplicate: bool = True,
        use_common_random: bool = False,
        generator: Optional[torch.Generator] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.h_chunk_size = int(h_chunk_size)
        self.trial_chunk_size = int(trial_chunk_size)
        if backend not in {"torch", "edge-gpu", "cpu-mp"}:
            raise ValueError(f"Unknown Rayleigh reward backend: {backend}")
        self.backend = backend
        self.cpu_workers = int(cpu_workers)
        self.cpu_h_per_worker = int(cpu_h_per_worker)
        self.cpu_h_chunk_size = int(cpu_h_chunk_size)
        self.cpu_trial_chunk_size = int(cpu_trial_chunk_size)
        self.cpu_min_h = int(cpu_min_h)
        self.cpu_seed = int(cpu_seed)
        self._cpu_call_index = 0
        self._cpu_pool: Optional[ProcessPoolExecutor] = None
        self.deduplicate = bool(deduplicate)
        self.use_common_random = bool(use_common_random)
        self.generator = generator
        # Cross-call caching is exact only for a fixed MC estimator.  When
        # common-random samples are disabled, repeated calls intentionally
        # resample the channel, so keep only within-call deduplication.
        self._cache = _TensorLRU(cache_capacity if self.use_common_random else 0)
        cw_cap = cache_capacity if codeword_cache_capacity is None else int(codeword_cache_capacity)
        # Generator matrices are deterministic functions of H, so this cache is
        # exact even when each reward call draws fresh channel samples.
        self._codeword_cache = _MatrixLRU(cw_cap)
        self._common_samples: dict[tuple[str, int | None, int], RayleighChannelSamples] = {}

    def clear_cache(self) -> None:
        self._cache.data.clear()
        self._codeword_cache.clear()

    def refresh_common_samples(self) -> None:
        """Start a fresh CRN block while retaining deterministic code caches."""

        self._common_samples.clear()
        # Scalar BLER cache entries are tied to the previous channel sample bank.
        self._cache.data.clear()

    def cache_size(self) -> int:
        return len(self._cache)

    def codeword_cache_size(self) -> int:
        return len(self._codeword_cache)

    def close(self) -> None:
        if self._cpu_pool is not None:
            self._cpu_pool.shutdown(wait=True)
            self._cpu_pool = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _pool(self) -> ProcessPoolExecutor:
        if self._cpu_pool is None:
            self._cpu_pool = ProcessPoolExecutor(max_workers=max(1, self.cpu_workers))
        return self._cpu_pool

    def _samples_for(self, H: Tensor) -> Optional[RayleighChannelSamples]:
        if not self.use_common_random:
            return None
        n = int(H.shape[-1])
        dev = H.device
        key = (dev.type, dev.index, n)
        samples = self._common_samples.get(key)
        if samples is None:
            sigma = snr_db_to_sigma(self.cfg.snr_db, rate=self.cfg.rate)
            samples = _make_common_rayleigh_samples(
                n_trials=self.cfg.n_trials,
                n=n,
                cfg=self.cfg,
                sigma=sigma,
                device=dev,
                generator=self.generator,
            )
            self._common_samples[key] = samples
        return samples

    def _bler_backend(self, H: Tensor) -> Tensor:
        if self.backend == "cpu-mp" and H.shape[0] >= max(1, self.cpu_min_h):
            seed = self.cpu_seed + 100_000 * self._cpu_call_index
            self._cpu_call_index += 1
            return rayleigh_low_iter_bler_batch_cpu_mp(
                H,
                self.cfg,
                workers=self.cpu_workers,
                h_per_worker=self.cpu_h_per_worker,
                h_chunk_size=self.cpu_h_chunk_size,
                trial_chunk_size=self.cpu_trial_chunk_size,
                seed=seed,
                pool=self._pool(),
            )
        return rayleigh_low_iter_bler_batch(
            H,
            self.cfg,
            h_chunk_size=self.h_chunk_size,
            trial_chunk_size=self.trial_chunk_size,
            common_samples=self._samples_for(H),
            use_common_random=False,
            generator=self.generator,
            codeword_cache=self._codeword_cache,
        )

    @torch.no_grad()
    def bler(self, state) -> Tensor:
        H = state_to_binary_H(state)
        B = H.shape[0]
        out = torch.empty(B, dtype=torch.float32, device=H.device)
        if not self.deduplicate and self._cache.capacity <= 0:
            return self._bler_backend(H)

        missing_keys: list[tuple[tuple[int, ...], bytes]] = []
        missing_H: list[Tensor] = []
        missing_positions: list[list[int]] = []
        key_to_slot: dict[tuple[tuple[int, ...], bytes], int] = {}
        for i in range(B):
            key = _h_cache_key(H[i])
            cached = self._cache.get(key)
            if cached is not None:
                out[i] = cached
                continue
            slot = key_to_slot.get(key)
            if slot is None:
                slot = len(missing_keys)
                key_to_slot[key] = slot
                missing_keys.append(key)
                missing_H.append(H[i])
                missing_positions.append([i])
            else:
                missing_positions[slot].append(i)

        if missing_H:
            H_eval = torch.stack(missing_H, dim=0)
            vals = self._bler_backend(H_eval)
            for key, val, positions in zip(missing_keys, vals, missing_positions):
                fval = float(val.item())
                self._cache.put(key, fval)
                for pos in positions:
                    out[pos] = fval
        return out

    @torch.no_grad()
    def log_reward(self, state) -> Tensor:
        bler = self.bler(state)
        return -torch.log(bler.clamp_min(self.cfg.floor())) / float(self.cfg.reward_tau)


@torch.no_grad()
def rayleigh_terminal_metrics(
    H_batch: Tensor,
    cfg: RayleighLowIterConfig,
    *,
    h_chunk_size: int = 32,
    generator: Optional[torch.Generator] = None,
) -> dict[str, float]:
    """Small summary dict for reports and smoke tests."""

    bler = rayleigh_low_iter_bler_batch(
        H_batch,
        cfg,
        h_chunk_size=h_chunk_size,
        generator=generator,
    )
    return {
        "mean_bler": float(bler.mean().item()),
        "best_bler": float(bler.min().item()),
        "worst_bler": float(bler.max().item()),
        "std_bler": float(bler.std(unbiased=False).item()),
    }


__all__ = [
    "RayleighLowIterConfig",
    "RayleighChannelSamples",
    "RayleighPrefixBLERReward",
    "rayleigh_low_iter_bler_batch",
    "rayleigh_low_iter_bler_batch_cpu_mp",
    "rayleigh_terminal_metrics",
    "state_to_binary_H",
]
