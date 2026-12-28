"""Discrete-input memoryless and Markov channels for codeword transmission.

All channels operate on transmitted **bit** tensors of shape ``(..., n)`` and
return a ``ChannelOutput`` carrying both a hard view and a soft (LLR) view
where applicable. BPSK mapping is bit ``0 -> +1``, bit ``1 -> -1``.

Conventions
-----------
- Inputs are ``int64`` 0/1 tensors of arbitrary leading shape.
- The returned ``llr`` tensor has the same leading shape and float dtype.
  ``LLR > 0`` means bit ``0`` is more likely.
- The returned ``hard`` tensor is ``int64`` and contains a hard decision
  using the channel's natural thresholding (sign of the received sample for
  AWGN, the received bit for BSC, etc.).
- Erasure-capable channels return ``hard`` with values in ``{0, 1, -1}``,
  where ``-1`` is the erasure symbol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass
class ChannelOutput:
    """Container for a single channel realisation."""

    hard: Tensor  # int64, possibly with -1 for erasures
    llr: Tensor  # float, same shape as hard (NaN/inf where erased)
    extra: dict  # channel-specific info (state trace, fading gains, ...)


def _bpsk(bits: Tensor) -> Tensor:
    """Map bits -> BPSK symbols. 0 -> +1, 1 -> -1."""
    return 1.0 - 2.0 * bits.to(torch.float32)


# -----------------------------------------------------------------------------
# Binary symmetric channel
# -----------------------------------------------------------------------------
def bsc(bits: Tensor, p: float, generator: Optional[torch.Generator] = None) -> ChannelOutput:
    """Binary symmetric channel with crossover probability ``p``."""
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"BSC p must be in [0,1], got {p}")
    flips = torch.rand(bits.shape, generator=generator, device=bits.device) < p
    received = bits.to(torch.int64) ^ flips.to(torch.int64)
    # LLR for BSC: for received bit r, LLR(bit=0) = (1-2r) * log((1-p)/p)
    if p == 0.0:
        L = torch.full(bits.shape, float("inf"), device=bits.device, dtype=torch.float32)
        L = L * (1.0 - 2.0 * received.to(torch.float32))
    elif p == 1.0:
        L = torch.full(bits.shape, float("-inf"), device=bits.device, dtype=torch.float32)
        L = L * (1.0 - 2.0 * received.to(torch.float32))
    else:
        L = (1.0 - 2.0 * received.to(torch.float32)) * float(torch.log(torch.tensor((1 - p) / p)))
    return ChannelOutput(hard=received, llr=L, extra={"p": p})


# -----------------------------------------------------------------------------
# Binary erasure channel
# -----------------------------------------------------------------------------
def bec(bits: Tensor, eps: float, generator: Optional[torch.Generator] = None) -> ChannelOutput:
    """Binary erasure channel with erasure probability ``eps``."""
    if not (0.0 <= eps <= 1.0):
        raise ValueError(f"BEC eps must be in [0,1], got {eps}")
    erased = torch.rand(bits.shape, generator=generator, device=bits.device) < eps
    hard = bits.to(torch.int64).clone()
    hard[erased] = -1
    L = torch.where(
        erased,
        torch.zeros_like(hard, dtype=torch.float32),
        (1.0 - 2.0 * bits.to(torch.float32)) * float("inf"),
    )
    return ChannelOutput(hard=hard, llr=L, extra={"eps": eps})


# -----------------------------------------------------------------------------
# AWGN with BPSK
# -----------------------------------------------------------------------------
def snr_db_to_sigma(snr_db: float, rate: float = 1.0, energy_per_info_bit: bool = True) -> float:
    """Translate ``Eb/N0`` (or ``Es/N0``) in dB to noise std for unit-energy BPSK.

    With BPSK, ``Es = 1``. If ``energy_per_info_bit`` is True the input is
    interpreted as ``Eb/N0`` and converted via ``Es/N0 = (Eb/N0) + 10 log10(R)``.
    Returns ``sigma`` such that the channel is ``y = x + N(0, sigma^2)``.
    """
    if energy_per_info_bit:
        snr_es_db = snr_db + 10.0 * torch.log10(torch.tensor(float(rate))).item()
    else:
        snr_es_db = snr_db
    snr_lin = 10 ** (snr_es_db / 10.0)
    # Es/N0 = 1 / (2 sigma^2)  =>  sigma = sqrt(1 / (2 * snr_lin))
    return float((1.0 / (2.0 * snr_lin)) ** 0.5)


def awgn_bpsk(
    bits: Tensor,
    sigma: float,
    generator: Optional[torch.Generator] = None,
) -> ChannelOutput:
    """AWGN channel with BPSK input. ``sigma`` is the noise standard deviation."""
    x = _bpsk(bits)
    noise = (
        torch.randn(x.shape, generator=generator, device=bits.device, dtype=torch.float32) * sigma
    )
    y = x + noise
    # LLR(bit=0) = 2 y / sigma^2
    L = 2.0 * y / (sigma**2)
    hard = (y < 0).to(torch.int64)
    return ChannelOutput(hard=hard, llr=L, extra={"sigma": sigma, "y": y})


# -----------------------------------------------------------------------------
# Gilbert--Elliott burst channel
# -----------------------------------------------------------------------------
def gilbert_elliott(
    bits: Tensor,
    p_good: float = 1e-3,
    p_bad: float = 0.3,
    p_g2b: float = 0.05,
    p_b2g: float = 0.5,
    init: str = "stationary",
    state_aware_llr: bool = True,
    generator: Optional[torch.Generator] = None,
) -> ChannelOutput:
    """Two-state Gilbert--Elliott burst channel.

    Each transmitted bit lives in either the *good* state (BSC with crossover
    ``p_good``) or the *bad* state (BSC with crossover ``p_bad``). State evolves
    as a Markov chain with transition probabilities ``p_g2b`` (good->bad) and
    ``p_b2g`` (bad->good). The starting state is drawn from the stationary
    distribution unless ``init`` is ``'good'`` or ``'bad'``.

    The channel iterates along the *last* dimension (the codeword axis); states
    in different leading-batch positions evolve independently.

    ``state_aware_llr`` controls what reliability the decoder receives:

    - ``True`` (default): the *oracle* LLR using the actual realised per-bit
      state. With ``p_bad ~ 0.5`` the bad bits carry ~0 LLR, so the channel
      reduces to a *clustered-erasure* channel with known erasure positions —
      girth/stopping-set governed, structurally like AWGN.
    - ``False``: a *state-agnostic* LLR using the stationary average crossover
      ``eps_avg = pi_good*p_good + pi_bad*p_bad`` for every bit (the decoder does
      NOT know where the bursts are). The received bits are still corrupted by
      the true bursty process; only the reliability is mismatched. This is the
      realistic burst-channel regime where code structure beyond girth matters.

    The realised state trace is always exposed in ``extra``.
    """
    *lead, n = bits.shape
    device = bits.device
    pi_bad = p_g2b / (p_g2b + p_b2g) if (p_g2b + p_b2g) > 0 else 0.0
    pi_good = 1.0 - pi_bad

    # Initial state per leading position: 0=good, 1=bad
    if init == "good":
        state = torch.zeros(lead, device=device, dtype=torch.int64)
    elif init == "bad":
        state = torch.ones(lead, device=device, dtype=torch.int64)
    elif init == "stationary":
        u = torch.rand(lead, generator=generator, device=device)
        state = (u < pi_bad).to(torch.int64)
    else:
        raise ValueError(f"unknown init={init!r}")

    state_trace = torch.zeros((*lead, n), device=device, dtype=torch.int64)
    received = torch.zeros_like(bits, dtype=torch.int64)

    p_good_t = torch.tensor(p_good, device=device)
    p_bad_t = torch.tensor(p_bad, device=device)

    for t in range(n):
        # apply BSC for the current state
        u = torch.rand(lead, generator=generator, device=device)
        cross_prob = torch.where(state == 0, p_good_t, p_bad_t)
        flips = u < cross_prob
        received[..., t] = bits[..., t].to(torch.int64) ^ flips.to(torch.int64)
        state_trace[..., t] = state
        # transition
        u2 = torch.rand(lead, generator=generator, device=device)
        new_state = state.clone()
        # in good (0): -> bad with prob p_g2b
        in_good = state == 0
        new_state = torch.where(in_good & (u2 < p_g2b), torch.ones_like(state), new_state)
        # in bad (1): -> good with prob p_b2g
        in_bad = state == 1
        new_state = torch.where(in_bad & (u2 < p_b2g), torch.zeros_like(state), new_state)
        state = new_state

    # LLR(0) = (1 - 2 r) * log((1 - eps) / eps). Oracle: eps = realised state's
    # crossover. State-agnostic: eps = stationary average (decoder is blind to the
    # burst positions), giving a constant-magnitude LLR mismatched to the truth.
    if state_aware_llr:
        eps = torch.where(state_trace == 0, p_good_t, p_bad_t).to(torch.float32)
    else:
        eps_avg = float(pi_good) * float(p_good) + float(pi_bad) * float(p_bad)
        eps = torch.full_like(received, eps_avg, dtype=torch.float32)
    eps = eps.clamp(min=1e-12, max=1.0 - 1e-12)
    L = (1.0 - 2.0 * received.to(torch.float32)) * torch.log((1.0 - eps) / eps)

    extra = {
        "state_trace": state_trace,
        "stationary_pi_bad": pi_bad,
        "p_good": p_good,
        "p_bad": p_bad,
        "p_g2b": p_g2b,
        "p_b2g": p_b2g,
    }
    return ChannelOutput(hard=received, llr=L, extra=extra)


# -----------------------------------------------------------------------------
# Bernoulli--Gaussian impulsive noise on BPSK
# -----------------------------------------------------------------------------
def bg_impulsive_bpsk(
    bits: Tensor,
    sigma_bg: float,
    sigma_imp: float,
    p_imp: float,
    generator: Optional[torch.Generator] = None,
) -> ChannelOutput:
    """BPSK in mixture noise: with prob ``1-p_imp`` use AWGN ``N(0, sigma_bg^2)``,
    otherwise use the impulsive component ``N(0, sigma_imp^2)``.

    The LLR is computed under a *Gaussian mixture* assumption that the decoder
    knows the mixture parameters but not which component is active.
    """
    x = _bpsk(bits)
    impulse = torch.rand(bits.shape, generator=generator, device=bits.device) < p_imp
    bg_noise = torch.randn(bits.shape, generator=generator, device=bits.device) * sigma_bg
    imp_noise = torch.randn(bits.shape, generator=generator, device=bits.device) * sigma_imp
    n = torch.where(impulse, imp_noise, bg_noise)
    y = x + n

    # LLR under Gaussian mixture
    def log_pdf(y, mu, s):
        return (
            -0.5 * ((y - mu) / s) ** 2
            - torch.log(torch.tensor(s))
            - 0.5 * torch.log(torch.tensor(2 * 3.141592653589793))
        )

    def log_mix(y, mu):
        a = torch.log(torch.tensor(1 - p_imp)) + log_pdf(y, mu, sigma_bg)
        b = torch.log(torch.tensor(p_imp)) + log_pdf(y, mu, sigma_imp)
        return torch.logaddexp(a, b)

    L = log_mix(y, +1.0) - log_mix(y, -1.0)
    hard = (y < 0).to(torch.int64)
    return ChannelOutput(
        hard=hard,
        llr=L,
        extra={
            "impulse_mask": impulse,
            "y": y,
            "sigma_bg": sigma_bg,
            "sigma_imp": sigma_imp,
            "p_imp": p_imp,
        },
    )


# -----------------------------------------------------------------------------
# Rayleigh fading + AWGN
# -----------------------------------------------------------------------------
def rayleigh_awgn_bpsk(
    bits: Tensor,
    sigma: float,
    block_length: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> ChannelOutput:
    """BPSK over a Rayleigh fading channel followed by AWGN.

    If ``block_length`` is None (default), each bit experiences an independent
    fading gain (fast fading). Otherwise, fading gains are constant for blocks
    of ``block_length`` bits along the last dimension.

    The LLR uses the *known* fading gain ``h`` (coherent decoding).
    """
    *lead, n = bits.shape
    device = bits.device
    if block_length is None:
        # complex Gaussian magnitude -> Rayleigh
        re = torch.randn(bits.shape, generator=generator, device=device)
        im = torch.randn(bits.shape, generator=generator, device=device)
        h = torch.sqrt((re**2 + im**2) / 2.0)
    else:
        n_blocks = (n + block_length - 1) // block_length
        re = torch.randn((*lead, n_blocks), generator=generator, device=device)
        im = torch.randn((*lead, n_blocks), generator=generator, device=device)
        h_blk = torch.sqrt((re**2 + im**2) / 2.0)
        h = h_blk.repeat_interleave(block_length, dim=-1)[..., :n]
    x = _bpsk(bits)
    noise = torch.randn(bits.shape, generator=generator, device=device) * sigma
    y = h * x + noise
    L = 2.0 * h * y / (sigma**2)
    hard = (y < 0).to(torch.int64)
    return ChannelOutput(hard=hard, llr=L, extra={"h": h, "y": y, "sigma": sigma})


# -----------------------------------------------------------------------------
# Quantized AWGN
# -----------------------------------------------------------------------------
def quantized_awgn_bpsk(
    bits: Tensor,
    sigma: float,
    n_bits: int = 3,
    clip: float = 3.0,
    generator: Optional[torch.Generator] = None,
) -> ChannelOutput:
    """AWGN BPSK followed by a uniform mid-tread quantiser of resolution
    ``n_bits`` over the symmetric range ``[-clip, +clip]``.

    The returned LLR is the exact bin-integrated likelihood ratio

    ``log P(bin | bit=0) - log P(bin | bit=1)``

    under the AWGN model.  The first and last bins include the saturated tails
    outside ``[-clip, +clip]``.  This avoids the high-SNR overconfidence caused
    by applying the unquantised AWGN formula ``2*y_q/sigma^2`` to the bin
    centre.
    """
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if n_bits <= 0:
        raise ValueError(f"n_bits must be positive, got {n_bits}")
    if clip <= 0.0:
        raise ValueError(f"clip must be positive, got {clip}")

    out = awgn_bpsk(bits, sigma, generator=generator)
    y = out.extra["y"]
    levels = 2**n_bits
    step = (2 * clip) / levels
    y_q = torch.clamp(y, -clip + 1e-9, clip - 1e-9)
    bin_idx = torch.floor((y_q + clip) / step).to(torch.int64).clamp(0, levels - 1)
    y_q = -clip + (bin_idx + 0.5) * step

    lower = -clip + bin_idx.to(torch.float32) * step
    upper = lower + step
    first = bin_idx == 0
    last = bin_idx == levels - 1
    lower = torch.where(first, torch.full_like(lower, float("-inf")), lower)
    upper = torch.where(last, torch.full_like(upper, float("inf")), upper)

    sqrt2 = 2.0**0.5

    def normal_cdf(z: Tensor) -> Tensor:
        return 0.5 * (1.0 + torch.erf(z / sqrt2))

    # bit 0 -> mean +1, bit 1 -> mean -1.
    p0 = normal_cdf((upper - 1.0) / sigma) - normal_cdf((lower - 1.0) / sigma)
    p1 = normal_cdf((upper + 1.0) / sigma) - normal_cdf((lower + 1.0) / sigma)
    tiny = torch.finfo(torch.float32).tiny
    L = torch.log(p0.clamp_min(tiny)) - torch.log(p1.clamp_min(tiny))
    hard = (L < 0).to(torch.int64)
    out.extra["y_quantized"] = y_q
    out.extra["quant_bin"] = bin_idx
    return ChannelOutput(hard=hard, llr=L, extra=out.extra)
