"""Physical additive interference; original nominal channel and decoder retained."""

from contextlib import contextmanager
import math
import torch


@contextmanager
def interference(rho, seed, kind="impulsive", probability=0.02):
    if rho < 0 or kind not in ("impulsive", "gaussian") or not 0 < probability <= 1:
        raise ValueError("Invalid interference parameters")
    # An exact zero bypass preserves nominal RNG consumption and arithmetic.
    if rho == 0:
        yield {"calls": 0}
        return
    import run_redline as red
    import gfn_ecc_core.rayleigh_low_iter as ray

    original_awgn, original_ray = red.awgn_bpsk, ray.rayleigh_awgn_bpsk
    original_common = ray._rayleigh_from_common_samples
    generators = {}
    counters = {"calls": 0}

    def modify(out, sigma):
        y = out.extra["y"]
        key = str(y.device)
        if key not in generators:
            generators[key] = torch.Generator(device=y.device).manual_seed(seed)
        gen = generators[key]
        extra = torch.randn(y.shape, device=y.device, dtype=y.dtype, generator=gen)
        if kind == "impulsive":
            mask = torch.rand(y.shape, device=y.device, generator=gen) < probability
            extra = extra * mask * math.sqrt(rho / probability)
        else:
            extra = extra * math.sqrt(rho)
        y = y + sigma * extra
        h = out.extra.get("h", 1.0)
        out.extra["y"] = y
        out.llr = 2 * h * y / sigma**2
        out.hard = (y < 0).long()
        counters["calls"] += 1
        return out

    def awgn(bits, sigma, **kwargs):
        return modify(original_awgn(bits, sigma=sigma, **kwargs), sigma)

    def fading(bits, sigma, **kwargs):
        return modify(original_ray(bits, sigma=sigma, **kwargs), sigma)

    def common(bits, samples, sigma, start, end):
        return modify(original_common(bits, samples, sigma, start, end), sigma)

    red.awgn_bpsk, ray.rayleigh_awgn_bpsk = awgn, fading
    ray._rayleigh_from_common_samples = common
    try:
        yield counters
    finally:
        red.awgn_bpsk, ray.rayleigh_awgn_bpsk = original_awgn, original_ray
        ray._rayleigh_from_common_samples = original_common
