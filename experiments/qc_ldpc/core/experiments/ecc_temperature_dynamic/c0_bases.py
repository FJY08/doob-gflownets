"""Fixed, auditable C0 dictionaries in physical beta units."""

from copy import deepcopy
import math

ORIGINAL_CENTRES = [0.5, 1, 2, 3, 4, 6, 8, 12, 16, 20, 28, 40]
PROFILES = (
    "original",
    "scale32",
    "scale48",
    "scale64",
    "ecc_local12",
    "ecc_multiscale12",
    "ecc_wide48_v1",
)


def basis_spec(name="original"):
    if name not in PROFILES:
        raise ValueError(f"Unknown C0 basis: {name}")
    if name == "original" or name.startswith("scale"):
        scale = 1 if name == "original" else int(name[5:])
        centres = [scale * x for x in ORIGINAL_CENTRES]
        widths = [scale * (0.5 + 0.25 * x) for x in ORIGINAL_CENTRES]
    elif name == "ecc_local12":
        centres = [x for x in (400, 550, 700, 850, 1000, 1150) for _ in range(2)]
        widths = [60, 150] * 6
    elif name == "ecc_multiscale12":
        centres = [32, 128, 256, 384, 550, 550, 700, 700, 850, 850, 1000, 1000]
        widths = [16, 48, 64, 96, 60, 150, 60, 150, 60, 150, 60, 150]
    else:
        maximum = math.log(32768) / 0.01
        locations = [
            0,
            1 / 128,
            1 / 64,
            1 / 32,
            1 / 16,
            3 / 32,
            1 / 8,
            3 / 16,
            1 / 4,
            3 / 8,
            1 / 2,
            5 / 8,
            3 / 4,
            7 / 8,
            15 / 16,
            1,
        ]
        centres = [maximum * x for x in locations for _ in range(3)]
        widths = [
            maximum * min(max(x / 8, 1 / 256), 1 / 32) * scale
            for x in locations
            for scale in (1, 4, 16)
        ]
    return validate_spec(dict(name=name, centres=centres, widths=widths))


def validate_spec(spec):
    """Serialize the actual geometry, not merely a potentially changing preset name."""
    spec = deepcopy(spec)
    if set(spec) != {"name", "centres", "widths"}:
        raise ValueError("C0 basis requires exactly name, centres, widths")
    if not isinstance(spec["name"], str) or not spec["name"]:
        raise ValueError("C0 basis requires a nonempty name")
    if not 1 <= len(spec["centres"]) <= 256 or len(spec["centres"]) != len(spec["widths"]):
        raise ValueError("C0 requires matching, nonempty centre/width arrays (at most 256 terms)")
    for key in ("centres", "widths"):
        spec[key] = [float(v) for v in spec[key]]
        if not all(math.isfinite(v) and (v >= 0 if key == "centres" else v > 0) for v in spec[key]):
            raise ValueError("C0 centres must be nonnegative; widths positive; all finite")
    return spec
