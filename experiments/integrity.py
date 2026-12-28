"""Fail-closed checks for run identity, complete evaluation grids and file receipts."""

from pathlib import Path
import json
import math

from experiments.backend import sha


IDENTITY_FIELDS = (
    "experiment",
    "task",
    "method",
    "pb",
    "seed",
    "lr",
    "recipe",
    "train_upper_bound",
    "data_sha256",
    "ablation",
    "dictionary",
    "topology_sha256",
    "bound",
)


def require_fields(actual, expected, fields, label):
    for key in fields:
        if key not in actual:
            raise ValueError(f"{label}: missing identity field {key}")
        if actual[key] != expected[key]:
            raise ValueError(f"{label}: {key} mismatch: {actual[key]!r} != {expected[key]!r}")


def validate_checkpoint(payload, expected, *, spec):
    """Check identity before loading any weights or restoring optimizers/RNG."""
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError("Checkpoint must contain model weights and identity metadata")
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("Checkpoint has no identity metadata")
    config = meta.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("Checkpoint config must be a mapping")
    if all(key in config for key in IDENTITY_FIELDS):
        require_fields(config, expected, IDENTITY_FIELDS, "Checkpoint")
        if config.get("mode") != "training":
            raise ValueError("Checkpoint must originate from a training run")
        source = "embedded_training_config"
    else:
        raise ValueError("Use a checkpoint with complete training metadata")
    step = meta.get("step")
    if type(step) is not int or not 0 <= step <= spec["steps"]:
        raise ValueError("Checkpoint has an invalid or missing training step")
    return dict(
        status="PASS",
        source=source,
        step=step,
        identity={key: expected[key] for key in IDENTITY_FIELDS},
    )


def complete_curve(rows, expected_betas, label):
    """Require the complete grid; tolerate only floating-point roundoff.

    Values are assigned to the corresponding registered beta without any
    interpolation. 1e-12 relative/absolute tolerance accommodates historical
    NumPy grid serialization differences, not missing temperature coverage.
    """
    if not isinstance(rows, list) or len(rows) != len(expected_betas):
        raise ValueError(
            f"{label}: incomplete evaluation grid; expected "
            f"{len(expected_betas)} temperatures, got "
            f"{len(rows) if isinstance(rows, list) else 'non-list'}"
        )
    curve = {}
    for row in rows:
        beta, tv = float(row["beta"]), float(row["full_terminal_tv"])
        if not math.isfinite(beta) or beta < 0 or beta in curve:
            raise ValueError(f"{label}: nonfinite, negative or duplicate beta")
        if not math.isfinite(tv) or not -1e-12 <= tv <= 1 + 1e-12:
            raise ValueError(f"{label}: invalid TV")
        curve[beta] = tv
    actual, expected = sorted(curve), sorted(map(float, expected_betas))
    if len(set(expected)) != len(expected) or not all(
        math.isfinite(b) and b >= 0 for b in expected
    ):
        raise ValueError("Invalid registered evaluation grid")
    for got, want in zip(actual, expected):
        if not math.isclose(got, want, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{label}: evaluation grid mismatch: {got} != {want}")
    return {want: curve[got] for got, want in zip(actual, expected)}


def read_metrics(path, expected_betas, expected_hash):
    if not isinstance(expected_hash, str) or sha(path) != expected_hash:
        raise ValueError(f"{path}: metrics SHA-256 mismatch or missing receipt")
    return complete_curve(json.loads(Path(path).read_text()), expected_betas, str(path))
