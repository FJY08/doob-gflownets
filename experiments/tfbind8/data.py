"""Read a local, ordered Design-Bench benchmark score array."""

import hashlib
import numpy as np


def rewards(path, expected):
    if not path.exists():
        raise FileNotFoundError(f"Supply {path} as described in docs/data.md")
    raw = np.load(path, allow_pickle=False).astype("<f8")
    validate(raw, expected)
    return np.log(np.maximum(raw, 0.001) / 0.001) / np.log(1000)


def validate(raw, expected):
    raw = np.asarray(raw, dtype="<f8")
    if raw.shape != (65536,) or hashlib.sha256(raw.tobytes()).hexdigest() != expected:
        raise ValueError("Unexpected TF-Bind-8 scores or terminal order")
