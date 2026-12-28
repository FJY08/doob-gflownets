"""Validate locally supplied Design-Bench benchmark arrays and put them in DAG order."""

import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.backend import read_spec
from experiments.tfbind8.data import validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "scores",
        type=Path,
        help="Complete score vector in terminal order unless --indices is supplied",
    )
    p.add_argument(
        "--indices",
        type=Path,
        help="Optional corresponding [65536, 8] matrix of alphabet indices (0 to 3)",
    )
    a = p.parse_args()
    spec = read_spec("tfbind8")
    scores = np.load(a.scores, allow_pickle=False).astype("<f8").reshape(-1)
    if a.indices:
        x = np.load(a.indices, allow_pickle=False)
        if x.shape != (65536, 8) or x.dtype.kind not in "iu" or np.any(x < 0) or np.any(x >= 4):
            p.error("Expected integer indices, shape [65536,8], values 0 through 3")
        ids = np.ravel_multi_index(x.T, (4,) * 8)
        if len(np.unique(ids)) != 65536 or len(scores) != 65536:
            p.error("Provide one score per terminal")
        scores = scores[np.argsort(ids)]
    validate(scores, spec["data"]["tfbind8"]["sha256"])
    dest = ROOT / spec["raw_rewards"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        validate(np.load(dest, allow_pickle=False), spec["data"]["tfbind8"]["sha256"])
    else:
        with dest.open("xb") as f:
            np.save(f, scores, allow_pickle=False)
    print("Verified", dest)


if __name__ == "__main__":
    main()
