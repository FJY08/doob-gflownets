import subprocess, sys
import numpy as np
from experiments.backend import ROOT


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def test_scripts(tmp_path):
    base = [
        "scripts/train.py",
        "--experiment",
        "hg24",
        "--map",
        "k4_test1",
        "--method",
        "convex_doob",
        "--pb",
        "state_only",
        "--seed",
        95301,
        "--device",
        "cpu",
        "--threads",
        1,
        "--betas",
        "0,24,96",
    ]
    run(*base, "--output", tmp_path / "a", "--steps", 1)
    run(
        "scripts/evaluate.py",
        tmp_path / "a/final.pt",
        "--betas",
        "0,24,96",
        "--output",
        tmp_path / "b",
    )
    np.testing.assert_allclose(
        np.load(tmp_path / "a/laws.npy"), np.load(tmp_path / "b/laws.npy"), atol=1e-7
    )
    run(*base, "--output", tmp_path / "c", "--steps", 2, "--resume-from", tmp_path / "a/final.pt")
    run(*base, "--output", tmp_path / "d", "--steps", 2)
    np.testing.assert_array_equal(
        np.load(tmp_path / "c/laws.npy"), np.load(tmp_path / "d/laws.npy")
    )


def test_8d(tmp_path):
    run(
        "scripts/train_8d.py",
        "--steps",
        1,
        "--device",
        "cpu",
        "--pb",
        "conditional",
        "--output",
        tmp_path / "eight",
    )
    assert len(list((tmp_path / "eight").rglob("final.pt"))) == 1
