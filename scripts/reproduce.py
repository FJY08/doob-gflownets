"""Verify reference assets and regenerate the paper's plots and numerical tables."""

from pathlib import Path
import argparse, hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def verify():
    manifest = json.loads((ROOT / "paper/manifest.json").read_text())
    for path, digest in manifest["sha256"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reference file changed: {path}")
    print("Verified", len(manifest["sha256"]), "reference files")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true")
    g.add_argument("--figure", type=int, choices=range(1, 19))
    g.add_argument("--table", type=int, choices=range(3, 18))
    g.add_argument("--all", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/paper")
    parser.add_argument(
        "--runs", type=Path, help="Use a complete, fresh confirmation matrix for figure 1 or 2"
    )
    a = parser.parse_args()
    if a.runs and a.figure not in (1, 2):
        parser.error("--runs requires --figure 1 or 2")
    manifest = verify()
    if a.verify:
        return
    out = a.output.resolve()
    if any(out.is_relative_to(ROOT / d) for d in ("paper", "configs")):
        parser.error("Choose a separate output directory")
    out.mkdir(parents=True, exist_ok=True)
    if a.all or a.table:
        from paper.tables.export import export

        for n in map(int, manifest["tables"]) if a.all else [a.table]:
            export(n, out)
            print("Table", n)
    if a.all or a.figure:
        from paper.plotting.figures import render

        for n in map(int, manifest["figures"]) if a.all else [a.figure]:
            render(n, out, a.runs)
            print("Figure", n)
    print("Output", out)


if __name__ == "__main__":
    main()
