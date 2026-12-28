"""Re-evaluate a trusted finite-DAG checkpoint using its saved run identity."""

import argparse, subprocess, sys
from pathlib import Path
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--betas", default="full")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    c = torch.load(a.checkpoint, map_location="cpu", weights_only=True)["meta"]["config"]
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("train.py")),
        "--checkpoint",
        str(a.checkpoint),
        "--output",
        str(a.output),
        "--betas",
        a.betas,
        "--device",
        a.device,
        "--map",
        c["task"],
        "--method",
        c["public_method"],
    ]
    for key in ("experiment", "pb", "seed", "lr", "recipe", "ablation", "dictionary", "bound"):
        if c.get(key) is not None:
            cmd.extend(["--" + key, str(c[key])])
    if c["pb"] == "temperature_conditioned":
        cmd.append("--pb-control")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
