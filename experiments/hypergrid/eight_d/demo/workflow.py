import json
import os
from pathlib import Path
import random
import numpy as np
import torch


def load_config(path):
    return json.loads(Path(path).read_text())


def run_dir(root, key, smoke=False):
    env, r, method, seed = key
    return Path(root) / ("smoke" if smoke else "runs") / "demo" / env / r / method / f"seed_{seed}"


def save_checkpoint(path, model, optimizer, streams, meta):
    value = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "streams": streams.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
        "metadata": meta.copy(),
    }
    tmp = Path(str(path) + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def restore_checkpoint(path, model, optimizer, streams):
    value = torch.load(path, map_location=model.policy.grid.device, weights_only=False)
    model.load_state_dict(value["model"])
    optimizer.load_state_dict(value["optimizer"])
    streams.load_state_dict(value["streams"])
    torch.set_rng_state(value["torch_rng"].cpu())
    if value["cuda_rng"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in value["cuda_rng"]])
    np.random.set_state(value["numpy_rng"])
    random.setstate(value["python_rng"])
    return value["metadata"]
