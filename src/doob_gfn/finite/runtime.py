"""Checkpoint state and numerical conventions."""

import os
from pathlib import Path


def configure_torch(cpus):
    import torch

    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG before starting Python")
    torch.set_num_threads(cpus)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def checkpoint_save(path, model, optimizer, streams, meta):
    """Save optimizer, exact streams and RNG; metadata belongs to the caller."""
    import torch

    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            streams=streams.state_dict(),
            meta=meta,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        ),
        temporary,
    )
    temporary.replace(path)


def checkpoint_load(path, model, optimizer, streams):
    """Restore only an explicitly selected checkpoint; never restart silently."""
    import torch

    value = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(value["model"])
    optimizer.load_state_dict(value["optimizer"])
    for group in optimizer.param_groups:
        if not group.get("capturable", False) and not group.get("fused", False):
            for parameter in group["params"]:
                step = optimizer.state[parameter].get("step")
                if isinstance(step, torch.Tensor):
                    optimizer.state[parameter]["step"] = step.cpu()
    streams.load_state_dict(value["streams"])
    torch.set_rng_state(value["torch_rng"].cpu())
    if value["cuda_rng"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in value["cuda_rng"]])
    return value["meta"]
