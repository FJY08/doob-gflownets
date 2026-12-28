"""Full-coordinate HyperGrid with lazy, injective indexing; no state quotient."""

import numpy as np
import torch


class LazyTable:
    dtype = torch.float32

    def __init__(self, grid, kind):
        self.grid, self.kind = grid, kind

    def __getitem__(self, index):
        if isinstance(index, tuple):
            ids, actions = index
            table = getattr(self.grid, self.kind)(ids)
            actions = torch.as_tensor(actions, device=self.grid.device, dtype=torch.long)
            return table.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        return getattr(self.grid, self.kind)(index)


class Grid:
    def __init__(self, D, H, device="cpu"):
        self.D, self.H, self.n = D, H, H**D
        self.max_length = D * (H - 1) + 1
        self.device = torch.device(device)
        self.stride = torch.tensor([H**i for i in range(D - 1, -1, -1)], device=device)
        self.ft, self.ct = LazyTable(self, "features"), LazyTable(self, "children")
        self.mt, self.pbt = LazyTable(self, "mask"), LazyTable(self, "backward")

    def coordinates(self, ids):
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long) % self.n
        return (ids[..., None] // self.stride) % self.H

    def features(self, ids):
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        # Match previous float64 feature construction, then cast to network precision.
        z = self.coordinates(ids).double() / (self.H - 1)
        rows = [z]
        for f in [1, 2, 4]:
            phase = 2 * np.pi * f * z
            rows.append(torch.stack([torch.sin(phase), torch.cos(phase)], -1).flatten(-2))
        rows.append((ids >= self.n).double()[..., None])
        return torch.cat(rows, -1).float()

    def mask(self, ids):
        coords = self.coordinates(ids)
        return torch.cat(
            [coords < self.H - 1, torch.ones_like(coords[..., :1], dtype=torch.bool)], -1
        )

    def children(self, ids):
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        moves = ids[..., None] + (self.coordinates(ids) < self.H - 1) * self.stride
        return torch.cat([moves, (ids + self.n)[..., None]], -1)

    def backward(self, ids):
        coords = self.coordinates(ids)
        count = (coords > 0).sum(-1, keepdim=True)
        child_counts = count + ((coords == 0) & (coords < self.H - 1))
        return torch.cat(
            [
                -child_counts.clamp_min(1).float().log(),
                torch.zeros_like(count, dtype=torch.float32),
            ],
            -1,
        )


def make_landscape(D=8, H=10, seed=914091):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0.15, 0.85, (4, D))
    centers[2:] = rng.uniform(0.30, 0.70, (2, D))
    matrices = np.stack(
        [np.eye(D) * rng.uniform(0.85, 1.15, D) + rng.normal(0, 0.13, (D, D)) for _ in range(4)]
    )
    background = rng.uniform(0.4, 1.6, D)
    background /= background.sum()
    return dict(
        D=np.array(D),
        H=np.array(H),
        centers=centers,
        matrices=matrices,
        heights=np.array([0.82, 0.78, 1.0, 0.95]),
        widths=np.array([0.27, 0.29, 0.145, 0.16]),
        background=background,
        seed=np.array(seed),
    )


def score_numpy(coords, landscape):
    z = np.asarray(coords, dtype=np.float64) / (int(landscape["H"]) - 1)
    scores = []
    for c, A, h, width in zip(
        landscape["centers"], landscape["matrices"], landscape["heights"], landscape["widths"]
    ):
        transformed = (z - c) @ A
        scores.append(h * np.exp(-np.square(transformed).mean(-1) / (2 * width**2)))
    return 0.98 * np.max(scores, axis=0) + 0.02 * (z @ landscape["background"])


def score_torch(coords, landscape):
    z = coords.double() / (int(landscape["H"]) - 1)
    scores = []
    for c, A, h, width in zip(
        landscape["centers"], landscape["matrices"], landscape["heights"], landscape["widths"]
    ):
        transformed = (z - torch.as_tensor(c, device=z.device)) @ torch.as_tensor(
            A, device=z.device
        )
        scores.append(
            float(h) * torch.exp(-transformed.square().mean(-1) / (2 * float(width) ** 2))
        )
    bg = torch.as_tensor(landscape["background"], device=z.device)
    return 0.98 * torch.stack(scores).max(0).values + 0.02 * (z @ bg)


class RewardAPI:
    def __init__(self, path):
        self.landscape = dict(np.load(path))
        self.D, self.H = int(self.landscape["D"]), int(self.landscape["H"])
        self.n = self.H**self.D
        self.stride = self.H ** np.arange(self.D - 1, -1, -1)
        self.requests = 0

    def query(self, terminal_indices):
        ids = np.asarray(terminal_indices)
        if (
            ids.ndim != 1
            or not np.issubdtype(ids.dtype, np.integer)
            or np.any(ids < 0)
            or np.any(ids >= self.n)
        ):
            raise ValueError("invalid STOP terminals")
        self.requests += len(ids)
        return score_numpy((ids[:, None] // self.stride) % self.H, self.landscape)


def utility(grid):
    raise RuntimeError(
        "No full utility table: use the STOP API or independent streaming reference."
    )
