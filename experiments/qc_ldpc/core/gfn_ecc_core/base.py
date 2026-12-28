"""Minimal base types for the reward API.

The MC reward only reads ``state.H``; the other fields are kept (optional) so
code that constructs a full terminal state still type-checks. The second-paradigm
trainer passes a light ``state.H`` shim, so a full EnvState is rarely needed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import torch.nn as nn
from torch import Tensor


@dataclass
class LongCodeProxyWeights:
    """Cheap long-code structural proxy reward weights (rank + cycle + regularity).

    Not an exact minimum-distance objective — a scalable LDPC-style proxy for the
    algebraic FL-DB stage (full-rank + low-n4/n6 + row-degree regularity)."""

    rank: float = 5.0
    full_rank_bonus: float = 0.0
    rank_deficit_penalty: float = 0.0
    rank_lag_penalty: float = 0.0
    log1p_n4: float = 0.2
    log1p_n6: float = 0.02
    row_degree_var: float = 1.0
    pair_tail: float = 0.0
    pair_tail_threshold: float = 1.0
    pair_tail_max: float = 0.0
    density_l1: float = 0.0
    target_col_weight: Optional[float] = None
    constant: float = 0.0
    temperature: float = 1.0


@dataclass
class EnvState:
    """Terminal-state wrapper for the reward API (only ``H`` is required)."""

    H: Tensor
    t: int = 0
    basis: Optional[Tensor] = None
    pivot_rows: Optional[Tensor] = None
    ranks: Optional[Tensor] = None
    row_degrees: Optional[Tensor] = None
    pair_counts: Optional[Tensor] = None
    n4_counts: Optional[Tensor] = None

    @property
    def batch_size(self) -> int:
        return self.H.shape[0]


class Reward(nn.Module, ABC):
    """Abstract terminal reward: ``state -> (B,)`` log-reward."""

    @abstractmethod
    def log_reward(self, state) -> Tensor:
        raise NotImplementedError

    def forward(self, state) -> Tensor:
        return self.log_reward(state)

    def __call__(self, state) -> Tensor:  # type: ignore[override]
        return super().__call__(state)


class IntermediateReward(nn.Module, ABC):
    """Heuristic log-reward defined at EVERY state (FL-DB per-step potential)."""

    @abstractmethod
    def log_reward(self, state) -> Tensor:
        raise NotImplementedError

    def forward(self, state) -> Tensor:
        return self.log_reward(state)

    def __call__(self, state) -> Tensor:  # type: ignore[override]
        return super().__call__(state)
