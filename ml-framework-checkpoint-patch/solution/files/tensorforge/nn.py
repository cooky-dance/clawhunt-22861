"""Layer descriptions that a checkpoint graph can refer to."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Union

from .limits import MAX_FEATURES


def _check_features(label: str, value: int) -> None:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 1 <= value <= MAX_FEATURES
    ):
        raise ValueError(f"{label} must be an integer from 1 to {MAX_FEATURES}")


@dataclass(frozen=True)
class Linear:
    """Affine projection of the last dimension."""

    in_features: int
    out_features: int

    def __post_init__(self) -> None:
        _check_features("in_features", self.in_features)
        _check_features("out_features", self.out_features)


@dataclass(frozen=True)
class LayerNorm:
    """Normalisation over the last dimension."""

    normalized_shape: int

    def __post_init__(self) -> None:
        _check_features("normalized_shape", self.normalized_shape)


@dataclass(frozen=True)
class Dropout:
    """Randomly zeroes elements with probability ``p`` during training."""

    p: float

    def __post_init__(self) -> None:
        if not isinstance(self.p, (int, float)) or isinstance(self.p, bool):
            raise ValueError("p must be a number")
        # Written so that NaN, for which every comparison is false, fails.
        if not 0 <= self.p < 1:
            raise ValueError("p must be at least 0 and less than 1")


@dataclass(frozen=True)
class GELU:
    """Gaussian error linear unit."""


def init_bound(fan_in: int, fan_out: int) -> float:
    """Return the Glorot uniform bound for a weight of the given fans."""
    return math.sqrt(6.0 / (fan_in + fan_out))


def load_vocab(path: Union[str, Path]) -> list[str]:
    """Read a vocabulary file with one token per line."""
    return Path(path).read_text(encoding="utf-8").splitlines()
