"""Cross-process deterministic seeding utilities for AgentGym."""

from __future__ import annotations

import hashlib
import random

import numpy as np


def derive_seed(seed: int, *components: str | int) -> int:
    """Derive a deterministic 64-bit unsigned integer seed via SHA-256.

    Unlike Python's built-in `hash()`, this is invariant across processes,
    PYTHONHASHSEED settings, and operating systems.
    """
    hasher = hashlib.sha256()
    hasher.update(str(seed).encode("utf-8"))
    for comp in components:
        hasher.update(b"|")
        hasher.update(str(comp).encode("utf-8"))
    return int.from_bytes(hasher.digest()[:8], byteorder="big", signed=False)


def make_rng(seed: int, *components: str | int) -> random.Random:
    """Create a deterministic `random.Random` instance from `(seed, *components)`."""
    return random.Random(derive_seed(seed, *components))


def make_np_rng(seed: int, *components: str | int) -> np.random.Generator:
    """Create a deterministic `numpy.random.Generator` from `(seed, *components)`."""
    return np.random.default_rng(derive_seed(seed, *components))


def set_global_seed(seed: int) -> None:
    """Seed Python's global `random`, NumPy legacy RNG, and PyTorch if installed."""
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
