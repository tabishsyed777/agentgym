"""Validated settings for network model adapters."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TransportConfig:
    timeout_s: float

    @classmethod
    def resolve(cls, timeout_s: float | None) -> TransportConfig:
        if timeout_s is None:
            timeout_s = float(os.getenv("AGENTGYM_MODEL_TIMEOUT_SECONDS", "60"))
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Model timeout must be positive and finite")
        return cls(timeout_s=timeout_s)
