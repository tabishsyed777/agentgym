"""Difficulty curriculum scheduler for CodeFixEnv RL training."""

from __future__ import annotations

from collections import deque

from agentgym.core.generator import validate_difficulty
from agentgym.core.seeding import derive_seed
from agentgym.training.config import CurriculumSettings


class DifficultyCurriculum:
    """Manages task difficulty progression and disjoint train/eval seed sampling."""

    def __init__(
        self,
        settings: CurriculumSettings,
        *,
        base_seed: int = 42,
        held_out_base_seed: int = 10000,
    ) -> None:
        self.settings = settings
        self.base_seed = base_seed
        self.held_out_base_seed = held_out_base_seed
        self.current_difficulty = validate_difficulty(settings.start_difficulty)
        self.max_difficulty = validate_difficulty(settings.max_difficulty)
        self._outcomes: deque[bool] = deque(maxlen=max(1, settings.window_size))
        self._history: list[tuple[int, int]] = []

    def record_outcome(self, passed: bool, step_idx: int) -> bool:
        """Record a verified rollout outcome; return True if difficulty increased."""
        self._outcomes.append(bool(passed))
        if self.settings.strategy == "fixed":
            return False

        if (
            self.settings.strategy == "adaptive"
            and len(self._outcomes) >= self.settings.window_size
            and self.current_difficulty < self.max_difficulty
        ):
            win_rate = sum(1 for x in self._outcomes if x) / len(self._outcomes)
            if win_rate >= self.settings.advance_threshold:
                self.current_difficulty += 1
                self._outcomes.clear()
                self._history.append((step_idx, self.current_difficulty))
                return True
        return False

    def difficulty_for_progress(self, step_idx: int, total_steps: int) -> int:
        """Compute difficulty for a training step under the configured strategy."""
        if self.settings.strategy == "fixed":
            return self.current_difficulty
        if self.settings.strategy == "linear":
            span = self.max_difficulty - self.settings.start_difficulty
            if span <= 0 or total_steps <= 1:
                return self.current_difficulty
            frac = min(1.0, max(0.0, step_idx / max(1, total_steps - 1)))
            level = self.settings.start_difficulty + int(frac * (span + 0.999))
            self.current_difficulty = min(self.max_difficulty, level)
            return self.current_difficulty
        return self.current_difficulty

    def sample_seed_and_difficulty(
        self, sample_idx: int, *, total_samples: int = 128
    ) -> tuple[int, int]:
        """Deterministically derive a training `(seed, difficulty)` disjoint from held-out seeds."""
        diff = self.difficulty_for_progress(sample_idx, total_samples)
        # Keep training seeds strictly below held_out_base_seed to prevent seed leakage
        upper = max(100, self.held_out_base_seed - 1)
        train_seed = derive_seed(self.base_seed, "train", diff, sample_idx) % upper
        return int(train_seed), diff
