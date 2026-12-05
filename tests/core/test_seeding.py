"""Tests for deterministic SHA-256 seeding utilities."""

from __future__ import annotations

import numpy as np

from agentgym.core.seeding import derive_seed, make_np_rng, make_rng, set_global_seed


def test_derive_seed_is_deterministic_and_sensitive() -> None:
    s1 = derive_seed(42, "codefix", 3)
    s2 = derive_seed(42, "codefix", 3)
    assert s1 == s2
    assert isinstance(s1, int)
    assert 0 <= s1 < 2**64

    assert derive_seed(42, "codefix", 4) != s1
    assert derive_seed(43, "codefix", 3) != s1
    assert derive_seed(42, "tooluse", 3) != s1


def test_make_rng_reproducible_and_isolated() -> None:
    r1 = make_rng(123, "a")
    r2 = make_rng(123, "a")
    r3 = make_rng(123, "b")
    assert [r1.randint(0, 10000) for _ in range(10)] == [r2.randint(0, 10000) for _ in range(10)]
    assert [r1.randint(0, 10000) for _ in range(5)] != [r3.randint(0, 10000) for _ in range(5)]


def test_make_np_rng_reproducible() -> None:
    g1 = make_np_rng(999, "sql", 2)
    g2 = make_np_rng(999, "sql", 2)
    assert np.array_equal(g1.integers(0, 1000, size=20), g2.integers(0, 1000, size=20))


def test_set_global_seed_determinism() -> None:
    import random

    set_global_seed(777)
    vals1 = (random.random(), float(np.random.random()))
    set_global_seed(777)
    vals2 = (random.random(), float(np.random.random()))
    assert vals1 == vals2
