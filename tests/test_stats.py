# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import math

import numpy as np
import pytest

from mpstencils.stats import median_ci, paired, sign_test


def test_sign_test_known_values() -> None:
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 5) == 1.0
    assert sign_test(12, 2) == pytest.approx(2 * sum(math.comb(14, i) for i in range(3)) / 2**14)
    assert sign_test(12, 2) < 0.05 < sign_test(11, 3)
    assert sign_test(200, 0) == pytest.approx(2.0**-199)


def test_median_ci_brackets_the_median_and_narrows_with_more_cases() -> None:
    rng = np.random.default_rng(0)
    small, large = median_ci(rng.normal(size=50)), median_ci(rng.normal(size=2000))
    for r in (small, large):
        assert r["low"] <= r["median"] <= r["high"]
    assert large["high"] - large["low"] < small["high"] - small["low"]


def test_paired_counts_and_ratio() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    r = paired(a / 10, a)
    assert (r["smaller"], r["larger"], r["ties"]) == (5, 0, 0)
    assert r["ratio"]["median"] == pytest.approx(0.1)
    assert paired(a, a)["sign_test_p"] == 1.0
