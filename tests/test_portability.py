# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The gt4py version of the diffusion kernel against the NumPy one.

The embedded backend runs everywhere gt4py installs. The compiled CPU backend (gtfn_cpu) needs a C++
toolchain; it is tested only when MPS_GT4PY_COMPILED=1 is set (the gt4py job in CI sets it on Linux;
on the Windows machine of the results it could not build, see results/portability.json).
"""

import os
from typing import Any

import numpy as np
import pytest

pytest.importorskip("gt4py")

from mpstencils import portability
from mpstencils.engine import F32, F64

CFG = {"n": 16, "r": 0.1, "cases": 2, "modes": 6, "kmax": 3, "amplitude_k": 0.01, "background_k": 288.0,
       "seed": 3, "steps": 20}  # fmt: skip


@pytest.mark.parametrize("dtype", [F64, F32])
def test_embedded_backend_matches_numpy_bit_for_bit(dtype: np.dtype[Any]) -> None:
    r = portability.compare("embedded", dtype, CFG)
    assert r["max_change_from_start_k"] > 1e-4  # the kernel did change the field
    assert r["identical_share"] == 1.0, r
    assert r["max_abs_diff_k"] == 0.0


@pytest.mark.skipif(os.environ.get("MPS_GT4PY_COMPILED") != "1", reason="compiled gt4py backend not requested")
@pytest.mark.parametrize("dtype", [F64, F32])
def test_compiled_backend_matches_numpy_to_rounding(dtype: np.dtype[Any]) -> None:
    with portability.use_forward_slashes_for_cmake():
        r = portability.compare("gtfn_cpu", dtype, CFG)
    assert r["max_change_from_start_k"] > 1e-4
    assert r["max_diff_spacings"] <= 2.0, r  # a C++ compiler may contract a multiply-add
