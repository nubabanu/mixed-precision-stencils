# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Integer wavenumbers shared by the periodic cases."""

from __future__ import annotations

import numpy as np


def redraw_zero_wavenumbers(rng: np.random.Generator, wavenumbers: np.ndarray, kmax: int) -> np.ndarray:
    """Replace every mode whose wavevector is (0, 0).

    A constant mode is the background, not a wave. ``wavenumbers`` has shape (..., 2)
    and is updated in place.
    """
    zero = (wavenumbers == 0).all(axis=-1)
    while zero.any():
        wavenumbers[zero] = rng.integers(-kmax, kmax + 1, size=(int(zero.sum()), 2))
        zero = (wavenumbers == 0).all(axis=-1)
    return wavenumbers
