# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Precision variants and the time loop that all three cases share.

A state is a float64 array of shape (fields, cases, ny, nx): one or more prognostic fields, many random
initial conditions side by side, a doubly periodic grid. Every time integrator is written in increment
form, q[n+1] = q[n] + dq, so that the one place where a small change meets a large stored value is a
single addition. Where that addition happens, and in which precision, is what the variants change.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

F32: np.dtype[Any] = np.dtype(np.float32)
F64: np.dtype[Any] = np.dtype(np.float64)

Operator = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Variant:
    """How the state is stored and in which precision the step is computed.

    storage: dtype of the prognostic state that persists from step to step.
    compute: dtype of the tendencies, the stage values of the integrator and the increment dq.
    perturbation: store q - q_ref instead of q; q_ref is a constant reference state (288 K, 1000 m).
    compensated: Kahan summation of the increments into the stored state, with a compensation array
        of the storage dtype that carries what each addition rounded away.
    """

    name: str
    description: str
    storage: np.dtype[Any]
    compute: np.dtype[Any]
    perturbation: bool = False
    compensated: bool = False


VARIANTS: dict[str, Variant] = {
    v.name: v
    for v in (
        Variant("f64", "all float64 (reference)", F64, F64),
        Variant("f32", "all float32", F32, F32),
        Variant("f32-state-f64-step", "float32 state; tendencies, stages and update in float64", F32, F64),
        Variant("f64-state-f32-tend", "float64 state; tendencies and stages in float32", F64, F32),
        Variant("f32-kahan", "float32 state, compensated (Kahan) update in float32", F32, F32, compensated=True),
        Variant("f32-perturbation", "float32 perturbation from a constant reference state", F32, F32, True),
    )
}


# Each integrator returns dq for q[n+1] = q[n] + dq, computed entirely in the dtype of q.
# For a linear operator L each is the polynomial P(dt L) whose coefficients are listed in POLYNOMIAL.


def euler(op: Operator, q: np.ndarray, dt: Any) -> np.ndarray:
    return np.asarray(dt * op(q))


def ssp_rk3(op: Operator, q: np.ndarray, dt: Any) -> np.ndarray:
    """Three-stage, third-order strong-stability-preserving Runge-Kutta (Shu and Osher), increment form."""
    k1 = op(q)
    k2 = op(q + dt * k1)
    k3 = op(q + (dt / 4) * (k1 + k2))
    return np.asarray((dt / 6) * (k1 + k2 + 4 * k3))


def rk4(op: Operator, q: np.ndarray, dt: Any) -> np.ndarray:
    """Classical fourth-order Runge-Kutta, increment form."""
    k1 = op(q)
    k2 = op(q + (dt / 2) * k1)
    k3 = op(q + (dt / 2) * k2)
    k4 = op(q + dt * k3)
    return np.asarray((dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4))


METHODS = {"euler": euler, "ssp_rk3": ssp_rk3, "rk4": rk4}
POLYNOMIAL = {
    "euler": (1.0, 1.0),
    "ssp_rk3": (1.0, 1.0, 1 / 2, 1 / 6),
    "rk4": (1.0, 1.0, 1 / 2, 1 / 6, 1 / 24),
}


@dataclass
class Run:
    states: dict[int, np.ndarray]  # step -> state in float64, background added back
    lost_share: float | None  # share of nonzero increments that left the stored value unchanged
    seconds: float
    lost: int = 0  # number of such increments
    nonzero: int = 0  # number of nonzero increments


def integrate(
    operator: Callable[[np.dtype[Any]], Operator],
    method: str,
    background: np.ndarray,
    perturbation: np.ndarray,
    dt: float,
    nsteps: int,
    variant: Variant,
    save_at: Iterable[int],
) -> Run:
    """Run one variant from q0 = background + perturbation and return the states at the steps in save_at.

    background: shape (fields, 1, 1, 1), a constant state that the operator maps to zero.
    perturbation: shape (fields, cases, ny, nx), float64.
    operator(dtype) returns the tendency function with all its coefficients in that dtype.
    """
    save_at = set(save_at)
    step = METHODS[method]
    if variant.perturbation:
        base = background
        stored = perturbation.astype(variant.storage)
    else:
        base = np.zeros_like(background)
        stored = (background + perturbation).astype(variant.storage)
    comp = np.zeros_like(stored) if variant.compensated else None
    op = operator(variant.compute)
    dt_c = variant.compute.type(dt)
    add = np.result_type(variant.storage, variant.compute)
    lost = nonzero = 0
    states: dict[int, np.ndarray] = {}
    if 0 in save_at:
        states[0] = stored.astype(F64) + base
    start = time.perf_counter()
    for n in range(1, nsteps + 1):
        dq = step(op, stored.astype(variant.compute, copy=False), dt_c)
        if comp is not None:
            y = dq.astype(variant.storage, copy=False) - comp
            new = stored + y
            comp = (new - stored) - y
        else:
            new = (stored.astype(add, copy=False) + dq.astype(add, copy=False)).astype(variant.storage, copy=False)
            moved = dq != 0
            nonzero += int(np.count_nonzero(moved))
            lost += int(np.count_nonzero(moved & (new == stored)))
        stored = new
        if n in save_at:
            states[n] = stored.astype(F64) + base
    seconds = time.perf_counter() - start
    return Run(states, None if comp is not None else lost / max(nonzero, 1), seconds, lost, nonzero)
