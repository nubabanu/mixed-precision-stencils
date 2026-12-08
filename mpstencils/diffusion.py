# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Case 2: horizontal diffusion of a small perturbation on a large background state.

T = 288 K + a smooth random perturbation of 0.01 K (RMS), on a doubly periodic square of side 2 pi.
The scheme is the usual explicit one: second-order fluxes F = (T[i+1] - T[i]) / dx through each face,
their divergence, forward Euler in time. With r = nu dt / dx**2 the update of one step is
T += r * (sum of the four face differences).

Why float32 breaks here: float32 numbers near 288 are 2**-15 = 3.05e-5 K apart, so an addition
T + dT that changes T by less than half of that (1.53e-5 K) returns T unchanged. The face differences
themselves are exact in float32 (two floats within a factor of two subtract exactly), so the tendency is
accurate; the information is lost at the one addition that writes it back into the state.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .engine import F32, F64, VARIANTS, Operator, integrate
from .reference import discrete_exact


def operator(dtype: np.dtype[Any], nu: float, dx: float) -> Operator:
    c = dtype.type(nu / dx**2)

    def op(q: np.ndarray) -> np.ndarray:
        fx = np.roll(q, -1, axis=-1) - q  # difference across the east face of each cell
        fy = np.roll(q, -1, axis=-2) - q  # ... and across the north face
        return np.asarray(c * ((fx - np.roll(fx, 1, axis=-1)) + (fy - np.roll(fy, 1, axis=-2))))

    return op


def random_modes(
    rng: np.random.Generator, cases: int, modes: int, kmax: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integer wavenumbers 1 <= max(|kx|, |ky|) <= kmax, random phases."""
    k = rng.integers(-kmax, kmax + 1, size=(cases, modes, 2))
    zero = (k == 0).all(axis=-1)
    while zero.any():  # no constant mode: the background is the mean
        k[zero] = rng.integers(-kmax, kmax + 1, size=(int(zero.sum()), 2))
        zero = (k == 0).all(axis=-1)
    amp = rng.normal(size=(cases, modes))
    phase = rng.uniform(0, 2 * np.pi, size=(cases, modes))
    return k, amp, phase


def pde_exact(
    x: np.ndarray,
    y: np.ndarray,
    k: np.ndarray,
    amp: np.ndarray,
    phase: np.ndarray,
    nu: float,
    t: float,
    rms_target: float,
) -> np.ndarray:
    """Exact solution of dT/dt = nu * laplacian(T) for the modes, scaled so that its RMS at t = 0 is `rms_target`."""

    def field(time: float) -> np.ndarray:
        kx = k[..., 0][:, :, None, None]
        ky = k[..., 1][:, :, None, None]
        decay = np.exp(-nu * (kx**2 + ky**2) * time)
        f = amp[:, :, None, None] * decay * np.cos(kx * x + ky * y + phase[:, :, None, None])
        return np.asarray(f.sum(axis=1))

    f0 = field(0.0)
    scale = rms_target / np.sqrt((f0**2).mean(axis=(-2, -1), keepdims=True))
    return np.asarray(scale * field(t))


def setup(cfg: dict[str, Any]) -> dict[str, Any]:
    n, r, nu = cfg["n"], cfg["r"], 1.0
    dx = 2 * np.pi / n
    dt = r * dx**2 / nu
    x = np.arange(n) * dx
    xx, yy = np.meshgrid(x, x)
    rng = np.random.default_rng(cfg["seed"])
    k, amp, phase = random_modes(rng, cfg["cases"], cfg["modes"], cfg["kmax"])
    a, b = cfg.get("subset", (0, cfg["cases"]))  # a slice of the cases; all are drawn first
    k, amp, phase = k[a:b], amp[a:b], phase[a:b]
    pert0 = pde_exact(xx, yy, k, amp, phase, nu, 0.0, cfg["amplitude_k"])[None]
    return {
        "dx": dx,
        "dt": dt,
        "nu": nu,
        "grid": (xx, yy),
        "modes": (k, amp, phase),
        "background": np.full((1, 1, 1, 1), cfg["background_k"]),
        "perturbation": pert0,
    }


def rms(a: np.ndarray) -> np.ndarray:
    return np.asarray(np.sqrt((a**2).mean(axis=(0, -2, -1))))


def evaluate(cfg: dict[str, Any], variant_name: str) -> dict[str, Any]:
    """Run one variant on all initial conditions; return per-case errors at every saved step."""
    s = setup(cfg)
    steps = sorted(set(cfg["save_at"]) | {0, cfg["steps"]})
    variant = VARIANTS[variant_name]
    run = integrate(
        lambda dtype: operator(dtype, s["nu"], s["dx"]),
        "euler",
        s["background"],
        s["perturbation"],
        s["dt"],
        cfg["steps"],
        variant,
        steps,
    )
    exact = discrete_exact(operator(F64, s["nu"], s["dx"]), "euler", s["dt"], s["perturbation"], steps)
    k, amp, phase = s["modes"]
    xx, yy = s["grid"]
    bg = cfg["background_k"]
    out: dict[str, Any] = {"variant": variant_name, "seconds": run.seconds, "lost_share": run.lost_share}
    out |= {"lost": run.lost, "nonzero": run.nonzero, "cases": s["perturbation"].shape[1], "steps": {}}
    for n in steps:
        size = rms(exact[n])
        err = rms(run.states[n] - (bg + exact[n]))
        pde = pde_exact(xx, yy, k, amp, phase, s["nu"], n * s["dt"], cfg["amplitude_k"])[None]
        out["steps"][str(n)] = {
            "time": n * s["dt"],
            "error_k": err.tolist(),
            "relative_error": (err / size).tolist(),
            "perturbation_rms_ratio": (rms(run.states[n] - bg) / size).tolist(),
            "discretisation_error_k": rms(exact[n] - pde).tolist(),
            "discretisation_relative": (rms(exact[n] - pde) / size).tolist(),
            "exact_perturbation_rms_k": size.tolist(),
        }
    return out


def first_step_increments(cfg: dict[str, Any]) -> dict[str, Any]:
    """Share of grid points whose first-step increment (float64) is below half the float32 spacing at T."""
    s = setup(cfg)
    q = s["background"] + s["perturbation"]
    dq = s["dt"] * operator(F64, s["nu"], s["dx"])(q)
    half = np.spacing(q.astype(F32)).astype(F64) / 2
    below = (np.abs(dq) < half).mean(axis=(0, -2, -1))
    return {
        "float32_spacing_at_background": float(np.spacing(np.float32(cfg["background_k"]))),
        "share_below_half_spacing": below.tolist(),
        "median_abs_increment_k": np.median(np.abs(dq), axis=(0, -2, -1)).tolist(),
    }


def flux_step(q: np.ndarray, r: float) -> np.ndarray:
    """One forward-Euler step written as face differences, the same order as ``operator``.

    Neighbouring values within a factor of two subtract exactly in floating point, so a small
    signal on a large background survives until it is added back onto the stored state.
    """
    rr = q.dtype.type(r)
    fx = np.roll(q, -1, axis=-1) - q
    fy = np.roll(q, -1, axis=-2) - q
    div = (fx - np.roll(fx, 1, axis=-1)) + (fy - np.roll(fy, 1, axis=-2))
    return np.asarray(q + rr * div)


def weighted_sum_step(q: np.ndarray, r: float) -> np.ndarray:
    """The same stencil as a weighted sum of the five temperatures.

    In exact arithmetic this is ``flux_step``. In float32 each product is a large temperature,
    so the small difference is rounded before the terms are added.
    """
    dt = q.dtype.type
    rr = dt(r)
    east = np.roll(q, -1, axis=-1)
    west = np.roll(q, 1, axis=-1)
    north = np.roll(q, -1, axis=-2)
    south = np.roll(q, 1, axis=-2)
    return np.asarray((dt(1) - dt(4) * rr) * q + rr * (east + west + north + south))
