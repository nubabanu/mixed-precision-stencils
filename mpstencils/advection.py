# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Case 1: a smooth tracer bump carried by a constant wind around a doubly periodic unit square.

Finite volumes: the state is the cell average. Face values come from the third-order upwind-biased
reconstruction, written as a fourth-order centred value minus an upwind correction (the form used for
any wind sign):

    q_face = (7 (q[i] + q[i+1]) - (q[i-1] + q[i+2])) / 12  -  sign(u) (3 (q[i+1] - q[i]) - (q[i+2] - q[i-1])) / 12

The flux u * q_face enters a divergence, so the total of q changes only by rounding. Time stepping is
three-stage SSP Runge-Kutta. Space and time are third order together at a fixed Courant number.

The exact solution is the initial bump moved by u t; its cell averages are integrated with five-point
Gauss-Legendre per direction (the bump is a product of one-dimensional factors).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .engine import F64, VARIANTS, Operator, integrate
from .reference import discrete_exact

GAUSS_X, GAUSS_W = np.polynomial.legendre.leggauss(5)


def operator(dtype: np.dtype[Any], u: np.ndarray, v: np.ndarray, dx: float) -> Operator:
    """u, v: wind per initial condition, shape (cases, 1, 1)."""
    uc, vc = u.astype(dtype), v.astype(dtype)
    su, sv = np.abs(uc), np.abs(vc)
    inv_dx = dtype.type(1 / dx)

    def flux(q: np.ndarray, vel: np.ndarray, speed: np.ndarray, axis: int) -> np.ndarray:
        qp1, qm1, qp2 = np.roll(q, -1, axis), np.roll(q, 1, axis), np.roll(q, -2, axis)
        return np.asarray(vel * (7 * (q + qp1) - (qm1 + qp2)) / 12 - speed * (3 * (qp1 - q) - (qp2 - qm1)) / 12)

    def op(q: np.ndarray) -> np.ndarray:
        fx = flux(q, uc, su, -1)  # through the east face of each cell
        fy = flux(q, vc, sv, -2)  # through the north face
        return np.asarray(-inv_dx * ((fx - np.roll(fx, 1, -1)) + (fy - np.roll(fy, 1, -2))))

    return op


def bump_1d_average(centre: np.ndarray, kappa: np.ndarray, n: int) -> np.ndarray:
    """Cell averages of exp(kappa (cos(2 pi (x - centre)) - 1)) on n cells of [0, 1); shape (cases, n)."""
    dx = 1 / n
    left = np.arange(n) * dx
    pts = left[:, None] + dx * (GAUSS_X + 1) / 2  # (n, 5)
    vals = np.exp(kappa[:, None, None] * (np.cos(2 * np.pi * (pts[None] - centre[:, None, None])) - 1))
    return np.asarray((vals * GAUSS_W).sum(axis=-1) / 2)


def bump_average(x0: np.ndarray, y0: np.ndarray, kappa: np.ndarray, n: int) -> np.ndarray:
    """Cell averages of the separable bump, shape (1, cases, n, n) with y along axis -2."""
    return np.asarray((bump_1d_average(y0, kappa, n)[:, :, None] * bump_1d_average(x0, kappa, n)[:, None, :])[None])


def setup(cfg: dict[str, Any]) -> dict[str, Any]:
    n = cfg["n"]
    dx = 1 / n
    rng = np.random.default_rng(cfg["seed"])
    cases = cfg["cases"]
    x0, y0 = rng.uniform(0, 1, cases), rng.uniform(0, 1, cases)
    kappa = rng.uniform(cfg["kappa"][0], cfg["kappa"][1], cases)
    angle = rng.uniform(0, 2 * np.pi, cases)
    u = (cfg["speed"] * np.cos(angle))[:, None, None]
    v = (cfg["speed"] * np.sin(angle))[:, None, None]
    dt = cfg["courant"] * dx / cfg["speed"]
    a, b = cfg.get("subset", (0, cases))  # a slice of the cases; all are drawn first
    x0, y0, kappa, u, v = x0[a:b], y0[a:b], kappa[a:b], u[a:b], v[a:b]
    return {
        "dx": dx,
        "dt": dt,
        "wind": (u, v),
        "bump": (x0, y0, kappa),
        "background": np.full((1, 1, 1, 1), cfg["background"]),
        "perturbation": cfg["amplitude"] * bump_average(x0, y0, kappa, n),
    }


def rms(a: np.ndarray) -> np.ndarray:
    return np.asarray(np.sqrt((a**2).mean(axis=(0, -2, -1))))


def evaluate(cfg: dict[str, Any], variant_name: str) -> dict[str, Any]:
    s = setup(cfg)
    u, v = s["wind"]
    x0, y0, kappa = s["bump"]
    steps_per_time = round(1 / s["dt"])
    steps = sorted({0} | {round(t * steps_per_time) for t in cfg["save_times"]})
    variant = VARIANTS[variant_name]
    run = integrate(
        lambda dtype: operator(dtype, u, v, s["dx"]),
        "ssp_rk3",
        s["background"],
        s["perturbation"],
        s["dt"],
        steps[-1],
        variant,
        steps,
    )
    exact = discrete_exact(operator(F64, u, v, s["dx"]), "ssp_rk3", s["dt"], s["perturbation"], steps)
    bg, amp = cfg["background"], cfg["amplitude"]
    bump_mass = s["perturbation"].sum(axis=(0, -2, -1))
    mass0 = (run.states[0] - bg).sum(axis=(0, -2, -1))
    out: dict[str, Any] = {"variant": variant_name, "seconds": run.seconds, "lost_share": run.lost_share}
    out |= {"lost": run.lost, "nonzero": run.nonzero, "cases": s["perturbation"].shape[1], "steps": {}}
    for n in steps:
        t = n * s["dt"]
        pde = amp * bump_average((x0 + u[:, 0, 0] * t) % 1, (y0 + v[:, 0, 0] * t) % 1, kappa, cfg["n"])
        out["steps"][str(n)] = {
            "time": t,
            "error_vs_exact_scheme": (rms(run.states[n] - (bg + exact[n])) / amp).tolist(),
            "error_vs_pde": (rms(run.states[n] - (bg + pde)) / amp).tolist(),
            "discretisation_error": (rms(exact[n] - pde) / amp).tolist(),
            "mass_drift": (((run.states[n] - bg).sum(axis=(0, -2, -1)) - mass0) / bump_mass).tolist(),
        }
    return out
