# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Case 3: linear shallow-water gravity waves on a doubly periodic f-plane.

    dh/dt = -H (du/dx + dv/dy),   du/dt = -g dh/dx + f v,   dv/dt = -g dh/dy - f u

on an Arakawa C grid: h at cell centres, u on east faces, v on north faces. The Coriolis term uses the
four-point average of the other velocity, which does no work, and the pressure gradient and the
divergence are adjoint, so the semi-discrete scheme conserves the total of h exactly and the energy
E = mean(g eta**2 + H (u**2 + v**2)) / 2, eta = h - H, exactly. Time stepping is classical RK4, which
damps E very slightly; that damping is computed from the exact discrete solution and reported apart.

The state stores the total depth h = H + eta. With H = 1000 m, float32 numbers near h are 6.1e-5 m
apart. The perturbation variant stores eta instead.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import expm

from .engine import F64, VARIANTS, Operator, integrate
from .reference import discrete_exact

G = 9.81


def operator(dtype: np.dtype[Any], depth: float, coriolis: float, dx: float) -> Operator:
    neg_h_dx = dtype.type(-depth / dx)
    neg_g_dx = dtype.type(-G / dx)
    f = dtype.type(coriolis)

    def op(q: np.ndarray) -> np.ndarray:
        h, u, v = q[0], q[1], q[2]
        dh = neg_h_dx * ((u - np.roll(u, 1, -1)) + (v - np.roll(v, 1, -2)))
        v_east = np.roll(v, -1, -1)
        vbar = 0.25 * ((v + v_east) + (np.roll(v, 1, -2) + np.roll(v_east, 1, -2)))  # v at u points
        u_west = np.roll(u, 1, -1)
        ubar = 0.25 * ((u + u_west) + (np.roll(u, -1, -2) + np.roll(u_west, -1, -2)))  # u at v points
        du = neg_g_dx * (np.roll(h, -1, -1) - h) + f * vbar
        dv = neg_g_dx * (np.roll(h, -1, -2) - h) - f * ubar
        return np.stack([dh, du, dv])

    return op


def energy(q: np.ndarray, depth: float) -> np.ndarray:
    """Mean energy per unit area / density of a perturbation state (eta, u, v), one value per case."""
    return np.asarray(0.5 * (G * q[0] ** 2 + depth * (q[1] ** 2 + q[2] ** 2)).mean(axis=(-2, -1)))


def pde_exact(pert0: np.ndarray, t: float, depth: float, coriolis: float, length: float) -> np.ndarray:
    """Exact solution of the continuous equations from the grid state pert0, sampled where the grid stores
    each field (h at centres, u on east faces, v on north faces). Valid because pert0 holds only modes the
    grid resolves; each Fourier mode evolves by the matrix exponential of the continuous symbol."""
    n = pert0.shape[-1]
    dx = length / n
    m = np.fft.fftfreq(n, d=1 / n)
    kx = np.broadcast_to(2 * np.pi * m[None, :] / length, (n, n))
    ky = np.broadcast_to(2 * np.pi * m[:, None] / length, (n, n))
    sym = np.zeros((n, n, 3, 3), dtype=complex)
    sym[..., 0, 1], sym[..., 0, 2] = -1j * depth * kx, -1j * depth * ky
    sym[..., 1, 0], sym[..., 1, 2] = -1j * G * kx, coriolis
    sym[..., 2, 0], sym[..., 2, 1] = -1j * G * ky, -coriolis
    shift = np.stack([np.ones((n, n)), np.exp(1j * kx * dx / 2), np.exp(1j * ky * dx / 2)], axis=-1)
    qhat = np.moveaxis(np.fft.fft2(pert0), 0, -1) / shift  # values at the cell centres
    evolved = np.einsum("yxij,byxj->byxi", expm(t * sym), qhat) * shift
    return np.asarray(np.fft.ifft2(np.moveaxis(evolved, -1, 0)).real)


def setup(cfg: dict[str, Any]) -> dict[str, Any]:
    n, length = cfg["n"], cfg["length_m"]
    dx = length / n
    c = np.sqrt(G * cfg["depth_m"])
    dt = cfg["courant"] * dx / c
    rng = np.random.default_rng(cfg["seed"])
    cases, modes, kmax = cfg["cases"], cfg["modes"], cfg["kmax"]
    k = rng.integers(-kmax, kmax + 1, size=(cases, modes, 2))
    zero = (k == 0).all(axis=-1)
    while zero.any():
        k[zero] = rng.integers(-kmax, kmax + 1, size=(int(zero.sum()), 2))
        zero = (k == 0).all(axis=-1)
    amp = rng.normal(size=(cases, modes))
    phase = rng.uniform(0, 2 * np.pi, size=(cases, modes))
    x = (np.arange(n) + 0.5) * dx
    xx, yy = np.meshgrid(x, x)
    arg = 2 * np.pi * (k[..., 0, None, None] * xx + k[..., 1, None, None] * yy) / length + phase[..., None, None]
    eta = (amp[..., None, None] * np.cos(arg)).sum(axis=1)
    eta *= cfg["eta_rms_m"] / np.sqrt((eta**2).mean(axis=(-2, -1), keepdims=True))
    pert = np.stack([eta, np.zeros_like(eta), np.zeros_like(eta)])
    background = np.array([cfg["depth_m"], 0.0, 0.0]).reshape(3, 1, 1, 1)
    a, b = cfg.get("subset", (0, cases))  # a slice of the cases; all are drawn first
    return {"dx": dx, "dt": dt, "background": background, "perturbation": pert[:, a:b]}


def evaluate(cfg: dict[str, Any], variant_name: str) -> dict[str, Any]:
    s = setup(cfg)
    depth, f = cfg["depth_m"], cfg["coriolis"]
    steps = sorted(set(cfg["save_at"]) | {0, cfg["steps"]})
    variant = VARIANTS[variant_name]
    run = integrate(
        lambda dtype: operator(dtype, depth, f, s["dx"]),
        "rk4",
        s["background"],
        s["perturbation"],
        s["dt"],
        cfg["steps"],
        variant,
        steps,
    )
    exact = discrete_exact(operator(F64, depth, f, s["dx"]), "rk4", s["dt"], s["perturbation"], steps)
    e_exact0 = energy(exact[0], depth)
    pert0 = run.states[0] - s["background"]
    e0, mean_depth0 = energy(pert0, depth), run.states[0][0].mean(axis=(-2, -1))
    out: dict[str, Any] = {"variant": variant_name, "seconds": run.seconds, "lost_share": run.lost_share}
    out |= {"lost": run.lost, "nonzero": run.nonzero, "cases": s["perturbation"].shape[1], "steps": {}}
    for n in steps:
        pert = run.states[n] - s["background"]
        e = energy(pert, depth)
        e_exact = energy(exact[n], depth)
        out["steps"][str(n)] = {
            "time_s": n * s["dt"],
            "mean_depth_drift_m": (run.states[n][0].mean(axis=(-2, -1)) - mean_depth0).tolist(),
            "energy_drift": ((e - e0) / e0).tolist(),
            "energy_drift_beyond_scheme": ((e - e_exact) / e_exact0).tolist(),
            "scheme_energy_drift": ((e_exact - e_exact0) / e_exact0).tolist(),
            "error_energy_norm": np.sqrt(energy(pert - exact[n], depth) / e_exact0).tolist(),
            "discretisation_error_energy_norm": np.sqrt(
                energy(exact[n] - pde_exact(s["perturbation"], n * s["dt"], depth, f, cfg["length_m"]), depth)
                / e_exact0
            ).tolist(),
        }
    return out
