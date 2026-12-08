# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Check the float64 schemes before any precision is compared: order of convergence and conservation.

    python -m mpstencils.verify            # writes results/verification.json

Convergence: each scheme against the exact solution of its equation, grid and time step refined
together at a fixed Courant (or diffusion) number. The observed order between two grids is
log2(error on the coarse grid / error on the fine grid); theory says 3 for the advection scheme
(third-order space, third-order time), 2 for diffusion (second-order space, first-order time with
dt ~ dx**2) and 2 for shallow water (second-order C grid, fourth-order time).

Conservation: what the schemes conserve in exact arithmetic, measured in float64.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import advection, diffusion, shallow_water
from .engine import F64, VARIANTS, integrate


def _advection_factory(u: np.ndarray, v: np.ndarray, dx: float) -> Any:
    return lambda dtype: advection.operator(dtype, u, v, dx)


def _diffusion_factory(dx: float) -> Any:
    return lambda dtype: diffusion.operator(dtype, 1.0, dx)


def _sw_factory(dx: float, depth: float, coriolis: float) -> Any:
    return lambda dtype: shallow_water.operator(dtype, depth, coriolis, dx)


ROOT = Path(__file__).resolve().parents[1]


def orders(errors: list[float]) -> list[float | None]:
    return [None] + [float(np.log2(a / b)) for a, b in itertools.pairwise(errors)]


def advection_convergence(grids: Sequence[int] = (16, 32, 64, 128, 256), t_end: float = 0.5) -> dict[str, Any]:
    """One bump, wind at 30 degrees, to t_end at Courant number 0.4 (dt adjusted to land on t_end)."""
    x0, y0, kappa = np.array([0.3]), np.array([0.6]), np.array([2.0])
    u = np.array([np.cos(np.pi / 6)])[:, None, None]
    v = np.array([np.sin(np.pi / 6)])[:, None, None]
    errors = []
    for n in grids:
        dx = 1 / n
        steps = int(np.ceil(t_end / (0.4 * dx)))
        dt = t_end / steps
        q0 = advection.bump_average(x0, y0, kappa, n)
        run = integrate(
            _advection_factory(u, v, dx),
            "ssp_rk3",
            np.zeros((1, 1, 1, 1)),
            q0,
            dt,
            steps,
            VARIANTS["f64"],
            [steps],
        )
        exact = advection.bump_average((x0 + u[:, 0, 0] * t_end) % 1, (y0 + v[:, 0, 0] * t_end) % 1, kappa, n)
        errors.append(float(np.sqrt(((run.states[steps] - exact) ** 2).mean())))
    return {"grids": list(grids), "t_end": t_end, "rms_error": errors, "order": orders(errors), "theory": 3}


def diffusion_convergence(
    grids: Sequence[int] = (16, 32, 64, 128), t_end: float = 0.25, r: float = 0.1
) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    k, amp, phase = diffusion.random_modes(rng, 1, 4, 3)
    errors = []
    for n in grids:
        dx = 2 * np.pi / n
        steps = int(np.ceil(t_end / (r * dx**2)))
        dt = t_end / steps
        x = np.arange(n) * dx
        xx, yy = np.meshgrid(x, x)
        q0 = diffusion.pde_exact(xx, yy, k, amp, phase, 1.0, 0.0, 1.0)[None]
        run = integrate(
            _diffusion_factory(dx),
            "euler",
            np.zeros((1, 1, 1, 1)),
            q0,
            dt,
            steps,
            VARIANTS["f64"],
            [steps],
        )
        exact = diffusion.pde_exact(xx, yy, k, amp, phase, 1.0, t_end, 1.0)[None]
        errors.append(float(np.sqrt(((run.states[steps] - exact) ** 2).mean())))
    return {"grids": list(grids), "t_end": t_end, "r": r, "rms_error": errors, "order": orders(errors), "theory": 2}


def shallow_water_convergence(grids: Sequence[int] = (16, 32, 64, 128), t_end: float = 2.0e4) -> dict[str, Any]:
    """Random gravity-wave field against the exact solution of the continuous equations, energy norm."""
    errors = []
    for n in grids:
        cfg = {
            "n": n, "length_m": 2.0e6, "depth_m": 1000.0, "coriolis": 1e-4, "courant": 0.4,
            "cases": 1, "modes": 4, "kmax": 2, "eta_rms_m": 1.0, "seed": 11,
        }  # fmt: skip
        s = shallow_water.setup(cfg)
        depth, coriolis, length = cfg["depth_m"], cfg["coriolis"], cfg["length_m"]
        step_dx = float(s["dx"])
        steps = int(np.ceil(t_end / s["dt"]))
        dt = t_end / steps
        run = integrate(
            _sw_factory(step_dx, depth, coriolis),
            "rk4",
            s["background"],
            s["perturbation"],
            dt,
            steps,
            VARIANTS["f64"],
            [steps],
        )
        exact = shallow_water.pde_exact(s["perturbation"], t_end, depth, coriolis, length)
        err = shallow_water.energy(run.states[steps] - s["background"] - exact, depth)
        e0 = shallow_water.energy(s["perturbation"], depth)
        errors.append(float(np.sqrt(err / e0)[0]))
    return {"grids": list(grids), "t_end_s": t_end, "energy_norm_error": errors, "order": orders(errors), "theory": 2}


def conservation() -> dict[str, float]:
    """Totals the schemes conserve in exact arithmetic, after long float64 runs."""
    out: dict[str, float] = {}
    a = {"n": 64, "cases": 8, "kappa": [3.0, 6.0], "speed": 1.0, "courant": 0.4, "background": 288.0,
         "amplitude": 1.0, "seed": 5}  # fmt: skip
    s = advection.setup(a)
    u, v = s["wind"]
    run = integrate(
        lambda dtype: advection.operator(dtype, u, v, s["dx"]),
        "ssp_rk3", s["background"], s["perturbation"], s["dt"], 1600, VARIANTS["f64"], [0, 1600],
    )  # fmt: skip
    total = [run.states[n].sum(axis=(0, -2, -1)) for n in (0, 1600)]
    out["advection_total_relative_change"] = float(np.max(np.abs(total[1] - total[0]) / total[0]))

    d = {"n": 64, "r": 0.1, "cases": 8, "modes": 6, "kmax": 3, "amplitude_k": 0.01, "background_k": 288.0,
         "seed": 5}  # fmt: skip
    s = diffusion.setup(d)
    run = integrate(
        lambda dtype: diffusion.operator(dtype, s["nu"], s["dx"]),
        "euler", s["background"], s["perturbation"], s["dt"], 1000, VARIANTS["f64"], [0, 1000],
    )  # fmt: skip
    total = [run.states[n].sum(axis=(0, -2, -1)) for n in (0, 1000)]
    out["diffusion_total_relative_change"] = float(np.max(np.abs(total[1] - total[0]) / total[0]))

    w = {"n": 64, "length_m": 2.0e6, "depth_m": 1000.0, "coriolis": 1e-4, "courant": 0.4, "cases": 8,
         "modes": 6, "kmax": 3, "eta_rms_m": 0.1, "seed": 5}  # fmt: skip
    s = shallow_water.setup(w)
    coriolis = w["coriolis"]
    op = shallow_water.operator(F64, w["depth_m"], coriolis, s["dx"])
    run = integrate(
        lambda dtype: shallow_water.operator(dtype, w["depth_m"], coriolis, s["dx"]),
        "rk4", s["background"], s["perturbation"], s["dt"], 2000, VARIANTS["f64"], [0, 2000],
    )  # fmt: skip
    depth = [run.states[n][0].mean(axis=(-2, -1)) for n in (0, 2000)]
    out["shallow_water_mean_depth_change_m"] = float(np.max(np.abs(depth[1] - depth[0])))
    # The spatial operator does no work: sum of g eta L_eta + H (u L_u + v L_v) is zero up to rounding.
    p = s["perturbation"] + np.random.default_rng(1).normal(size=s["perturbation"].shape) * [
        [[[0.1]]],
        [[[1]]],
        [[[1]]],
    ]
    lp = op(p)
    g, h = shallow_water.G, w["depth_m"]
    work = (g * p[0] * lp[0] + h * (p[1] * lp[1] + p[2] * lp[2])).sum(axis=(-2, -1))
    scale = (np.abs(g * p[0] * lp[0]) + h * (np.abs(p[1] * lp[1]) + np.abs(p[2] * lp[2]))).sum(axis=(-2, -1))
    out["shallow_water_operator_work_relative"] = float(np.max(np.abs(work) / scale))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args(argv)
    out = {
        "advection": advection_convergence(),
        "diffusion": diffusion_convergence(),
        "shallow_water": shallow_water_convergence(),
        "conservation_float64": conservation(),
    }
    path = Path(args.results) / "verification.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
