# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The float64 schemes: order of convergence against exact solutions, and what they conserve."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from mpstencils import advection, diffusion, shallow_water, verify
from mpstencils.engine import F64, METHODS, POLYNOMIAL, VARIANTS, Operator, integrate
from mpstencils.reference import discrete_exact


def test_advection_converges_at_third_order() -> None:
    r = verify.advection_convergence(grids=(32, 64, 128), t_end=0.25)
    assert r["order"][-1] == pytest.approx(3.0, abs=0.15), r


def test_diffusion_converges_at_second_order() -> None:
    r = verify.diffusion_convergence(grids=(16, 32, 64), t_end=0.1)
    assert r["order"][-1] == pytest.approx(2.0, abs=0.1), r


def test_shallow_water_converges_at_second_order() -> None:
    r = verify.shallow_water_convergence(grids=(16, 32, 64), t_end=1.0e4)
    assert r["order"][-1] == pytest.approx(2.0, abs=0.15), r


@pytest.mark.parametrize("method", ["euler", "ssp_rk3", "rk4"])
def test_increment_form_is_the_stability_polynomial(method: str) -> None:
    """For a linear operator one step is P(dt L) q, with the coefficients the reference uses."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 3)) * 0.3
    q = rng.normal(size=(3, 1, 1, 1))

    def op(x: np.ndarray) -> np.ndarray:
        return np.asarray(np.einsum("ij,j...->i...", a, x))

    dt = 0.7
    got = q + METHODS[method](op, q, dt)
    z, term, want = dt * a, np.eye(3), np.zeros((3, 3))
    for m, c in enumerate(POLYNOMIAL[method]):
        if m:
            term = term @ z
        want += c * term
    np.testing.assert_allclose(got[:, 0, 0, 0], want @ q[:, 0, 0, 0], rtol=1e-14, atol=1e-14)


def test_ssp_rk3_increment_form_matches_shu_osher_form() -> None:
    rng = np.random.default_rng(1)
    q = rng.normal(size=(1, 2, 16, 16))
    u, v = np.array([[[0.8]], [[-0.3]]]), np.array([[[0.6]], [[0.9]]])
    op = advection.operator(F64, u, v, 1 / 16)
    dt = 0.02
    q1 = q + dt * op(q)
    q2 = 0.75 * q + 0.25 * (q1 + dt * op(q1))
    shu_osher = q / 3 + 2 / 3 * (q2 + dt * op(q2))
    np.testing.assert_allclose(q + METHODS["ssp_rk3"](op, q, dt), shu_osher, rtol=0, atol=1e-15)


CaseTuple = tuple[Callable[[np.dtype[Any]], Operator], str, dict[str, Any]]


def _small_cases() -> dict[str, CaseTuple]:
    a = {"n": 32, "cases": 3, "kappa": [3.0, 6.0], "speed": 1.0, "courant": 0.4, "background": 288.0,
         "amplitude": 1.0, "seed": 4}  # fmt: skip
    d = {"n": 32, "r": 0.1, "cases": 3, "modes": 6, "kmax": 3, "amplitude_k": 0.01, "background_k": 288.0,
         "seed": 4}  # fmt: skip
    w = {"n": 32, "length_m": 2.0e6, "depth_m": 1000.0, "coriolis": 1e-4, "courant": 0.4, "cases": 3,
         "modes": 6, "kmax": 3, "eta_rms_m": 0.1, "seed": 4}  # fmt: skip
    sa, sd, sw = advection.setup(a), diffusion.setup(d), shallow_water.setup(w)
    u, v = sa["wind"]
    return {
        "advection": (lambda t: advection.operator(t, u, v, sa["dx"]), "ssp_rk3", sa),
        "diffusion": (lambda t: diffusion.operator(t, sd["nu"], sd["dx"]), "euler", sd),
        "shallow_water": (lambda t: shallow_water.operator(t, 1000.0, 1e-4, sw["dx"]), "rk4", sw),
    }


@pytest.mark.parametrize("case", ["advection", "diffusion", "shallow_water"])
def test_operators_map_a_constant_state_to_zero(case: str) -> None:
    """The perturbation form and the discrete reference both rely on this."""
    op_factory, _, s = _small_cases()[case]
    const = np.broadcast_to(s["background"], s["perturbation"].shape).copy()
    const[0] += 3.0
    assert np.abs(op_factory(F64)(const)).max() < 1e-9


@pytest.mark.parametrize("case", ["advection", "diffusion", "shallow_water"])
def test_float64_run_matches_the_exact_discrete_solution(case: str) -> None:
    op_factory, method, s = _small_cases()[case]
    run = integrate(op_factory, method, s["background"], s["perturbation"], s["dt"], 200, VARIANTS["f64"], [200])
    ref = discrete_exact(op_factory(F64), method, s["dt"], s["perturbation"], [200])[200]
    scale = np.abs(s["perturbation"]).max()
    assert np.abs(run.states[200] - s["background"] - ref).max() / scale < 1e-9


def test_conservation_in_float64() -> None:
    c = verify.conservation()
    assert c["advection_total_relative_change"] < 1e-13
    assert c["diffusion_total_relative_change"] < 1e-13
    assert c["shallow_water_mean_depth_change_m"] < 1e-11
    assert c["shallow_water_operator_work_relative"] < 1e-13
