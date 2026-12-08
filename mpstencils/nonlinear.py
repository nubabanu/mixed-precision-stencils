# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""One nonlinear product flux on a small doubly periodic grid.

The linear cases apply an operator that maps a constant state to zero, so a perturbation can be
stored and advanced on its own. A face product does not: the flux of (reference + anomaly) is not
the flux of the anomaly. The perturbation variant therefore adds the reference state before the
product.

There is no Fourier symbol for this operator. The reference trajectory is manufactured on the grid
from dyadic values, and each forward-Euler step is given the float64 residual of this same flux as
a source, so those states are a discrete solution of the forced scheme. Stored-state error is the
difference from that trajectory. This module does not run the three linear cases.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .engine import F64, VARIANTS, Operator, Variant, integrate

ROOT = Path(__file__).resolve().parents[1]
RESULT_NAME = "nonlinear_flux.json"
FIELDS = ("h", "u", "v")

# Acceptance checks for the trajectory, not the stored-state errors the result file reports.
# 1e-8 sits above float64 round-off for this grid and below the float32 spacing at the reference
# value. 1e-2 only rejects a product that was evaluated without its reference state.
_ON_TRAJECTORY = 1e-8
_REFERENCE_GAP = 1e-2


def flux_config(path: Path | None = None) -> dict[str, Any]:
    file = path or ROOT / "configs" / "full.json"
    loaded: dict[str, Any] = json.loads(file.read_text(encoding="utf-8"))
    cfg: dict[str, Any] = loaded["nonlinear_flux"]
    if int(cfg["scale_steps"]) <= int(cfg["steps"]):
        raise ValueError("scale_steps must exceed steps so the manufactured amplitude stays positive")
    return cfg


def _patterns(n: int) -> np.ndarray:
    """Zero-mean patterns built from dyadic rationals, so the trajectory does not use libm."""
    col_idx = np.arange(n, dtype=np.float64)
    row_idx = col_idx[:, None]
    h = (col_idx[None, :] - row_idx) / n
    u = np.broadcast_to(((2.0 * col_idx - n) / n)[None, :], (n, n)).copy()
    v = np.broadcast_to((2.0 * row_idx - n) / n, (n, n)).copy()
    return np.asarray(np.stack([field - field.mean() for field in (h, u, v)]))


def _reference(cfg: dict[str, Any]) -> np.ndarray:
    ref = np.zeros((3, 1, 1, 1), dtype=np.float64)
    ref[0, 0, 0, 0] = float(cfg["reference_h"])
    return np.asarray(ref)


def _state(step: int, cfg: dict[str, Any], pattern: np.ndarray, reference: np.ndarray) -> np.ndarray:
    # scale_steps is a power of two in the published config, so this scale is a dyadic rational.
    scale = 1.0 - step / float(cfg["scale_steps"])
    anomaly = (float(cfg["amplitude"]) * scale) * pattern
    return np.asarray(anomaly[:, None, :, :] + reference)


def _face_product(a: np.ndarray, b: np.ndarray, axis: int, half: Any) -> np.ndarray:
    return np.asarray((half * (a + np.roll(a, -1, axis))) * (half * (b + np.roll(b, -1, axis))))


def _divergence(east: np.ndarray, north: np.ndarray, inv_dx: Any) -> np.ndarray:
    ddx = (east - np.roll(east, 1, axis=-1)) * inv_dx
    ddy = (north - np.roll(north, 1, axis=-2)) * inv_dx
    return np.asarray(ddx + ddy)


def spatial_tendency(
    dtype: np.dtype[Any],
    dx: float,
    reference: np.ndarray,
    *,
    inside_flux: bool,
) -> Operator:
    """Divergence of the face products h*u, h*v, u*u, u*v, v*u and v*v.

    inside_flux adds the constant reference before those products. Leaving it out advances a
    different flux, which is why the linear perturbation form does not transfer unchanged.
    """
    inv_dx = dtype.type(1.0 / dx)
    half = dtype.type(0.5)
    ref = reference.astype(dtype, copy=False)

    def op(q: np.ndarray) -> np.ndarray:
        state = q.astype(dtype, copy=False)
        if inside_flux:
            state = state + ref
        h, u, v = state[0], state[1], state[2]
        dh = -_divergence(_face_product(h, u, -1, half), _face_product(h, v, -2, half), inv_dx)
        du = -_divergence(_face_product(u, u, -1, half), _face_product(u, v, -2, half), inv_dx)
        dv = -_divergence(_face_product(v, u, -1, half), _face_product(v, v, -2, half), inv_dx)
        return np.asarray(np.stack([dh, du, dv]))

    return op


def _sources(states: list[np.ndarray], cfg: dict[str, Any], reference: np.ndarray) -> list[np.ndarray]:
    op = spatial_tendency(F64, float(cfg["dx"]), reference, inside_flux=False)
    dt = float(cfg["dt"])
    return [(states[i + 1] - states[i]) / dt - op(states[i]) for i in range(int(cfg["steps"]))]


def _forced(
    dtype: np.dtype[Any],
    cfg: dict[str, Any],
    reference: np.ndarray,
    sources: list[np.ndarray],
    *,
    inside_flux: bool,
) -> Operator:
    # One counter per integrate() call: forward Euler evaluates the flux once per step.
    spatial = spatial_tendency(dtype, float(cfg["dx"]), reference, inside_flux=inside_flux)
    index = 0

    def op(q: np.ndarray) -> np.ndarray:
        nonlocal index
        if index >= len(sources):
            raise RuntimeError("product flux evaluated more times than the manufactured steps")
        source = sources[index].astype(dtype, copy=False)
        index += 1
        return np.asarray(spatial(q) + source)

    return op


def _rms(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(error))))


def _row(error: np.ndarray, lost_share: float | None) -> dict[str, Any]:
    return {
        "storage_error_rms": _rms(error),
        "storage_error_max": float(np.max(np.abs(error))),
        "storage_error_rms_by_field": {name: _rms(error[i]) for i, name in enumerate(FIELDS)},
        "lost_share": lost_share,
    }


def _run_variant(
    variant: Variant,
    cfg: dict[str, Any],
    reference: np.ndarray,
    anomaly: np.ndarray,
    states: list[np.ndarray],
    sources: list[np.ndarray],
) -> dict[str, Any]:
    nsteps = int(cfg["steps"])
    dt = float(cfg["dt"])

    def factory(dtype: np.dtype[Any]) -> Operator:
        return _forced(dtype, cfg, reference, sources, inside_flux=variant.perturbation)

    run = integrate(factory, "euler", reference, anomaly, dt, nsteps, variant, [nsteps])
    row = _row(run.states[nsteps] - states[nsteps], run.lost_share)
    row["description"] = variant.description
    return row


def measure(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Stored-state error of every variant against the manufactured product-flux trajectory."""
    cfg = flux_config() if cfg is None else cfg
    pattern = _patterns(int(cfg["n"]))
    reference = _reference(cfg)
    nsteps = int(cfg["steps"])
    states = [_state(step, cfg, pattern, reference) for step in range(nsteps + 1)]
    sources = _sources(states, cfg, reference)
    dt = float(cfg["dt"])
    full = spatial_tendency(F64, float(cfg["dx"]), reference, inside_flux=False)
    with_reference = spatial_tendency(F64, float(cfg["dx"]), reference, inside_flux=True)
    anomaly = states[0] - reference
    full_tend = full(states[0])
    one_step = states[0] + dt * (full_tend + sources[0])
    return {
        "flux": "finite-volume face products h*u, h*v, u*u, u*v, v*u, v*v on a periodic grid",
        "reference_trajectory": (
            "manufactured dyadic states; the source at each step is the float64 residual of this flux"
        ),
        "grid_n": int(cfg["n"]),
        "nx": int(cfg["n"]),
        "ny": int(cfg["n"]),
        "periodic": True,
        "steps": nsteps,
        "dt": dt,
        "dx": float(cfg["dx"]),
        "reference_h": float(cfg["reference_h"]),
        "amplitude": float(cfg["amplitude"]),
        "scale_steps": int(cfg["scale_steps"]),
        "method": "euler",
        "reference_inside_flux": True,
        "perturbation_flux_matches_full_rms": _rms(with_reference(anomaly) - full_tend),
        "reference_omitted_tendency_rms": _rms(full(anomaly) - full_tend),
        "one_step_float64_rms": _rms(one_step - states[1]),
        "variants": {
            name: _run_variant(variant, cfg, reference, anomaly, states, sources) for name, variant in VARIANTS.items()
        },
        "numpy": np.__version__,
    }


def measurement_ok(result: dict[str, Any]) -> bool:
    errors = [row["storage_error_rms"] for row in result["variants"].values()]
    return bool(
        all(np.isfinite(error) for error in errors)
        and result["variants"]["f64"]["storage_error_rms"] < _ON_TRAJECTORY
        and result["one_step_float64_rms"] < _ON_TRAJECTORY
        and result["perturbation_flux_matches_full_rms"] < _ON_TRAJECTORY
        and result["reference_omitted_tendency_rms"] > _REFERENCE_GAP
    )


def write_result(result: dict[str, Any], path: Path | None = None) -> Path:
    out = path or ROOT / "results" / RESULT_NAME
    out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return out


def main() -> None:
    result = measure()
    if not measurement_ok(result):
        print("nonlinear flux measurement failed; result file not written", file=sys.stderr)
        sys.exit(1)
    print(write_result(result))


if __name__ == "__main__":
    main()
