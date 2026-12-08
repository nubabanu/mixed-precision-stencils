# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Recompute the small nonlinear product flux and check it against the saved measurement."""

import json
from pathlib import Path

from mpstencils.nonlinear import measure, measurement_ok

ROOT = Path(__file__).resolve().parents[1]


def test_recomputes_the_small_nonlinear_flux() -> None:
    fresh = measure()
    saved = json.loads((ROOT / "results" / "nonlinear_flux.json").read_text(encoding="utf-8"))
    assert fresh["grid_n"] == saved["grid_n"] == 8
    assert fresh["nx"] == 8 and fresh["ny"] == 8
    assert fresh["periodic"] is True
    assert measurement_ok(fresh)
    assert fresh["reference_omitted_tendency_rms"] == saved["reference_omitted_tendency_rms"]
    assert fresh["one_step_float64_rms"] == saved["one_step_float64_rms"]
    assert fresh["perturbation_flux_matches_full_rms"] == saved["perturbation_flux_matches_full_rms"]
    for name, row in saved["variants"].items():
        got = fresh["variants"][name]
        assert got["storage_error_rms"] == row["storage_error_rms"]
        assert got["storage_error_max"] == row["storage_error_max"]
        assert got["storage_error_rms_by_field"] == row["storage_error_rms_by_field"]
        assert got["lost_share"] == row["lost_share"]
    plain = fresh["variants"]["f32"]["storage_error_rms"]
    pert = fresh["variants"]["f32-perturbation"]["storage_error_rms"]
    other = fresh["variants"]["f64-state-f32-tend"]["storage_error_rms"]
    assert plain > 0.0
    assert pert < plain
    assert other < plain
