# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The diffusion step of case 2 written once more, in gt4py, and checked against the NumPy kernel.

    python -m mpstencils.portability --backend embedded --backend gtfn_cpu   # writes results/portability.json

gt4py (https://github.com/GridTools/gt4py) describes a stencil once as a field operator; a backend turns
it into executable code (here: `embedded`, which evaluates it with NumPy arrays, and `gtfn_cpu`, which
generates C++ with the GridTools library and compiles it). The periodic boundary is a one-cell halo that
is refilled between steps, as a distributed model refills its halos.

The field operator does the same operations in the same order as `diffusion.operator` plus the Euler
update: q + dt * (c * ((q[i+1] - q[i]) - (q[i] - q[i-1]) + (q[j+1] - q[j]) - (q[j] - q[j-1]))).
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# Compile in threads of this process (gt4py's default is a spawned process pool), so that the path fix in
# use_forward_slashes_for_cmake below applies to the build. Must be set before gt4py is imported.
os.environ.setdefault("GT4PY_BUILD_JOBS_MODE", "thread")

import dace
import gridtools_cpp
import gt4py
import gt4py.next as gtx
import gt4py.next.program_processors.runners.dace as dace_runners
import nanobind
import numpy as np

from . import diffusion
from .engine import F32, F64

ROOT = Path(__file__).resolve().parents[1]

# gt4py orders dimensions by name: I is array axis 0 (y, rows), J is axis 1 (x, columns).
I = gtx.Dimension("I")  # noqa: E741 (the usual gt4py name for the first dimension)
J = gtx.Dimension("J")


# Annotations in this module are evaluated at definition time. gt4py 1.2 types each field operator
# to one dtype and reads a factory parameter used only in an annotation from __annotations__.
def _diffusion_step(scalar: Any):
    """The case-2 update as one field operator, typed to `scalar`.

    This is the flux form of diffusion.face_divergence. A field operator cannot call that NumPy
    function, and one operator cannot serve both dtypes, so float64 and float32 are two operators
    built here. The arithmetic is written once.
    """

    @gtx.field_operator
    def step(
        q: gtx.Field[gtx.Dims[I, J], scalar],
        c: scalar,
        dt: scalar,
    ) -> gtx.Field[gtx.Dims[I, J], scalar]:
        fe = q(J + 1) - q  # x: across the east face, as diffusion.operator
        fw = q - q(J - 1)
        fn = q(I + 1) - q  # y: across the north face
        fs = q - q(I - 1)
        return q + dt * (c * ((fe - fw) + (fn - fs)))  # type: ignore[no-any-return]

    return step


def _diffusion_program(step: Any, scalar: Any):
    """The program that runs `_diffusion_step` on the interior, inside the halo."""

    @gtx.program
    def program(
        q: gtx.Field[gtx.Dims[I, J], scalar],
        c: scalar,
        dt: scalar,
        out: gtx.Field[gtx.Dims[I, J], scalar],
        n: gtx.int32,
    ):
        step(q, c, dt, out=out, domain={I: (1, n + 1), J: (1, n + 1)})

    return program


_program64 = _diffusion_program(_diffusion_step(gtx.float64), gtx.float64)
_program32 = _diffusion_program(_diffusion_step(gtx.float32), gtx.float32)


BACKENDS = {"embedded": None, "gtfn_cpu": gtx.gtfn_cpu, "dace_cpu": dace_runners.run_dace_cpu}


@contextmanager
def use_forward_slashes_for_cmake() -> Iterator[None]:
    """gt4py 1.2.6 writes three paths into the CMakeLists.txt it generates: the GridTools and nanobind CMake
    directories and the Python interpreter. On Windows these contain backslashes, which CMake reads as
    escapes ("Invalid character escape", for the backslash before "Users"). Handing gt4py the same paths
    with forward slashes, which CMake and Windows both accept, avoids it. Nothing else about the build
    changes. The process-wide replacements are put back when the block exits."""
    if sys.platform != "win32":
        yield
        return
    original_gridtools = gridtools_cpp.get_cmake_dir
    original_nanobind = nanobind.cmake_dir
    original_executable = sys.executable
    gt_dir, nb_dir = original_gridtools(), original_nanobind()
    try:
        gridtools_cpp.get_cmake_dir = lambda: Path(gt_dir).as_posix()
        nanobind.cmake_dir = lambda: Path(nb_dir).as_posix()
        sys.executable = Path(original_executable).as_posix()
        yield
    finally:
        gridtools_cpp.get_cmake_dir = original_gridtools
        nanobind.cmake_dir = original_nanobind
        sys.executable = original_executable


# What was tried on the Windows machine of the results, and what happened (written by hand, from the logs).
ATTEMPTS = {
    "embedded": "runs; results below",
    "gtfn_cpu": (
        "fails on Windows: after the CMake path fix in use_forward_slashes_for_cmake, MSVC stops with error "
        "C1083 on an object file whose path under the build folder is longer than 260 characters "
        "(gt4py's generated project names alone are about 270); not run"
    ),
    "dace_cpu": (
        "fails on Windows: the DaCe build passes GCC flags (-fPIC -O3 -march=native -Wall -Wextra) to MSVC, "
        "which rejects them (error D8021); not run"
    ),
}


def numpy_step(q: np.ndarray, dtype: np.dtype[Any], nu: float, dx: float, dt: float) -> np.ndarray:
    """The NumPy kernel of case 2, one Euler step, all in `dtype`."""
    return np.asarray(q + dtype.type(dt) * diffusion.operator(dtype, nu, dx)(q))


def with_halo(q: np.ndarray) -> np.ndarray:
    return np.pad(q, 1, mode="wrap")


def compare(backend: str, dtype: np.dtype[Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Run both kernels side by side from the same start; compare after every step."""
    s = diffusion.setup(cfg)
    q0 = (s["background"] + s["perturbation"])[0].astype(dtype)  # (cases, n, n)
    program = (_program64 if dtype == F64 else _program32).with_backend(BACKENDS[backend])
    c, dt = dtype.type(s["nu"] / s["dx"] ** 2), dtype.type(s["dt"])
    n = cfg["n"]
    worst = worst_spacings = moved = 0.0
    identical = total = 0
    seconds = numpy_seconds = 0.0
    for case in range(q0.shape[0]):
        ref = q0[case].copy()
        cur = q0[case].copy()
        for step in range(cfg["steps"]):
            start = time.perf_counter()
            ref = numpy_step(ref, dtype, s["nu"], s["dx"], s["dt"])
            numpy_seconds += time.perf_counter() - start
            q = gtx.as_field([I, J], with_halo(cur))
            out = gtx.as_field([I, J], np.zeros((n + 2, n + 2), dtype=dtype))
            start = time.perf_counter()
            program(q, c, dt, out, np.int32(n))
            if step > 0 or case > 0:  # the first call compiles; it is not timed
                seconds += time.perf_counter() - start
            cur = out.asnumpy()[1:-1, 1:-1]
            diff = np.abs(cur.astype(F64) - ref.astype(F64))
            worst = max(worst, float(diff.max()))
            worst_spacings = max(worst_spacings, float((diff / np.spacing(np.abs(ref)).astype(F64)).max()))
            identical += int(np.count_nonzero(cur == ref))
            moved = max(moved, float(np.abs(cur.astype(F64) - q0[case].astype(F64)).max()))
            total += cur.size
    calls = q0.shape[0] * cfg["steps"] - 1
    return {
        "backend": backend,
        "dtype": str(dtype),
        "max_abs_diff_k": worst,
        "max_diff_spacings": worst_spacings,
        "identical_share": identical / total,
        "max_change_from_start_k": moved,
        "seconds_per_step": seconds / calls,
        "numpy_seconds_per_step": numpy_seconds / (q0.shape[0] * cfg["steps"]),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", action="append", choices=list(BACKENDS))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--cases", type=int, default=4)
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args(argv)
    cfg = {"n": args.n, "r": 0.1, "cases": args.cases, "modes": 6, "kmax": 3, "amplitude_k": 0.01,
           "background_k": 288.0, "seed": 1, "steps": args.steps}  # fmt: skip
    with use_forward_slashes_for_cmake():
        runs = [compare(b, dt, cfg) for b in args.backend or ["embedded"] for dt in (F64, F32)]
    for r in runs:
        print(r)
    out = {
        "gt4py_version": gt4py.__version__,
        "dace_version": dace.__version__,
        "cases": args.cases,
        "n": args.n,
        "steps": args.steps,
        "runs": runs,
        "attempts": ATTEMPTS,
    }
    path = Path(args.results) / "portability.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
