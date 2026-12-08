# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Run every case and variant from one config and write the results files.

    python -m mpstencils.run --config configs/full.json            # everything: results/ and the README tables
    python -m mpstencils.run --config configs/full.json --case advection   # one case only
    python -m mpstencils.run --config configs/smoke.json --results smoke-results --no-readme

Each (case, variant) is one job in a process pool. Every job rebuilds its initial conditions from the
case's seed, so all variants of a case see exactly the same cases.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import scipy

from . import advection, diffusion, shallow_water
from .engine import VARIANTS
from .stats import median_ci, paired

ROOT = Path(__file__).resolve().parents[1]


class _CaseModule(Protocol):
    def evaluate(self, cfg: dict[str, Any], variant_name: str) -> dict[str, Any]: ...


MODULES: dict[str, _CaseModule] = {
    "diffusion": diffusion,
    "advection": advection,
    "shallow_water": shallow_water,
}


def job(case: str, cfg: dict[str, Any], variant: str) -> dict[str, Any]:
    return MODULES[case].evaluate(cfg, variant)


def describe(key: str, vals: Any) -> Any:
    """Median and interval over the cases; drifts by their size, with the signed median beside it."""
    if not isinstance(vals, list):
        return vals
    if "drift" in key:
        x = np.asarray(vals)
        return median_ci(np.abs(x)) | {"signed_median": float(np.median(x)), "positive": int((x > 0).sum())}
    return median_ci(vals)


def summarise(
    raw: dict[str, dict[str, Any]], main: str, yardstick: str, baseline: str, threshold: float
) -> dict[str, Any]:
    """Medians with intervals for every metric and step, and paired tests on the main metric."""
    out: dict[str, Any] = {"variants": {}, "paired_vs_" + baseline: {}, "rounding_vs_discretisation": {}}
    for name, r in raw.items():
        out["variants"][name] = {
            "description": VARIANTS[name].description,
            "seconds": r["seconds"],
            "lost_share": r["lost_share"],
            "steps": {
                step: {key: describe(key, vals) for key, vals in metrics.items()}
                for step, metrics in r["steps"].items()
            },
        }
    final = max(next(iter(raw.values()))["steps"], key=int)
    base = raw.get(baseline)
    for name, r in raw.items():
        m = r["steps"][final]
        ratio = np.asarray(m[main]) / np.asarray(m[yardstick])
        ci = median_ci(ratio)
        out["rounding_vs_discretisation"][name] = ci | {
            "rounding_below_discretisation": int((ratio < 1).sum()),
            "restores_float64": bool(ci["high"] < threshold),
        }
        if base is not None and name != baseline:
            out["paired_vs_" + baseline][name] = paired(m[main], base["steps"][final][main])
    out["final_step"] = final
    out["main_metric"], out["yardstick"], out["restore_threshold"] = main, yardstick, threshold
    return out


def environment() -> dict[str, Any]:
    try:
        cpu = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        cpu = ""
    return {
        "cpu": cpu or platform.processor(),
        "logical_cores": os.cpu_count(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def merge(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Join the results of consecutive chunks of cases into one result, as if run in one batch."""
    out: dict[str, Any] = {k: parts[0][k] for k in ("variant",)}
    out["seconds"] = sum(p["seconds"] for p in parts)
    out["lost"], out["nonzero"] = sum(p["lost"] for p in parts), sum(p["nonzero"] for p in parts)
    out["lost_share"] = None if parts[0]["lost_share"] is None else out["lost"] / max(out["nonzero"], 1)
    out["cases"] = sum(p["cases"] for p in parts)
    out["steps"] = {}
    for step, metrics in parts[0]["steps"].items():
        out["steps"][step] = {
            key: [x for p in parts for x in p["steps"][step][key]] if isinstance(val, list) else val
            for key, val in metrics.items()
        }
    return out


JobSpec = tuple[str, str, dict[str, Any], str]


def run_jobs(jobs: list[JobSpec], workers: int, chunk: int) -> dict[str, dict[str, dict[str, Any]]]:
    """jobs: (result key, module, cfg, variant). Each job runs in chunks of `chunk` cases, which keeps the
    arrays of one process small (the runs are limited by memory traffic). Returns raw[key][variant]."""
    raw: dict[str, dict[str, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            (key, v): [
                pool.submit(job, mod, cfg | {"subset": (a, min(a + chunk, cfg["cases"]))}, v)
                for a in range(0, cfg["cases"], chunk)
            ]
            for key, mod, cfg, v in jobs
        }
        for (key, v), futs in futures.items():
            raw.setdefault(key, {})[v] = merge([f.result() for f in futs])
            print(f"{key:28s} {v:20s} {raw[key][v]['seconds']:7.1f} s", flush=True)
    return raw


def write(out_dir: Path, name: str, obj: dict[str, Any]) -> None:
    (out_dir / name).write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")


def diffusion_jobs(config: dict[str, Any]) -> list[JobSpec]:
    d = config["diffusion"]
    jobs: list[JobSpec] = [("diffusion", "diffusion", d, v) for v in d["variants"]]
    for amp in d["sweep"]["amplitudes_k"]:
        cfg = d | {"amplitude_k": amp, "cases": d["sweep"]["cases"]}
        jobs += [(f"diffusion-sweep:{amp}", "diffusion", cfg, v) for v in d["sweep"]["variants"]]
    return jobs


def advection_jobs(config: dict[str, Any]) -> list[JobSpec]:
    a = config["advection"]
    return [
        (f"advection:{label}", "advection", a | {"background": bg}, v)
        for label, bg in a["backgrounds"].items()
        for v in a["variants"][label]
    ]


def shallow_water_jobs(config: dict[str, Any]) -> list[JobSpec]:
    w = config["shallow_water"]
    return [("shallow_water", "shallow_water", w, v) for v in w["variants"]]


def summarise_diffusion(config: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """Case 2: diffusion, and the amplitude sweep."""
    d = config["diffusion"]
    final = str(d["steps"])
    diff = summarise(raw["diffusion"], "relative_error", "discretisation_relative", "f32", config["restore_threshold"])
    diff["config"] = {k: v for k, v in d.items() if k != "sweep"}
    diff["first_step"] = diffusion.first_step_increments(d)
    diff["sweep"] = {}
    for amp in d["sweep"]["amplitudes_k"]:
        runs = raw[f"diffusion-sweep:{amp}"]
        row = {
            v: median_ci(runs[v]["steps"][final]["relative_error"]) | {"lost_share": runs[v]["lost_share"]}
            for v in d["sweep"]["variants"]
        }
        row["discretisation_relative"] = median_ci(next(iter(runs.values()))["steps"][final]["discretisation_relative"])
        diff["sweep"][str(amp)] = row
    diff["sweep_config"] = d["sweep"]
    return diff


def summarise_advection(config: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """Case 1: advection, a pure tracer and the same bump on a 288 K background."""
    a = config["advection"]
    return {
        "config": a,
        "runs": {
            label: summarise(
                raw[f"advection:{label}"],
                "error_vs_exact_scheme",
                "discretisation_error",
                "f32",
                config["restore_threshold"],
            )
            for label in a["backgrounds"]
        },
    }


def summarise_shallow_water(config: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """Case 3: linear shallow water. Besides the error, energy: does rounding change E by more than the
    scheme's own (RK4) damping? The criterion is the same 1 % as for the error."""
    w, sw_raw = config["shallow_water"], raw["shallow_water"]
    threshold = config["restore_threshold"]
    sw = summarise(sw_raw, "error_energy_norm", "discretisation_error_energy_norm", "f32", threshold)
    final = sw["final_step"]
    base = sw_raw["f32"]["steps"][final]
    sw["paired_energy_drift_vs_f32"] = {
        name: paired(
            np.abs(r["steps"][final]["energy_drift_beyond_scheme"]), np.abs(base["energy_drift_beyond_scheme"])
        )
        for name, r in sw_raw.items()
        if name != "f32"
    }
    sw["energy_drift_vs_scheme_damping"] = {}
    for name, r in sw_raw.items():
        m = r["steps"][final]
        ratio = np.abs(m["energy_drift_beyond_scheme"]) / np.abs(m["scheme_energy_drift"])
        ci = median_ci(ratio)
        sw["energy_drift_vs_scheme_damping"][name] = ci | {"conserves_like_float64": bool(ci["high"] < threshold)}
    sw["config"] = w
    sw["float32_spacing_at_depth_m"] = float(np.spacing(np.float32(w["depth_m"])))
    return sw


CASES: dict[
    str, tuple[Callable[[dict[str, Any]], list[JobSpec]], Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]]
] = {
    "diffusion": (diffusion_jobs, summarise_diffusion),
    "advection": (advection_jobs, summarise_advection),
    "shallow_water": (shallow_water_jobs, summarise_shallow_water),
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.json")
    ap.add_argument("--results", default="results")
    ap.add_argument("--case", choices=[*CASES, "all"], default="all")
    ap.add_argument("--summary-only", action="store_true", help="rebuild the summaries from results/cases/")
    ap.add_argument("--no-readme", action="store_true", help="do not rewrite the README tables")
    args = ap.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.results)
    (out_dir / "cases").mkdir(parents=True, exist_ok=True)
    env_file = out_dir / "environment.json"
    env = json.loads(env_file.read_text(encoding="utf-8")) if env_file.exists() else {}
    if not args.summary_only:
        env |= environment() | {"workers": config["workers"], "config": Path(args.config).as_posix()}
    env.setdefault("wall_seconds", {})
    for name in CASES if args.case == "all" else [args.case]:
        jobs, summary = CASES[name]
        cases_file = out_dir / "cases" / f"{name}.json"
        if args.summary_only:
            raw = json.loads(cases_file.read_text(encoding="utf-8"))
        else:
            start = time.perf_counter()
            raw = run_jobs(jobs(config), config["workers"], config["chunk_cases"])
            env["wall_seconds"][name] = round(time.perf_counter() - start, 1)
            print(f"{name} done in {env['wall_seconds'][name]} s", flush=True)
            cases_file.write_text(json.dumps(raw) + "\n", encoding="utf-8", newline="\n")
            write(out_dir, "environment.json", env)
        write(out_dir, f"{name}.json", summary(config, raw))
    if args.case == "all" and not args.summary_only:
        # The float64 verification, and the gt4py check if gt4py is installed (else the committed file stays).
        from . import verify

        verify.main(["--results", str(out_dir)])
        try:
            from . import portability
        except ImportError:
            print("gt4py not installed: results/portability.json left as it is", flush=True)
        else:
            portability.main(["--backend", "embedded", "--results", str(out_dir)])
    if not args.no_readme:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "make_tables.py"), "--results", str(out_dir)], check=True
        )


if __name__ == "__main__":
    main()
