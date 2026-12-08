# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Recount every number in README.md against the result files and the config, and list any mismatch.

    python scripts/recount.py      # exit 1 on any mismatch (run in CI)

Three checks:
1. The results block, regenerated from results/*.json by make_tables.py, equals the block in the README.
2. Independently of how the block was written: every number in the block is found among the values of
   results/*.json and configs/full.json, directly or after one of the conversions the tables use
   (share to percent, seconds to milliseconds, seconds to days, metres to kilometres, half a spacing,
   the median of a list, three significant digits).
3. Every number in the prose outside the block (code blocks and the literature list excepted) is a
   setting of configs/full.json, a constant of the statistics, or a version the project pins.
   The short answer at the top, between the answer markers, is held to check 2 instead: each of its
   numbers must be found in results/*.json or the config.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import make_tables  # noqa: E402

from mpstencils import stats  # noqa: E402

ANSWER_BEGIN, ANSWER_END = "<!-- answer:begin -->", "<!-- answer:end -->"
VERSION = re.compile(r"(?<![\w.])\d+(?:\.\d+){2,}(?![\w])")
NUMBER = re.compile(r"(?<![\w.\-/])-?\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?(?![\w])")


def tokens(text: str) -> list[str]:
    """Version strings (three or more dotted parts) count as one token; list markers ("5. ") do not count."""
    text = re.sub(r"(?m)^\d+\. ", "", text)
    versions = VERSION.findall(text)
    return versions + [m.group(0) for m in NUMBER.finditer(VERSION.sub(" ", text))]


def pinned_versions() -> set[str]:
    out = set()
    for f in ROOT.glob("requirements*.txt"):
        out |= set(re.findall(r"==(\d+(?:\.\d+)+)", f.read_text(encoding="utf-8")))
    return out


def normal(tok: str) -> str:
    return tok.replace(",", "")


def leaves(obj: Any, out: list[float | str]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            leaves(v, out)
    elif isinstance(obj, list):
        nums = [x for x in obj if isinstance(x, int | float) and not isinstance(x, bool)]
        if nums and len(nums) == len(obj):
            out.append(float(np.median(nums)))
        for v in obj:
            leaves(v, out)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, int | float):
        out.append(float(obj))
    elif isinstance(obj, str):
        out.extend(float(t) for t in re.findall(r"\d+(?:\.\d+)?", obj))
        for t in re.findall(r"\d+(?:\.\d+)+", obj):  # version strings such as 3.12.16
            out.append(t)


def allowed_in_block(results: Path) -> set[str]:
    values: list[float | str] = []
    for f in sorted(results.glob("*.json")):
        leaves(json.loads(f.read_text(encoding="utf-8")), values)
    leaves(json.loads((ROOT / "configs" / "full.json").read_text(encoding="utf-8")), values)
    out: set[str] = {make_tables.g(100 * stats.LEVEL)} | pinned_versions()
    for v in values:
        if isinstance(v, str):
            out.add(v)
            continue
        for x in (v, 100 * v, 1000 * v, v / 1000, v / 2, v / 86400, abs(v)):
            out.add(make_tables.num(x))
            out.add(make_tables.g(x))
            if float(x).is_integer():
                out.add(str(int(x)))
    return out


def allowed_in_prose() -> set[str]:
    cfg = json.loads((ROOT / "configs" / "full.json").read_text(encoding="utf-8"))
    values: list[float | str] = []
    leaves(cfg, values)
    out = {make_tables.g(v) for v in values if not isinstance(v, str)}
    out |= {make_tables.g(100 * cfg["restore_threshold"])}  # the 1 % test
    out |= {str(stats.RESAMPLES), make_tables.g(100 * stats.LEVEL)}  # bootstrap resamples, interval level
    out |= {"3.12"}  # requires-python in pyproject.toml
    return out | pinned_versions()


def main() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    head, rest = readme.split(make_tables.BEGIN, 1)
    block, tail = rest.split(make_tables.END, 1)
    results = ROOT / "results"
    problems: list[str] = []

    # 1. regenerated block
    fresh = make_tables.block(results).splitlines()
    current = block.strip("\n").splitlines()
    for i, (a, b) in enumerate(zip(current, fresh, strict=False)):
        if a != b:
            problems.append(f"block line {i + 1} differs from the regenerated one:\n  README: {a}\n  fresh:  {b}")
    if len(current) != len(fresh):
        problems.append(f"block has {len(current)} lines, the regenerated one {len(fresh)}")

    # 2. every number in the block traced to a value in the files
    allowed = allowed_in_block(results)
    block_tokens = tokens(block)
    for tok in block_tokens:
        if normal(tok) not in allowed and tok not in allowed and not (normal(tok).isdigit() and int(normal(tok)) <= 4):
            problems.append(f"number in the results block not found in results/ or the config: {tok}")

    # 2b. the answer at the top, held to the same standard as the block
    answer = ""
    if ANSWER_BEGIN in head:
        before, rest_of_head = head.split(ANSWER_BEGIN, 1)
        answer, after = rest_of_head.split(ANSWER_END, 1)
        head = before + after
    answer = re.sub(r"`[^`]*`", "", answer)
    answer = re.sub(r"\]\([^)]*\)", "]", answer)  # link targets
    answer_tokens = tokens(answer)
    for tok in answer_tokens:
        if normal(tok) not in allowed and tok not in allowed and not (normal(tok).isdigit() and int(normal(tok)) <= 4):
            problems.append(f"number in the answer at the top not found in results/ or the config: {tok}")

    # 3. prose outside the block
    prose = head + tail
    prose = re.sub(r"```.*?```", "", prose, flags=re.S)
    prose = re.sub(r"`[^`]*`", "", prose)
    prose = prose.split("## Literature")[0] + prose.split("## Reading order")[-1]
    prose_ok = allowed_in_prose()
    prose_tokens = tokens(prose)
    for tok in prose_tokens:
        if normal(tok) not in prose_ok and not (normal(tok).isdigit() and int(normal(tok)) <= 4):
            problems.append(f"number in the prose not found in the config or the pinned settings: {tok}")

    print(
        f"checked {len(block_tokens)} numbers in the results block, {len(answer_tokens)} in the answer "
        f"and {len(prose_tokens)} in the prose"
    )
    if problems:
        print(f"{len(problems)} mismatch(es):")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print("no mismatches")


if __name__ == "__main__":
    main()
