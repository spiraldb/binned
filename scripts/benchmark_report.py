# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Compare the base and PR walltime profiles saved by the CodSpeed workflow."""

import json
import math
import sys
from pathlib import Path


def medians(directory, feature):
    times = {}
    for path in directory.glob("profile.*.out/results/*.json"):
        profile = json.loads(path.read_text())
        if profile["instrument"]["type"] != "walltime":
            continue
        for bench in profile["benchmarks"]:
            name = bench["name"].removesuffix(f"_{feature}")
            ns = bench["stats"]["median_ns"]
            if name in times or not math.isfinite(ns) or ns <= 0:
                raise ValueError(
                    f"Duplicate or invalid measurement for {name} in {path}"
                )
            times[name] = ns
    if not times:
        raise ValueError(f"No walltime measurements in {directory}")
    return times


def comparison(base, pr):
    if base is None and pr is None:
        return "— | —"
    if base is None:
        return f"{pr / 1000:.2f} | new"
    if pr is None:
        return f"{base / 1000:.2f} | removed"
    delta = 100 * (pr - base) / base
    flag = "⚠️ " if delta > 5 else ""
    return f"{base / 1000:.2f} → {pr / 1000:.2f} | {flag}{delta:+.1f}%"


def report(root):
    pairs = []
    names = set()
    for feature in ("avx512", "neon"):
        directory = root / f"codspeed-{feature}"
        base = medians(directory / "baseline", feature)
        pr = medians(directory, feature)
        pairs.append((base, pr))
        names.update(base, pr)

    lines = [
        "Median time in µs, base → PR. Lower is better. ⚠️ marks slowdowns over 5%.",
        "",
        "| Benchmark | AVX-512 | Change | NEON | Change |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in sorted(names):
        cells = [comparison(base.get(name), pr.get(name)) for base, pr in pairs]
        label = name.replace("|", r"\|").replace("`", "'").replace("\n", " ")
        lines.append(f"| `{label}` | {' | '.join(cells)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(Path(sys.argv[1])))
