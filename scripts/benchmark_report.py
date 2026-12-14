# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Compare the base and PR walltime profiles saved by the CodSpeed workflow."""

import json
import math
import sys
from pathlib import Path

from paired_bench import paired_medians


def medians(directory, feature):
    base, pr = {}, {}
    for path in directory.glob("profile.*.out/results/*.json"):
        profile = json.loads(path.read_text())
        if profile["instrument"]["type"] != "walltime":
            continue
        for bench in profile["benchmarks"]:
            name = bench["name"]
            if name.endswith("_base"):
                times, name = base, name.removesuffix("_base")
            else:
                times, name = pr, name.removesuffix(f"_{feature}")
            ns = bench["stats"]["median_ns"]
            if name in times or not math.isfinite(ns) or ns <= 0:
                raise ValueError(
                    f"Duplicate or invalid measurement for {name} in {path}"
                )
            times[name] = ns
    if not base or not pr:
        raise ValueError(f"Missing base or PR walltime measurements in {directory}")
    return base, pr


def comparison(base, pr):
    if base is None and pr is None:
        return "— | —"
    if base is None:
        return f"{pr / 1000:.2f} | new"
    if pr is None:
        return f"{base / 1000:.2f} | removed"
    delta = 100 * (pr - base) / base
    flag = "⚠️ " if delta > 5 else ""
    if abs(delta) < 0.05:
        delta = 0.0
    return f"{base / 1000:.2f} → {pr / 1000:.2f} | {flag}{delta:+.1f}%"


def report(root):
    pairs = []
    names = set()
    features = ("x86_v4", "x86_v3", "neon", "sve")
    paired = any((root / f"codspeed-{feature}" / "paired.json").exists() for feature in features)
    for feature in features:
        directory = root / f"codspeed-{feature}"
        if paired:
            base, pr = paired_medians(json.loads((directory / "paired.json").read_text()))
        else:
            base, pr = medians(directory, feature)
        pairs.append((base, pr))
        names.update(base, pr)

    lines = [
        "Median time in µs, base → PR. Lower is better. ⚠️ marks slowdowns over 5%.",
        "",
        "| Benchmark | x86_v4 (AVX-512) | Change | x86_v3 (AVX2) | Change | neon | Change | SVE | Change |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in sorted(names):
        cells = [comparison(base.get(name), pr.get(name)) for base, pr in pairs]
        label = name.replace("|", r"\|").replace("`", "'").replace("\n", " ")
        lines.append(f"| `{label}` | {' | '.join(cells)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(Path(sys.argv[1])))
