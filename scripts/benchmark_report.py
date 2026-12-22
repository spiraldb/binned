# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Compare the base and PR walltime profiles saved by the CodSpeed workflow."""

import json
import math
import sys
from pathlib import Path

from benchmark_markers import timing_marker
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


def comparison(base, pr, ratios):
    if base is None and pr is None:
        return "—"
    if base is None:
        return f"{pr / 1000:.2f} (new)"
    if pr is None:
        return f"{base / 1000:.2f} (removed)"
    delta = 100 * (pr - base) / base
    # Keep the displayed change between the two medians. Only mark it
    # when the individual paired groups support the same direction.
    flag = timing_marker(pr / base, ratios, lower_is_better=True)
    if abs(delta) < 0.05:
        delta = 0.0
    return f"{base / 1000:.2f} → {pr / 1000:.2f} ({flag}{delta:+.1f}%)"


def report(root):
    pairs = []
    names = set()
    features = ("x86_v4", "x86_v3", "neon", "sve")
    paired = any((root / f"codspeed-{feature}" / "paired.json").exists() for feature in features)
    own_harness = []
    for feature in features:
        directory = root / f"codspeed-{feature}"
        if paired:
            data = json.loads((directory / "paired.json").read_text())
            base, pr, ratios = paired_medians(data)
            base.update({k: v * 1000 for k, v in data.get("base_only_us", {}).items()})
            pr.update({k: v * 1000 for k, v in data.get("pr_only_us", {}).items()})
            if data.get("base_harness", "pr") != "pr":
                own_harness.append(feature)
        else:
            base, pr = medians(directory, feature)
            ratios = {}
        pairs.append((base, pr, ratios))
        names.update(base, pr)

    lines = [
        "Median time in µs, base → PR. **Lower is better.**",
        "🟢 Faster · 🔴 Slower. Color requires a change of at least 2% in the same direction "
        "in at least 9 of 12 groups." if paired else "Unpaired measurements are unmarked.",
        "",
    ]
    if own_harness:
        lines += [
            (
                f"⚠️ The base could not build this PR's benchmarks on {', '.join(own_harness)} and "
                "ran its own, so a benchmark whose code or input the PR changed is not compared "
                "like for like."
            ),
            "",
        ]
    lines += [
        "| Benchmark | x86_v4 (AVX-512) | x86_v3 (AVX2) | NEON | SVE |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in sorted(names):
        cells = [
            comparison(base.get(name), pr.get(name), ratios.get(name))
            for base, pr, ratios in pairs
        ]
        label = name.replace("|", r"\|").replace("`", "'").replace("\n", " ")
        lines.append(f"| `{label}` | {' | '.join(cells)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(Path(sys.argv[1])))
