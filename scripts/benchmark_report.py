# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Compare the base and PR walltime profiles saved by the CodSpeed workflow."""

import json
import math
import sys
from pathlib import Path

from paired_bench import summarize

FEATURES = ("x86_v4", "x86_v3", "neon", "sve")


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


def codspeed_report(root):
    pairs = []
    names = set()
    for feature in FEATURES:
        directory = root / f"codspeed-{feature}"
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


def report(root):
    profiles = codspeed_report(root)
    paths = [root / f"codspeed-{feature}" / "paired.json" for feature in FEATURES]
    if not any(path.exists() for path in paths):
        return "Single runs only. No paired comparison available.\n\n" + profiles

    targets = [summarize(json.loads(path.read_text())) for path in paths]
    names = sorted(set().union(*targets))
    lines = [
        "**Paired time vs base** · Negative is faster. ⚠️ means over 5% slower in at least 10 of 12 groups.",
        "",
        "| Benchmark | x86_v4 | x86_v3 | NEON | SVE |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    details = [
        "| Benchmark | CPU | Change | Middle 50% | Base first | PR first |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name in names:
        cells = []
        label = name.replace("|", r"\|").replace("`", "'")
        for feature, target in zip(FEATURES, targets):
            if name not in target:
                cells.append("—")
                continue
            cell, delta, q1, q3, abba, baab = target[name]
            cells.append(cell)
            details.append(
                f"| `{label}` | {feature} | {delta:+.2f}% | {q1:+.2f}% to {q3:+.2f}% "
                f"| {abba:+.2f}% | {baab:+.2f}% |"
            )
        lines.append(f"| `{label}` | {' | '.join(cells)} |")
    lines += [
        "",
        "**Mixed** means fewer than 10 groups agree on direction. **Order split** means switching which build ran first reversed the median change.",
        "",
        "<details><summary>Spread and run order</summary>",
        "",
        "Each host uses one pinned CPU. Six groups run base–PR–PR–base, six run the reverse. "
        "Each process contributes its median of 100 samples. Changes are medians across paired groups.",
        "",
        *details,
        "",
        "</details>",
        "",
        "<details><summary>Single-run CodSpeed timings</summary>",
        "",
        profiles,
        "",
        "</details>",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(Path(sys.argv[1])))
