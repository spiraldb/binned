# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Pair Divan processes on the one CPU selected by bench-taskset.sh."""

import json
import math
import os
import subprocess
import sys
from statistics import median

ORDERS = ("ABBA", "BAAB") * 6
SAMPLES = 100
UNIT_US = {"ns": 0.001, "µs": 1, "us": 1, "ms": 1000, "s": 1_000_000}


def parse_divan(output):
    times = {}
    for line in output.splitlines():
        # Divan prints a timing row and then a separate throughput row.
        if not line.startswith(("├─ ", "╰─ ")):
            continue
        first, _, middle, _, samples, _ = line.split("│")
        name = first.split()[1]
        value, unit = middle.split()
        us = float(value) * UNIT_US[unit]
        if name in times or int(samples) != SAMPLES or not math.isfinite(us) or us <= 0:
            raise ValueError(f"Unexpected Divan result: {line}")
        times[name] = us
    if not times:
        raise ValueError(f"No Divan timings found: {output[:500]}")
    return times


def measure(binary):
    output = subprocess.check_output(
        [binary, "--bench", "--color", "never", "--sample-count", str(SAMPLES)],
        text=True,
        stderr=subprocess.STDOUT,
    )
    return parse_divan(output)


def run(base, pr):
    cpus = os.sched_getaffinity(0)
    if len(cpus) != 1:
        raise RuntimeError(f"Expected one benchmark CPU, got {cpus}")
    binaries = {"A": base, "B": pr}
    # Warm filesystem caches before collecting any samples.
    base_names, pr_names = measure(base).keys(), measure(pr).keys()
    # A PR that adds benchmarks the base cannot build compares the ones they share.
    names = base_names & pr_names
    if not names:
        raise ValueError("Base and PR share no benchmark names")
    groups = []
    # Benchmarks on one side only, reported without a comparison.
    unpaired = {"A": {name: [] for name in base_names - names},
                "B": {name: [] for name in pr_names - names}}
    for order in ORDERS:
        runs = [measure(binaries[side]) for side in order]
        if any(run.keys() != (base_names if side == "A" else pr_names)
               for side, run in zip(order, runs, strict=True)):
            raise ValueError("Incomplete paired benchmark group")
        for side, run in zip(order, runs, strict=True):
            for name, times in unpaired[side].items():
                times.append(run[name])
        runs = [{name: run[name] for name in sorted(names)} for run in runs]
        groups.append({"order": order, "runs_us": runs})
    return {
        "cpu": next(iter(cpus)),
        "samples": SAMPLES,
        "groups": groups,
        # "base" when the base could not build the PR's benchmarks and ran its own.
        "base_harness": os.environ.get("BINNED_BASE_HARNESS", "pr"),
        "base_only_us": {name: median(t) for name, t in sorted(unpaired["A"].items())},
        "pr_only_us": {name: median(t) for name, t in sorted(unpaired["B"].items())},
    }


def paired_medians(data):
    """Return base and PR medians in ns and the paired PR/base time ratios."""
    groups = data["groups"]
    if tuple(g["order"] for g in groups) != ORDERS:
        raise ValueError("Missing or out-of-order benchmark groups")

    base, pr, ratios = {}, {}, {}
    for name in groups[0]["runs_us"][0]:
        # Each side runs twice, symmetrically around the midpoint of its group.
        # Compare the medians of these group timings using the usual % formula.
        timings = {"A": [], "B": []}
        for group in groups:
            by_side = {"A": [], "B": []}
            for side, run in zip(group["order"], group["runs_us"], strict=True):
                us = run[name]
                if not math.isfinite(us) or us <= 0:
                    raise ValueError(f"Invalid paired measurement for {name}")
                by_side[side].append(us)
            for side, values in by_side.items():
                timings[side].append(median(values))
        base[name] = median(timings["A"]) * 1000
        pr[name] = median(timings["B"]) * 1000
        ratios[name] = [b / a for a, b in zip(timings["A"], timings["B"], strict=True)]
    return base, pr, ratios


if __name__ == "__main__":
    json.dump(run(*sys.argv[1:]), sys.stdout)
