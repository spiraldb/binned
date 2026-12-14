# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Pair Divan processes on the one CPU selected by bench-taskset.sh."""

import json
import math
import os
import subprocess
import sys
from statistics import median, quantiles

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
    names = measure(base).keys()
    if names != measure(pr).keys():
        raise ValueError("Base and PR have different benchmark names")
    groups = []
    for order in ORDERS:
        runs = [measure(binaries[side]) for side in order]
        if any(run.keys() != names for run in runs):
            raise ValueError("Incomplete paired benchmark group")
        groups.append({"order": order, "runs_us": runs})
    return {"cpu": next(iter(cpus)), "samples": SAMPLES, "groups": groups}


def summarize(data):
    groups = data["groups"]
    if tuple(g["order"] for g in groups) != ORDERS:
        raise ValueError("Missing or out-of-order benchmark groups")
    results = {}
    for name in groups[0]["runs_us"][0]:
        changes = []
        for group in groups:
            order = group["order"]
            times = [run[name] for run in group["runs_us"]]
            outer, left, right, last = times
            base, pr = (outer + last) / 2, (left + right) / 2
            if order == "BAAB":
                base, pr = pr, base
            changes.append(100 * (pr - base) / base)
        q1, delta, q3 = quantiles(changes, n=4, method="inclusive")
        abba, baab = median(changes[::2]), median(changes[1::2])
        # Require agreement across processes, not just many samples in one run.
        if abba * baab < 0:
            label = "order split"
        elif sum(c > 5 for c in changes) >= 10:
            label = f"⚠️ {delta:+.1f}%"
        elif sum(c * delta > 0 for c in changes) >= 10:
            label = f"{delta:+.1f}%"
        else:
            label = "mixed"
        results[name] = (label, delta, q1, q3, abba, baab)
    return results


if __name__ == "__main__":
    json.dump(run(*sys.argv[1:]), sys.stdout)
