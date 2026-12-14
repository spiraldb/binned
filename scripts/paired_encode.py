# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Compare #20 and its base with both Divan benchmark names on one logical CPU."""

import os
import subprocess
import sys
from statistics import median, quantiles

BENCHMARK = "i64_learned_pivco_encode"


def measure(binary):
    result = subprocess.run(
        [binary, "--bench", "--color", "never", "--sample-count", "1000", BENCHMARK],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    rows = [row for row in result.stdout.splitlines() if BENCHMARK in row]
    if len(rows) != 1:
        raise ValueError(result.stdout)
    cells = rows[0].split("│")
    assert int(cells[4]) == 1000, rows[0]
    value, unit = cells[2].split()
    return float(value) * {"ns": 0.001, "µs": 1, "us": 1, "ms": 1000}[unit]


def main(directory):
    cpus = os.sched_getaffinity(0)
    assert len(cpus) == 1, cpus
    print(f"Encode CPU {next(iter(cpus))}", flush=True)
    # A and B reproduce the CI names. C and D swap them. Mirror each group
    # to balance linear clock drift and rotate the starting revision.
    results = []
    for i, order in enumerate(["ABCD", "BADC", "CDAB", "DCBA"] * 3):
        samples = {key: [] for key in order}
        for key in order + order[::-1]:
            us = measure(os.path.join(directory, key))
            samples[key].append(us)
            print("encode", i + 1, order, key, us, flush=True)
        results.append({key: median(times) for key, times in samples.items()})

    print("\n| Suffixes for base and PR | Median change | Middle 50% | Slower groups |")
    print("| --- | ---: | ---: | ---: |")
    for a, b, name in [
        ("A", "B", "base / x86_v4 (CI)"),
        ("A", "D", "base / base"),
        ("C", "B", "x86_v4 / x86_v4"),
        ("C", "D", "x86_v4 / base (swapped)"),
    ]:
        changes = [100 * (r[b] / r[a] - 1) for r in results]
        q1, mid, q3 = quantiles(changes, n=4, method="inclusive")
        slower = sum(c > 0 for c in changes)
        print(f"| {name} | {mid:+.2f}% | {q1:+.2f}% to {q3:+.2f}% | {slower}/{len(changes)} |")


if __name__ == "__main__":
    main(sys.argv[1])
