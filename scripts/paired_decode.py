# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Run two decode probes on the same CPU and retain every process median."""

import os
import subprocess
import sys
from statistics import median, quantiles


def distribution(values):
    q1, mid, q3 = quantiles(values, n=4, method="inclusive")
    return f"{mid:.2f} [{q1:.2f}, {q3:.2f}]"


def main(base, arm):
    cpus = os.sched_getaffinity(0)
    assert len(cpus) == 1, cpus
    print(f"CPU {next(iter(cpus))}", flush=True)
    groups = []
    for group, order in enumerate(["ABBA", "BAAB"] * 5):
        samples = {"A": [], "B": []}
        for key in order:
            line = subprocess.check_output([base if key == "A" else arm], text=True)
            times = [int(x) / 1000 for x in line.split()]
            assert len(times) == 3
            print(group + 1, order, key, *times, flush=True)
            samples[key].append(times)
        groups.append(samples)
    print("| Stage | Base µs | #13 µs | Paired change % | ABBA % | BAAB % |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for i, stage in enumerate(["PivCo IDs", "Unpack", "Combined"]):
        a = [[x[i] for x in g["A"]] for g in groups]
        b = [[x[i] for x in g["B"]] for g in groups]
        changes = [100 * (median(y) / median(x) - 1) for x, y in zip(a, b)]
        print(f"| {stage} | {distribution(sum(a, []))} | {distribution(sum(b, []))} "
              f"| {distribution(changes)} | {median(changes[::2]):+.2f} "
              f"| {median(changes[1::2]):+.2f} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
