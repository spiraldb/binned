# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Summarize paired Binned throughput measurements from the compare example."""

import argparse
import csv
import math
from statistics import geometric_mean, median

METRICS = ("bits", "encode", "decode")


def read_results(path):
    rows = {}
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["suite"], row["input"]
            values = tuple(float(row[field]) for field in METRICS)
            if row["codec"] != "binned-raw" or key in rows or not all(
                math.isfinite(x) and x > 0 for x in values
            ):
                raise ValueError(f"Unexpected measurement for {key} in {path}")
            rows[key] = values
    if not rows:
        raise ValueError(f"No measurements in {path}")
    return rows


def load_runs(paths):
    runs = [read_results(path) for path in paths]
    first = runs[0]
    for run in runs[1:]:
        if run.keys() != first.keys():
            raise ValueError("Inputs changed between runs")
        for key in first:
            if run[key][0] != first[key][0]:
                raise ValueError(f"Size changed between runs for {key}")
    return runs


def cell(head, base, *, size):
    value = f"{median(head):.2f}"
    if not base:
        return value
    ratios = [h / b for h, b in zip(head, base, strict=True)]
    change = 100 * (median(ratios) - 1)
    digits = 2 if size else 1
    if round(change, digits) == 0:
        return value
    # Size is deterministic. Color speed only when >= 75% of the pairs
    # clear the same 2% threshold. Always show the measured median.
    required = math.ceil(0.75 * len(ratios))
    marker = ""
    faster = sum(r >= 1.02 for r in ratios) >= required
    slower = sum(r <= 0.98 for r in ratios) >= required
    if size or faster or slower:
        better = change < 0 if size else change > 0
        marker = "🟢 " if better else "🔴 "
    return f"{value} ({marker}{change:+.{digits}f}%)"


def report(label, head, base, *, details=False):
    if base and (len(head) != len(base) or head[0].keys() != base[0].keys()):
        raise ValueError("Base and PR must have matching runs and inputs")
    groups = {}
    for suite, name in head[0]:
        source, column = name.split("/", 1)
        group = column if details else f"{source} {suite.lower()}"
        groups.setdefault(group, []).append((suite, name))

    for group, keys in groups.items():
        cells = []
        for i, metric in enumerate(METRICS):
            # Aggregate within each process before comparing paired runs.
            pr = [geometric_mean(run[k][i] for k in keys) for run in head]
            ref = [geometric_mean(run[k][i] for k in keys) for run in base]
            cells.append(cell(pr, ref, size=metric == "bits"))
        print(f"| {label} | {group} | {' | '.join(cells)} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("head", nargs="+")
    parser.add_argument("--base", nargs="+")
    parser.add_argument("--label", required=True)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    head = load_runs(args.head)
    base = load_runs(args.base) if args.base else []
    report(args.label, head, base, details=args.details)


if __name__ == "__main__":
    main()
