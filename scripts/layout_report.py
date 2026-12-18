#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Summarize matching cost --layouts runs, weighting inputs by row count."""

import argparse
import csv
import math
import statistics
from pathlib import Path

LAYOUTS = ("native4", "control4", "lanes8", "lanes16", "widths", "hybrid57", "bounds4")
METRICS = ("ns_per_row", "cycles_per_row", "instructions_per_row")


def read(path, prefix):
    inputs = {}
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            name = row["input"]
            if not name.startswith(prefix):
                continue
            entries = inputs.setdefault(name, {})
            layout = row["layout"]
            if layout in entries:
                raise ValueError(f"{path}: duplicate {name}/{layout}")
            entries[layout] = row
    if not inputs:
        raise ValueError(f"{path}: no inputs matching {prefix!r}")
    for name, entries in inputs.items():
        if set(entries) != set(LAYOUTS):
            raise ValueError(f"{path}: unexpected layout set for {name}")
        for field in ("rows", "backend", "block", "max_ebits", "evict_mib", "id_bytes"):
            if len({r[field] for r in entries.values()}) != 1:
                raise ValueError(f"{path}: inconsistent {field} for {name}")
    return inputs


def summarize(runs, names):
    n = sum(int(runs[0][name]["native4"]["rows"]) for name in names)
    for layout in LAYOUTS:
        size = 0
        totals = dict.fromkeys(METRICS, 0.0)
        for name in names:
            samples = [run[name][layout] for run in runs]
            ref = samples[0]
            size += int(ref["total_bytes"])
            for field in METRICS:
                values = [r[field] for r in samples]
                if "NA" in values:
                    totals[field] = math.nan
                else:
                    totals[field] += int(ref["rows"]) * statistics.median(
                        map(float, values)
                    )
        ns = totals["ns_per_row"]
        if layout == "native4":
            base_size, base_ns = size, ns
        yield [
            layout,
            f"{8 * size / n:.5f}",
            f"{100 * (size / base_size - 1):+.3f}",
            f"{100 * (ns / base_ns - 1):+.2f}",
            *(f"{v / n:.5f}" if math.isfinite(v) else "NA" for v in totals.values()),
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--by-input", action="store_true")
    args = parser.parse_args()
    runs = [read(path, args.prefix) for path in args.runs]
    first = runs[0]
    for run in runs:
        if run.keys() != first.keys():
            parser.error("input sets differ")
        for name, entries in run.items():
            for layout, row in entries.items():
                if any(
                    row[k] != first[name][layout][k] for k in row if k not in METRICS
                ):
                    parser.error(f"mismatched runs for {name}/{layout}")
    print("group", "layout", "bpv", "size_pct", "time_pct", *METRICS, sep="\t")
    groups = {k: [k] for k in first} if args.by_input else {"all": list(first)}
    for group, names in groups.items():
        for row in summarize(runs, names):
            print(group, *row, sep="\t")


if __name__ == "__main__":
    main()
