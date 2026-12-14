# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Render the end-to-end compare example's TSV for bench/all."""

import argparse
import csv
import math
import statistics

METRICS = ("bits", "encode", "decode")
CODECS = {
    "binned-raw": "Binned",
    "binned+pivco": "Binned + PivCo",
    "binned+op": "Binned + PivCo (OP)",
    "binned+fl": "Binned + FastLanes",
    "fl(for+bp)": "FastLanes",
    "alp+fl": "ALP + FastLanes",
    "alp+bin+piv": "ALP + Binned + PivCo",
    "pcodec(o0)": "Pcodec (no delta)",
    "pcodec": "Pcodec (default)",
    "pcodec-12": "Pcodec 12",
    "zstd-3": "Zstd 3",
    "zstd-9": "Zstd 9",
}


def read_results(path):
    rows = {}
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["suite"], row["input"], row["codec"]
            values = tuple(float(row[field]) for field in METRICS)
            if key in rows or not all(math.isfinite(n) and n > 0 for n in values):
                raise ValueError(
                    f"Duplicate or invalid measurement for {key} in {path}"
                )
            rows[key] = values
    if not rows:
        raise ValueError(f"No measurements in {path}")
    return rows


def percent(value, reference):
    return 100 * (value - reference) / reference


def regressed(delta, metric):
    return delta > 5 if metric == "bits" else delta < -5


def change_range(changes, metric):
    low, high = min(changes), max(changes)
    if low == high == 0:
        return "Unchanged"
    if max(abs(low), abs(high)) < 0.05:
        return "<0.1%"
    flag = "⚠️ " if any(regressed(x, metric) for x in changes) else ""
    start, end = (f"{x:+.1f}%" if abs(x) >= 0.05 else "0%" for x in (low, high))
    return flag + (start if start == end else f"{start} to {end}")


def overview(label, rows, base):
    cells = []
    for i, metric in enumerate(METRICS):
        changes = [percent(values[i], base[key][i]) for key, values in rows.items()]
        cells.append(change_range(changes, metric))
    print(f"| {label} | {' | '.join(cells)} |")


def tables(rows, base):
    groups = {}
    for key in rows:
        groups.setdefault(key[1], []).append(key)
    for name, keys in groups.items():
        print(f"\n#### {name}\n")
        print("| Codec | Bits/value ↓ | Encode GB/s ↑ | Decode GB/s ↑ |")
        print("| --- | ---: | ---: | ---: |")
        best = [
            pick(rows[k][i] for k in keys) for i, pick in enumerate((min, max, max))
        ]
        for key in sorted(keys, key=lambda k: rows[k][0]):
            codec = CODECS.get(key[2], key[2])
            cells = []
            for i, value in enumerate(rows[key]):
                cell = f"{value:.2f}"
                if value == best[i]:
                    cell = f"**{cell}**"
                if base:
                    delta = percent(value, base[key][i])
                    if abs(delta) >= 1:
                        flag = "⚠️ " if regressed(delta, METRICS[i]) else ""
                        cell += f" ({flag}{delta:+.1f}%)"
                cells.append(cell)
            print(f"| {codec} | {' | '.join(cells)} |")


def averages(rows):
    groups = {}
    for (suite, _, codec), values in rows.items():
        groups.setdefault((suite, suite + "s", codec), []).append(values)
    return {
        key: tuple(statistics.geometric_mean(column) for column in zip(*group))
        for key, group in groups.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("head")
    parser.add_argument("base", nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--details", action="store_true")
    mode.add_argument("--overview", metavar="CPU")
    args = parser.parse_args()
    head = read_results(args.head)
    base = read_results(args.base) if args.base else {}
    if base and base.keys() != head.keys():
        raise ValueError("Base and PR must benchmark the same codecs and inputs")
    if args.details:
        print("\n<details><summary>Per-input measurements</summary>\n")
        tables(head, base)
        print("\n</details>")
    elif args.overview:
        if not base:
            parser.error("--overview requires a base measurement")
        overview(args.overview, averages(head), averages(base))
    else:
        tables(averages(head), averages(base))


if __name__ == "__main__":
    main()
