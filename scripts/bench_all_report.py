# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Render the end-to-end compare example's TSV for bench/all."""

import argparse
import csv
import math
import statistics

METRICS = ("bits", "encode", "decode")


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


def table(rows, base):
    smallest = {}
    for (_, name, _), (bits, _, _) in rows.items():
        smallest[name] = min(bits, smallest.get(name, math.inf))
    print("| Input | Codec | Bits/value | Encode GB/s | Decode GB/s |")
    print("| --- | --- | ---: | ---: | ---: |")
    for key, values in rows.items():
        _, name, codec = key
        cells = []
        for i, value in enumerate(values):
            cell = f"{value:.2f}"
            if base:
                previous = base[key][i]
                delta = 100 * (value - previous) / previous
                regression = delta > 5 if i == 0 else delta < -5
                flag = "⚠️ " if regression else ""
                cell = f"{flag}{previous:.2f} → {cell} ({delta:+.1f}%)"
            if i == 0 and value == smallest[name]:
                cell = f"**{cell}**"
            cells.append(cell)
        print(f"| {name} | `{codec}` | {' | '.join(cells)} |")


def averages(rows):
    groups = {}
    for (suite, _, codec), values in rows.items():
        groups.setdefault((suite, suite, codec), []).append(values)
    return {
        key: tuple(statistics.geometric_mean(column) for column in zip(*group))
        for key, group in groups.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("head")
    parser.add_argument("base", nargs="?")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    head = read_results(args.head)
    base = read_results(args.base) if args.base else {}
    if base and base.keys() != head.keys():
        raise ValueError("Base and PR must benchmark the same codecs and inputs")
    if args.details:
        print("\n<details><summary>Per-input measurements</summary>\n")
        table(head, base)
        print("\n</details>")
        return

    print("Geometric means across inputs. **Bold** marks the smallest size per suite.")
    if base:
        print("Base → PR. ⚠️ marks size increases or throughput drops over 5%.")
    print()
    table(averages(head), averages(base))


if __name__ == "__main__":
    main()
