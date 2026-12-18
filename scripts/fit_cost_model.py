#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Fit binned decode ns per term from cost TSVs. Requires NumPy."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

# Initial ns/unit for unobserved or weakly identified features, in Rust TERMS order.
# fmt: off
PRIORS = {
    "m3": [.15, .60, 1.1, .24, .75, 1.25, .09, .01, .25, .10, .05,
           8, 25, 1, .003, .002, .001, .008, .07, 6, 0,
           0.33, 0.41, 0.092, 0.22, 0.28, 0.45, 0.046, 0.13, 5, .09, .33, .34, .115, 0],
    "neon": [.30, .92, 1.6, .48, 1.16, 1.9, .09, .01, .25, .10, .10,
             12, 40, 1, .003, .002, .001, .018, .04, 8, 0,
             0.9262, 1.187, 0.21, 0.48, 0.6, 1.0, 0.12, 0.15, 8, .12, .9262, 1.187, .2806, 0],
    "x86_v3": [.25, .78, 1.35, .45, .93, 1.45, .1, .02, 0, 0, .12,
               8, 0, 1, .001, .001, .001, .018, 0, 0, 1.1,
               0.0, 0.0, 0.2, 0.42, 0.53, 0.9, 0.12, 0.15, 0, 0, 0, 0, .25, 0],
    "x86_v4": [.20, .54, .83, .38, .88, .90, .1, .09, 0, 0, .03,
               8, 0, 1, .002, .001, .001, .015, 0, 0, .76,
               0.0, 0.0, 0.16, 0.3, 0.4, 0.7, 0.1, 0.13, 0, 0, 0, 0, .2, .8737],
}
# fmt: on


HOLDOUT = {
    "real/hits.EventTime",
    "real/hits.RegionID",
    "real/hits.SearchPhrase.dict",
    "real/taxi.fare_amount",
    "real/taxi.trip_distance",
}


def read(path):
    with path.open() as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def fit(x, y, prior):
    # Relative least squares with ridge shrinkage towards one multiplier per prior.
    # Iteratively downweight timing outliers and keep rates nonnegative.
    a = x * prior / y[:, None]
    w = np.ones(len(prior))
    strength = len(y) * 0.0002
    for _ in range(5):
        weight = 1 / np.maximum(1, np.abs(a @ w - 1) / 0.10)
        gram = (a.T * weight) @ a + strength * np.eye(len(w))
        rhs = a.T @ weight + strength
        for _ in range(1000):
            old = w.copy()
            for i in range(len(w)):
                w[i] = max(0.05, w[i] + (rhs[i] - gram[i] @ w) / gram[i, i])
            if np.max(abs(w - old)) < 1e-8:
                break
    return w * prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PRIORS)
    parser.add_argument("samples", type=Path, nargs="+")
    parser.add_argument("--ci", type=Path, help="bench-all head.tsv for this CPU")
    parser.add_argument(
        "--median-repeats",
        action="store_true",
        help="collapse repeat timings of the same layout to one median per case",
    )
    parser.add_argument(
        "--ghz",
        type=float,
        help="fit measured binned cycles divided by a reference clock in GHz",
    )
    args = parser.parse_args()
    if args.ghz is not None:
        if args.ci or not np.isfinite(args.ghz) or args.ghz <= 0:
            parser.error(
                "--ghz requires a positive finite frequency and local measurements"
            )
    ci = {}
    if args.ci:
        ci = {r["input"]: r for r in read(args.ci) if r["codec"] == "binned-raw"}
    rows = {}
    timings = defaultdict(list)
    caches = set()
    native = "neon" if args.profile == "m3" else args.profile
    for path in args.samples:
        for r in read(path):
            key = r["input"]
            if r["profile"] != args.profile:
                raise ValueError(f"wrong profile for {key}")
            if not args.ci and r["backend"] != native:
                raise ValueError(f"wrong decoder backend for {key}, check RUSTFLAGS")
            if key.startswith("search/"):
                raise ValueError("fit independent samples without --search")
            caches.add(r["cache"])
            if args.ci:
                ref = ci[key]
                if int(r["rows"]) != 262144 or float(ref["bits"]) != float(
                    r["raw_bpv"]
                ):
                    raise ValueError(f"CI layout mismatch for {key}")
                r["actual_ns"] = 8 * int(r["rows"]) / float(ref["decode"])
            if key in rows:
                if not args.median_repeats:
                    raise ValueError(f"duplicate case {key}")
                ignored = {
                    "actual_ns",
                    "predicted_ns",
                    "ape",
                    "encode_ns",
                    "binned_decode_cycles",
                    "binned_decode_instructions",
                }
                first = rows[key]
                if r.keys() != first.keys() or any(
                    r[k] != first[k] for k in r.keys() - ignored
                ):
                    raise ValueError(f"inconsistent repeated layout for {key}")
            ns = float(r["actual_ns"])
            if args.ghz is not None:
                cycles = r.get("binned_decode_cycles")
                if not cycles or cycles == "NA":
                    raise ValueError(f"missing binned cycle count for {key}")
                ns = float(cycles) / args.ghz
            if not np.isfinite(ns) or ns <= 0:
                raise ValueError(f"invalid time for {key}")
            timings[key].append(ns)
            rows[key] = r

    if len(caches) > 1:
        raise ValueError("mixed cache sizes")

    # Keep every output and width of a kernel table size on the same side.
    def held_out(key):
        parts = key.split("/")
        if key.startswith("grid/"):
            return int(parts[1]) % 5 == 0
        if key.startswith("kernels/"):
            return int(parts[3]) in (9, 65)
        return key in HOLDOUT

    # Never split a real column between the fit and its evaluation.
    test = np.array([held_out(k) for k in rows])
    if not test.any() or test.all():
        raise ValueError("need both training and held-out cases")
    names = list(next(iter(rows.values())))
    terms = names[names.index("int_zero") :]
    if len(terms) != len(PRIORS[args.profile]):
        raise ValueError("outdated cost features, regenerate samples with this decoder")
    x = np.array([[float(r[k]) for k in terms] for r in rows.values()])
    y = np.array([median(timings[key]) for key in rows])
    if not np.all(np.isfinite(x)):
        raise ValueError("invalid measurements")
    rates = fit(x[~test], y[~test], np.array(PRIORS[args.profile]))
    for label, mask in [("train", ~test), ("held out", test)]:
        errors = abs(x[mask] @ rates / y[mask] - 1) * 100
        print(
            f"{label} n={len(errors)} median={np.median(errors):.2f}% "
            f"p90={np.percentile(errors, 90):.2f}% mean={np.mean(errors):.2f}%",
            file=sys.stderr,
        )
    print(" ".join(f"{v:.6g}" for v in rates))


if __name__ == "__main__":
    main()
