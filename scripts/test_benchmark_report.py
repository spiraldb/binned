# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import json
import tempfile
import unittest
from pathlib import Path

from benchmark_report import medians, report


def write_profile(directory, feature, times):
    results = directory / "profile.test.out" / "results"
    results.mkdir(parents=True, exist_ok=True)
    profile = {
        "instrument": {"type": "walltime"},
        "benchmarks": [
            {"name": f"{name}_{feature}", "stats": {"median_ns": ns}}
            for name, ns in times.items()
        ],
    }
    (results / f"{feature}.json").write_text(json.dumps(profile))


class ReportTests(unittest.TestCase):
    def test_matches_by_name_and_flags_only_regressions_over_five_percent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for feature, time in [
                ("x86_v4", 1050), ("x86_v3", 1060), ("neon", 900), ("sve", 800)
            ]:
                directory = root / f"codspeed-{feature}"
                write_profile(
                    directory,
                    "base",
                    {"decode": 1000, "encode": 2000, "old": 1000},
                )
                write_profile(
                    directory, feature, {"encode": 1000, "decode": time, "new": 3000}
                )
            table = report(root)
            self.assertIn("1.00 → 1.05 | +5.0% | 1.00 → 1.06 | ⚠️ +6.0%", table)
            self.assertIn("1.00 → 0.90 | -10.0% | 1.00 → 0.80 | -20.0%", table)
            self.assertIn("2.00 → 1.00 | -50.0%", table)
            self.assertIn("3.00 | new", table)
            self.assertIn("1.00 | removed", table)

    def test_missing_or_invalid_measurements_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                medians(root, "neon")
            write_profile(root, "neon", {"encode": 0})
            with self.assertRaises(ValueError):
                medians(root, "neon")


class PairedTests(unittest.TestCase):
    @staticmethod
    def groups(changes):
        from paired_bench import ORDERS

        return {"groups": [
            {"order": order, "runs_us": [
                {"decode": 100 if side == "A" else 100 + change}
                for side in order
            ]}
            for order, change in zip(ORDERS, changes)
        ]}

    def test_direction_threshold_and_order(self):
        from paired_bench import summarize

        for changes, label in [
            ([-7] * 12, "-7.0%"),
            ([5] * 12, "+5.0%"),
            ([6] * 10 + [-1] * 2, "⚠️ +6.0%"),
            ([0] * 11 + [400], "mixed"),
            ([-2, 5] * 6, "order split"),
            ([1, -1, -1, 1] * 3, "mixed"),
        ]:
            self.assertEqual(summarize(self.groups(changes))["decode"][0], label)

    def test_rejects_incomplete_group_or_bad_divan_output(self):
        from paired_bench import parse_divan, summarize

        with self.assertRaises(ValueError):
            summarize(self.groups([1] * 11))
        row = "╰─ decode  1 µs │ 2 µs │ 1500 ns │ 1.6 µs │ 100 │ 100"
        self.assertEqual(parse_divan(row), {"decode": 1.5})
        for value in ["", row.replace("1500", "nan"), row + "\n" + row]:
            with self.assertRaises(ValueError):
                parse_divan(value)

    def test_paired_summary_and_single_run_details(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for feature in ("x86_v4", "x86_v3", "neon", "sve"):
                directory = root / f"codspeed-{feature}"
                write_profile(directory, "base", {"decode": 1000})
                write_profile(directory, feature, {"decode": 1500})
                (directory / "paired.json").write_text(json.dumps(self.groups([2] * 12)))
            table = report(root)
            self.assertIn("| `decode` | +2.0% | +2.0% | +2.0% | +2.0% |", table)
            self.assertIn("+2.00% to +2.00%", table)
            self.assertIn("1.00 → 1.50", table)
