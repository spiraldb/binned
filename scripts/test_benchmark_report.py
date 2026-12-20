# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import json
import tempfile
import unittest
from pathlib import Path

from benchmark_report import comparison, medians, report
from paired_bench import ORDERS, paired_medians, parse_divan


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
    def test_matches_by_name_and_leaves_unpaired_results_unmarked(self):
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
            self.assertIn("1.00 → 1.05 (+5.0%) | 1.00 → 1.06 (+6.0%)", table)
            self.assertIn("1.00 → 0.90 (-10.0%) | 1.00 → 0.80 (-20.0%)", table)
            self.assertIn("2.00 → 1.00 (-50.0%)", table)
            self.assertIn("3.00 (new)", table)
            self.assertIn("1.00 (removed)", table)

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
        return {"groups": [
            {"order": order, "runs_us": [
                {"decode": 100 if side == "A" else 100 + change}
                for side in order
            ]}
            for order, change in zip(ORDERS, changes)
        ]}

    def test_rejects_incomplete_group_or_bad_divan_output(self):
        with self.assertRaises(ValueError):
            paired_medians(self.groups([1] * 11))
        row = "╰─ decode  1 µs │ 2 µs │ 1500 ns │ 1.6 µs │ 100 │ 100"
        self.assertEqual(parse_divan(row), {"decode": 1.5})
        for value in ["", row.replace("1500", "nan"), row + "\n" + row]:
            with self.assertRaises(ValueError):
                parse_divan(value)

    def test_time_color_requires_nine_matching_groups_and_matching_medians(self):
        self.assertIn("🟢 -2.0%", comparison(100, 98, [0.98] * 9 + [1.01] * 3))
        self.assertIn("🔴 +2.0%", comparison(100, 102, [1.02] * 9 + [0.99] * 3))
        self.assertIn("(+4.0%)", comparison(100, 104, [1.04] * 8 + [0.98] * 4))
        self.assertIn("(+1.0%)", comparison(100, 101, [1.01] * 12))
        self.assertIn("(-2.0%)", comparison(100, 98, [1.03] * 9 + [0.90] * 3))

    def test_paired_runs_use_the_existing_numeric_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for feature, changes in [
                ("x86_v4", [-2, 5] * 6),
                ("x86_v3", [0] * 11 + [400]),
                ("neon", [-7] * 12),
                ("sve", [6] * 12),
            ]:
                directory = root / f"codspeed-{feature}"
                write_profile(directory, "base", {"decode": 1000})
                write_profile(directory, feature, {"decode": 1500})
                (directory / "paired.json").write_text(json.dumps(self.groups(changes)))
            table = report(root)
            self.assertEqual(table.count("| Benchmark |"), 1)
            self.assertIn(
                "| `decode` | 100.00 → 101.50 (+1.5%) | 100.00 → 100.00 (+0.0%) | "
                "100.00 → 93.00 (🟢 -7.0%) | 100.00 → 106.00 (🔴 +6.0%) |",
                table,
            )
            self.assertNotIn("1.00 → 1.50", table)


class UnpairedTests(unittest.TestCase):
    def test_one_sided_benchmarks_and_base_harness_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for feature in ("x86_v4", "x86_v3", "neon", "sve"):
                directory = root / f"codspeed-{feature}"
                write_profile(directory, "base", {"decode": 1000})
                write_profile(directory, feature, {"decode": 1000})
                data = PairedTests.groups([0] * 12)
                data["pr_only_us"] = {"narrow": 30.0}
                data["base_only_us"] = {"gone": 20.0}
                if feature == "neon":
                    data["base_harness"] = "base"
                (directory / "paired.json").write_text(json.dumps(data))
            table = report(root)
            self.assertIn("| `narrow` | 30.00 (new) |", table)
            self.assertIn("| `gone` | 20.00 (removed) |", table)
            self.assertIn("on neon and ran its own", table)
