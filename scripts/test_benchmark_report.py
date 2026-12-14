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
