# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from bench_all_report import cell, load_runs, report


class ReportTests(unittest.TestCase):
    def test_marks_only_consistent_throughput_changes(self):
        base = [100] * 6
        self.assertEqual(cell([102] * 5 + [90], base, size=False), "102.00 (🟢 +2.0%)")
        self.assertEqual(cell([97] * 4 + [110] * 2, base, size=False), "97.00 (-3.0%)")
        self.assertEqual(cell([98] * 6, base, size=False), "98.00 (🔴 -2.0%)")
        self.assertEqual(cell([99], [100], size=True), "99.00 (🟢 -1.00%)")
        self.assertEqual(cell([101], [100], size=True), "101.00 (🔴 +1.00%)")

    def test_ratios_are_paired_before_taking_the_median(self):
        self.assertEqual(cell([2, 3, 4], [1, 3, 2], size=False), "3.00 (+100.0%)")

    def test_rejects_changed_sizes_missing_rows_and_bad_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            header = "suite\tinput\tcodec\tbits\tencode\tdecode\n"
            row = "Float\treal/taxi\tbinned-raw\t8\t2\t3\n"
            a.write_text(header + row)
            for invalid in ("", row * 2, row.replace("8", "9"), row.replace("2", "nan"),
                            row.replace("taxi", "other"), row.replace("3", "0")):
                b.write_text(header + invalid)
                with self.assertRaises(ValueError):
                    load_runs([a, b])

    def test_groups_real_and_synthetic_inputs_separately(self):
        run = {
            ("Float", "real/a"): (8, 2, 1),
            ("Float", "real/b"): (2, 8, 4),
            ("Float", "synth/c"): (1, 1, 1),
        }
        with redirect_stdout(io.StringIO()) as output:
            report("NEON", [run], [])
        self.assertEqual(output.getvalue().splitlines(), [
            "| NEON | real float | 4.00 | 4.00 | 2.00 |",
            "| NEON | synth float | 1.00 | 1.00 | 1.00 |",
        ])
        for base in ([run, run], [{}]):
            with self.assertRaises(ValueError):
                report("NEON", [run], base)
