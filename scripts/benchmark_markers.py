# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

"""Highlight a timing change only when at least 75% of comparisons agree."""

import math


def timing_marker(ratio, ratios, *, lower_is_better):
    if not ratios:
        return ""
    required = math.ceil(0.75 * len(ratios))
    if ratio >= 1.02 and sum(r >= 1.02 for r in ratios) >= required:
        return "🔴 " if lower_is_better else "🟢 "
    if ratio <= 0.98 and sum(r <= 0.98 for r in ratios) >= required:
        return "🟢 " if lower_is_better else "🔴 "
    return ""
