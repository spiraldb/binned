#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

# Run after bench-all has set up the benchmark host and results directory.
set -euo pipefail
export BENCH_MAX_CPUS=1
case "$(uname -m)" in
    x86_64) profiles=(x86_v3 x86_v4) ;;
    aarch64) profiles=(neon) ;;
    *) echo "Unsupported benchmark host" >&2; exit 1 ;;
esac

for profile in "${profiles[@]}"; do
    case "$profile" in
        x86_v3) export RUSTFLAGS="-C target-cpu=x86-64-v3" ;;
        x86_v4) export RUSTFLAGS="-C target-cpu=x86-64-v4" ;;
        neon) export RUSTFLAGS="-C target-feature=+neon,-sve" ;;
    esac
    cargo build --locked --release --no-default-features --example cost
    run=(bash scripts/bench-taskset.sh target/release/examples/cost --profile "$profile")
    if [[ "$SAMPLES" != 0 ]]; then
        prefix="results/$profile-cost"
        "${run[@]}" --seed "$SEED" --skip "$SKIP" --count "$SAMPLES" > "$prefix-grid.tsv"
        "${run[@]}" --kernels > "$prefix-kernels.tsv"
        python3 scripts/fit_cost_model.py "$profile" "$prefix-grid.tsv" "$prefix-kernels.tsv" > "$prefix.rates"
        "${run[@]}" --rates "$prefix.rates" --data "$BINNED_BENCH_DATA" --search 1.5 > "$prefix-real.tsv"
    fi
    if [[ "${COMPARE_LAYOUTS:-false}" == true ]]; then
        prefix="results/$profile-layouts"
        "${run[@]}" --layouts --data "$BINNED_BENCH_DATA" --rounds 15 > "$prefix.tsv"
        "${run[@]}" --layouts --exceptions > "$prefix-exceptions.tsv"
        "${run[@]}" --tables --data "$BINNED_BENCH_DATA" --rounds 12 > "$prefix-tables.tsv"
        python3 scripts/layout_report.py --prefix real/ "$prefix.tsv" > "$prefix-summary.tsv"
    fi
done
