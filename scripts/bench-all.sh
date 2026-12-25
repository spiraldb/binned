#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

# Run every instruction set on one CPU. Finish every build before timing.
set -euo pipefail

case "$(uname -m)" in
    x86_64) targets=(x86_v4 x86_v3 x86_64) ;;
    aarch64) targets=(NEON SVE) ;;
    *) echo "Unsupported benchmark host" >&2; exit 1 ;;
esac

sides=(head)
if [[ "$GITHUB_EVENT_NAME" == pull_request ]]; then
    sides+=(base)
    git worktree add --detach "$RUNNER_TEMP/base" HEAD^1
    # Both revisions must run the same driver, including input generation.
    mv "$RUNNER_TEMP/base/examples" "$RUNNER_TEMP/base-examples"
    cp -R examples "$RUNNER_TEMP/base/examples"
    git rev-parse HEAD^1 > base-sha
fi

build() {
    local side=$1
    if [[ "$side" == base ]]; then cd "$RUNNER_TEMP/base"; fi
    for target in "${targets[@]}"; do
        local features=()
        case "$target" in
            # The AVX-512 unpackers also need VBMI and VBMI2 (Ice Lake and Zen 4 onward).
            x86_v4) export RUSTFLAGS="-C target-cpu=x86-64-v4 -C target-feature=+avx512vbmi,+avx512vbmi2" ;;
            x86_v3) export RUSTFLAGS="-C target-cpu=x86-64-v3" ;;
            # What a crate gets with no compiler flags: baseline x86-64, with `std` detecting
            # the decode kernels at run time.
            x86_64) export RUSTFLAGS=""; features=(--features std) ;;
            NEON) export RUSTFLAGS="-C target-feature=+neon,-sve" ;;
            SVE) export RUSTFLAGS="-C target-feature=+sve" ;;
        esac
        if [[ "$side" == head ]]; then
            cargo test --locked --release --no-default-features "${features[@]}" --lib pack::decode::tests
        fi
        cargo build --locked --release --no-default-features "${features[@]}" --example compare
        cp target/release/examples/compare "$RUNNER_TEMP/$side-$target"
    done
}

# Each host has eight vCPUs. Leave four for each concurrent Cargo build.
export CARGO_BUILD_JOBS=4
build head &
head_pid=$!
if [[ "${#sides[@]}" == 2 ]]; then (build base); fi
wait "$head_pid"

sudo bash scripts/setup-benchmark.sh
export BENCH_MAX_CPUS=1
mkdir results
for i in {1..6}; do
    for target in "${targets[@]}"; do
        for side in "${sides[@]}"; do
            echo "Run $i: $target $side"
            bash scripts/bench-taskset.sh "$RUNNER_TEMP/$side-$target" --binned-only --tsv \
                > "results/$target-$side-$i.tsv"
        done
    done
    # Each build goes first three times, and each target equally often.
    targets=("${targets[@]:1}" "${targets[0]}")
    if [[ "${#sides[@]}" == 2 ]]; then sides=("${sides[1]}" "${sides[0]}"); fi
done

for target in "${targets[@]}"; do
    args=(--label "$target" results/"$target"-head-*.tsv)
    if [[ "${#sides[@]}" == 2 ]]; then args+=(--base results/"$target"-base-*.tsv); fi
    python3 scripts/bench_all_report.py "${args[@]}" >> report.md
    python3 scripts/bench_all_report.py "${args[@]}" --details >> details.md
done
