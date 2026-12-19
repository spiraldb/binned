# simd-lanes (experiment)

AVX2 and AVX-512 decoders for the 4-lane remainder layout of format v1, with a benchmark
that checks every kernel's output against the input before timing it. These are not used by
the `binned` crate yet; this directory exists to measure them on CI hardware first.

- `src/lib.rs`: datasets (u16 / u32 / u64, Pow2 and Explicit tables, 2 to 211 bins, one column
  with 64-bit remainders) and a reference packer for the layout.
- `src/kernels/four_lane/`: the kernels. Design notes and results are in
  `src/kernels/four_lane.md`.
- `src/bin/bench.rs`: verify, then time (min of N runs, ns per row). Exits non-zero on any
  wrong value.

```bash
cargo run --release --bin bench -- [filter] [--quick]
```

The release build targets the host CPU, so LLVM uses AVX-512 encodings inside the AVX2
kernels. AVX2 numbers therefore come from an AVX2-only build:

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" CARGO_TARGET_DIR=target/v3 cargo run --release --bin bench
```

The `Benchmark SIMD lanes` workflow runs both builds on Intel and AMD AVX-512 machines.
