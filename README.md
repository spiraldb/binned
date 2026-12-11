# binned

`no_std` + `alloc` Rust implementation of unified **Pow2** and **DP-learned** binned numeric compression with 4-way interleaved branchless bitpacking.

## Overview

`binned` splits a numeric column (integers `u8..u64`, `i8..i64` or IEEE-754 floats `f16`/`f32`/`f64`) into:

1. **Per-row `u8` bin IDs** (`0..256`), ready for any byte entropy coder (e.g. [`pivco`](https://github.com/spiraldb/pivco), rANS, or Zstd).
2. **4-way interleaved remainder `raw_bits`** in independently decodable blocks (default `8,192` rows) with per-block 4-lane `u32` byte offsets (`raw_lane_offsets`) for `O(1)` block seeking.

Two bin-table modes share the exact same remainder layout:

- **Implicit `Pow2` bins** (`0, 1, 2..3, 4..7, ...`): zero bin-table metadata overhead, `O(1)` `leading_zeros` encoding for non-negative integers.
- **DP-learned `Explicit` bins**: sampled dynamic programming picks up to 256 contiguous variable-width `[lower, lower + 2^ebits)` bins with zero patches, supporting arbitrary signed integers and floats with `FloatQuant` trailing-zero shift (`tz`).

On little-endian AArch64, Pow2 encoding uses NEON for values below `2^29`.
SVE packs all four lanes together when vectors are at least 256 bits wide;
128-bit SVE uses the NEON path. Select SVE with `-C target-feature=+sve`, or enable
`std` for runtime detection. Both paths preserve the scalar byte layout.

See [`FORMAT.md`](FORMAT.md) for the exact byte and bit layout specification.

## License

Apache-2.0
