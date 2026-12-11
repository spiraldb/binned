<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# `binned` Wire Format

This document defines the exact byte and bit layout produced and consumed by the `binned` codec,
along with the host-container contract (such as Vortex `vortex.binned`) and extension rules.

> [!WARNING]
> **The format is not stable yet, and it may change.** While the wire format is under active
> development, releases carry a SemVer prerelease tag (`0.1.0-unstable.1`, `0.1.0-unstable.2`, …).
> Any `-unstable.N` release may change these bytes and break compatibility with earlier
> `-unstable.M` releases. Once frozen, the `-unstable.N` suffix will be dropped (`0.1.0` / `1.0.0`)
> and the [extension rules](#extension-rules) will govern all subsequent changes.

## Byte and bit order

- **Integers** (`raw_lane_offsets`, bin `lowers`, metadata fields) are **little-endian**.
- **Bit-packed remainder streams (`raw_bits`)** are **LSB-first**: bit `b` of a byte slice is
  `(bytes[b / 8] >> (b % 8)) & 1`. A remainder of `eb` bits (`0 <= eb <= 64`) is written into bits
  `bit_off .. bit_off + eb` of its lane; a remainder that crosses a byte boundary places its low
  bits in the remaining high bits of the current byte and continues at bit `0` of the next byte.
- Writers **zero** all unused high bits in the final byte of every lane and all `16` trailing slack
  bytes of `raw_bits`. Readers **ignore** unused high bits in the final byte of each lane.

## Overview

`binned` is a two-stream numeric codec embedded in a host container (for example Vortex
`vortex.binned`):

```text
Host container (e.g. Vortex `vortex.binned`)
┌─────────────────────────────────────────────────────────────────────────┐
│ Host metadata:                                                          │
│   offset (u32), block_size (u32), tz (u32),                             │
│   pow2_table (bool), lowers ([u64]), ebits ([u8]),                      │
│   has_validity (bool), features (u64)                                   │
├─────────────────────────────────────────────────────────────────────────┤
│ Stream 0 — `bin_ids` (host-encoded `u8` child, len = N)                 │
│   Per-row bin symbol in `0..num_bins` (typically coded with `pivco`).   │
├─────────────────────────────────────────────────────────────────────────┤
│ Buffer 0 — `raw_lane_offsets` (little-endian `u32`, 4B-aligned)         │
│   Empty when `N == 0` or `max_ebits == 0`.                              │
│   Otherwise `4 * num_blocks + 1` entries (`(4 * num_blocks + 1) * 4` B) │
│   [b0_l0, b0_l1, b0_l2, b0_l3, b1_l0, ..., end_off]                     │
├─────────────────────────────────────────────────────────────────────────┤
│ Buffer 1 — `raw_bits` (byte buffer)                                     │
│   Empty when `N == 0` or `max_ebits == 0`.                              │
│   Concatenated 4-lane per-block remainder bytes, followed by 16 zero B. │
└─────────────────────────────────────────────────────────────────────────┘
```

## Value bijections (ordered `u64` space)

Every typed value is mapped to a `u64` value `q` before binning, and reconstructed via the inverse
bijection after unpacking `q = lowers[b] + rem`:

| Type | Mode | Forward (`val -> q`) | Inverse (`q -> val`) | `tz` |
| :--- | :--- | :--- | :--- | :--- |
| `u8`, `u16`, `u32`, `u64` | `Pow2` or `Explicit` | `u64::from(x)` | `q as T` | `0` |
| `i8`, `i16`, `i32`, `i64` | `Pow2` (`x >= 0` only) | `x as u64` | `q as T` | `0` |
| `i8`, `i16`, `i32`, `i64` | `Explicit` (full range) | `(x as uN ^ SIGN_BIT_N) as u64` | `((q as uN) ^ SIGN_BIT_N) as iN` | `0` |
| `f16` (bits `b: u16`) | `Explicit` | `((b >> tz) ^ mask) as u64` | `((q as u16 ^ inv_mask) << tz)` | `0..=10` |
| `f32` (bits `b: u32`) | `Explicit` | `((b >> tz) ^ mask) as u64` | `f32::from_bits((q as u32 ^ inv_mask) << tz)` | `0..=23` |
| `f64` (bits `b: u64`) | `Explicit` | `(b >> tz) ^ mask` | `f64::from_bits((q ^ inv_mask) << tz)` | `0..=52` |

For IEEE-754 floats with `FloatQuant` trailing-zero shift `tz` (all values in the column must have
at least `tz` trailing zero mantissa bits; `width_mask = uN::MAX >> tz`, `top_bit = 1 << (N - 1 - tz)`):

- **Forward**: `mask = if (b as iN) < 0 { width_mask } else { top_bit }`.
- **Inverse**: `inv_mask = if (q & top_bit) == 0 { width_mask } else { top_bit }`.

This bijection is strictly order-preserving across all finite floats, `-0.0 < +0.0`, `±∞`, and NaN
bit patterns, enabling spine-walking range predicates directly on `bin_ids`.

## Bin tables

Two bin-table modes share the same `raw_lane_offsets` and `raw_bits` layout:

### 1. Implicit `Pow2` (`pow2_table == true`)

- Valid **only** for integer types with `tz == 0`.
- `lowers` and `ebits` MUST be empty in metadata (**0 bytes** of table overhead on the wire).
- Implicit 65-entry table covering `0..=u64::MAX`:
  - Bin `0`: `lower = 0`, `ebits = 0` (`{0}`)
  - Bin `1`: `lower = 1`, `ebits = 0` (`{1}`)
  - Bin `b` (`2 <= b <= 64`): `lower = 1u64 << (b - 1)`, `ebits = b - 1` (`[2^(b-1), 2^b - 1]`)
- `bin_ids` symbols MUST be in `0..=64` (and within the target integer width).

### 2. Explicit (`pow2_table == false`)

- `lowers` has length `num_bins` in `1..=256`, strictly increasing (`lowers[i] < lowers[i + 1]`).
- `ebits` has the same length `num_bins`, with each entry in `0..=64`.
- `max_ebits = max(ebits)`.
- Every valid row `i` satisfies `lowers[b] <= q < lowers[b] + 2^ebits[b]` where `b = bin_ids[i]`.

## Block and 4-way interleaved `raw_bits` layout

Rows are partitioned into independently decodable blocks of `block_size` rows (default `8,192`;
final block may have `1..=block_size` rows). When sliced by a host container, `offset`
(`0 <= offset < block_size`) gives the starting row within block `0`, and
`num_blocks = ceil((offset + len) / block_size)`.

### Empty / zero-extra-bits fast path

When `len == 0` or `max_ebits == 0`:

- `raw_lane_offsets` MUST be empty (`0` bytes).
- `raw_bits` MUST be empty (`0` bytes).
- Every row reconstructs directly as `q = lowers[bin_ids[i]]`.

### Non-empty `raw_bits` (`len > 0` and `max_ebits > 0`)

- `raw_lane_offsets` contains `4 * num_blocks + 1` little-endian `u32` byte offsets into
  `raw_bits`:
  - For block `b ∈ 0..num_blocks`, entries `4*b + 0 .. 4*b + 3` give the starting byte offsets of
    lanes `0, 1, 2, 3` of block `b`.
  - Entry `4 * num_blocks` is the exclusive end byte offset `end_off` of the final block's lane `3`.
  - Offsets MUST be monotonically non-decreasing: `0 <= off[0] <= off[1] <= ... <= end_off`.
- `raw_bits` has length `>= end_off + 16` (canonical writers emit `end_off + 16` bytes, with the
  final `16` bytes zeroed). The 16-byte trailing slack guarantees that branchless unaligned `u64`
  (for `max_ebits <= 57`) and `u128` (for `58 <= max_ebits <= 64`) loads never read past the end of
  `raw_bits`.
- Within a block of `blen` rows (`quads = blen / 4`):
  - For each quad `q ∈ 0..quads`, rows `4*q + k` (`k ∈ 0..4`) append `ebits[bin_ids[4*q + k]]`
    LSB-first bits of `rem = q_val - lowers[b]` to **lane `k`**.
  - Any trailing `blen % 4` rows (`0..3` rows at indices `4*quads .. blen`) append their remainders
    to **lane `0`** after quad `quads - 1`.
  - At the end of each block, each lane is rounded up to a whole byte (`ceil(lane_bits / 8)`), with
    unused high bits zeroed.

## Validation invariants

Readers MUST reject a buffer pair / metadata combination if any of the following fail:

1. `block_size == 0` or `offset >= block_size`.
2. `features != 0` (until feature bits are defined).
3. `pow2_table == true` on a float type, or with `tz != 0`, or with non-empty `lowers`/`ebits`.
4. `pow2_table == false` with `lowers.is_empty()`, `lowers.len() > 256`, `lowers.len() != ebits.len()`,
   non-strictly-increasing `lowers`, or any `ebits[i] > 64`.
5. `tz` exceeds the type's mantissa bit width (`0` for ints, `10` for `f16`, `23` for `f32`, `52`
   for `f64`).
6. `len > 0 && max_ebits > 0` with `raw_lane_offsets.len() != (4 * num_blocks + 1) * 4`,
   `raw_bits.len() < 16`, or any non-monotonic or out-of-bounds offset (`> raw_bits.len() - 16`).

## Extension rules

Once the `-unstable.N` suffix is removed:

- Existing `features == 0` payloads will remain readable forever.
- Any backwards-incompatible layout extension MUST set a new bit in the host's `features: u64`
  bitmask; readers that do not recognize a set bit MUST reject the payload.
- Host containers MUST ignore unknown trailing children beyond their declared child count.
