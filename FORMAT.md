<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
-->

# `binned` Wire Format

This document defines **format v1**: the exact byte and bit layout produced and consumed by the
`binned` codec, along with the host-container contract (such as Vortex `vortex.binned`) and
extension rules.

> [!WARNING]
> **Format v1 is defined but not frozen yet.** This document, together with the test vectors in
> [`tests/fixtures/v1`](tests/fixtures/v1), defines it, and the crate's reader and writer follow
> it. Until it is frozen, any `-unstable.N` release may still change these bytes. A change to
> the format updates this document and regenerates the vectors in the same pull request, so the
> diff shows exactly which bytes moved. Once frozen, the [extension rules](#extension-rules)
> govern every later change.

The crate exposes the format through `binned::format`: `ValueType`, `TableKind` and `Layout` hold
the wire discriminants, `BinnedParts::validate` checks every structural rule below, and
`Validated::check_values` checks the per-row rules.

Every diagram below is also collected in an
[illustrated guide](https://spiraldb.github.io/binned/format-v1.html)
([source](docs/format-v1.html)), whose playground encodes your own values in the browser.
`scripts/format_diagrams.py` generates the diagrams and the page. The playground's encoder,
`docs/format-v1.js`, reproduces every test vector (`scripts/check_format_js.mjs`). The diagrams
follow one real example: seven `u64` values under the `Pow2` table with block size `8`.

![Seven values split into bin IDs and remainder bits, then stored as metadata, bin_ids, raw_lane_offsets and raw_bits](docs/format-v1/example.svg)


## Byte and bit order

- **Integers** (`raw_lane_offsets`, bin `lowers`, metadata fields) are **little-endian**.
- **Bit-packed remainder streams (`raw_bits`)** are **LSB-first**: bit `b` of a byte slice is
  `(bytes[b / 8] >> (b % 8)) & 1`. A remainder of `eb` bits (`0 <= eb <= 64`) is written into bits
  `bit_off .. bit_off + eb` of its lane; a remainder that crosses a byte boundary places its low
  bits in the remaining high bits of the current byte and continues at bit `0` of the next byte.
- Writers **zero** all unused high bits in the final byte of every lane and all `16` trailing slack
  bytes of `raw_bits`. Readers **ignore** unused high bits in the final byte of each lane.

![Lane 0's first byte 0x4d holds four remainders, written low bit first](docs/format-v1/bit-order.svg)

## Overview

`binned` is a two-stream numeric codec embedded in a host container (for example Vortex
`vortex.binned`):

```text
Host container (e.g. Vortex `vortex.binned`)
┌─────────────────────────────────────────────────────────────────────────┐
│ Format metadata:                                                        │
│   value_type (u8), table (u8), layout (u8), block_size (u32),           │
│   tz (u8), features (u64), lowers ([u64]), ebits ([u8])                 │
│ Host-only metadata (outside this format):                               │
│   offset, len, has_validity                                             │
├─────────────────────────────────────────────────────────────────────────┤
│ Stream 0 — `bin_ids` (host-encoded `u8` child, len = N)                 │
│   Per-row bin symbol in the table.                                      │
├─────────────────────────────────────────────────────────────────────────┤
│ Buffer 0 — `raw_lane_offsets` (little-endian `u32`, 4B-aligned)         │
│   Empty when `N == 0` or `max_ebits == 0`.                              │
│   Otherwise `4 * num_blocks + 1` entries (`(4 * num_blocks + 1) * 4` B) │
│   [b0_l0, b0_l1, b0_l2, b0_l3, b1_l0, ..., end_off]                     │
├─────────────────────────────────────────────────────────────────────────┤
│ Stream 1 — `raw_bits` (host-encoded `u8` child)                         │
│   Empty when `N == 0` or `max_ebits == 0`.                              │
│   Concatenated 4-lane per-block remainder bytes, followed by 16 zero B. │
└─────────────────────────────────────────────────────────────────────────┘
```

`bin_ids` and `raw_bits` are child arrays of the host, so the host may store either one with a
further encoding (for example, compress the remainder bytes). The format defines only the bytes
they decode to. `raw_lane_offsets` is a plain buffer, read directly for block seeking.

## Metadata

![Metadata fields with their wire types](docs/format-v1/metadata.svg)

| Field | Wire type | Values |
| :--- | :--- | :--- |
| `value_type` | `u8` | `0` `u8`, `1` `u16`, `2` `u32`, `3` `u64`, `4` `i8`, `5` `i16`, `6` `i32`, `7` `i64`, `8` `f16`, `9` `f32`, `10` `f64` |
| `table` | `u8` | `0` implicit `Pow2`, `1` `Explicit` |
| `layout` | `u8` | `0` `Interleaved4` (the layout below) |
| `block_size` | `u32` | Rows per block: a positive multiple of `4`. Writers default to `8,192`. |
| `tz` | `u8` | `FloatQuant` trailing-zero shift: `0` for integers, `0..=10` for `f16`, `0..=23` for `f32`, `0..=52` for `f64` |
| `features` | `u64` | Must be `0` in v1 |
| `lowers` | `[u64]` | Explicit bin lower bounds; empty for `Pow2` |
| `ebits` | `[u8]` | Explicit bin remainder widths; empty for `Pow2` |

Readers reject any `value_type`, `table` or `layout` value not listed here. The host chooses how
to serialize these fields (for example as protobuf enums and integers), but it must preserve
every value exactly.

`N` is the number of rows, `bin_ids.len()`. `bin_ids` starts at the first row of block `0`. The
format does not slice: see [Host slicing and validity](#host-slicing-and-validity).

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
bit patterns, enabling spine-walking range predicates directly on `bin_ids`. Every NaN payload is
preserved exactly; writers do not canonicalize NaN.

`q` is an unsigned integer of `ordered_bits = bit_width(value_type) - tz` bits, so
`q <= max_ordered = 2^ordered_bits - 1`.

![Positive floats move to the top half of the ordered space; negative floats reverse into the bottom half](docs/format-v1/float-order.svg)

![Signed integers in Explicit tables flip the sign bit, so negative values sort first](docs/format-v1/signed-order.svg)

![Floats drop tz trailing zero mantissa bits before the bijection](docs/format-v1/float-tz.svg)

## Bin tables

Two bin-table kinds share the same `raw_lane_offsets` and `raw_bits` layout. A row with bin
`b` decodes to `q = lowers[b] + rem`, where `rem` is its `ebits[b]`-bit remainder.

### 1. Implicit `Pow2` (`table == 0`)

- Valid **only** for integer types with `tz == 0`.
- `lowers` and `ebits` MUST be empty in metadata (**0 bytes** of table overhead on the wire).
- Signed types hold only non-negative values.
- Implicit 65-entry table covering `0..=u64::MAX`:
  - Bin `0`: `lower = 0`, `ebits = 0` (`{0}`)
  - Bin `1`: `lower = 1`, `ebits = 0` (`{1}`)
  - Bin `b` (`2 <= b <= 64`): `lower = 1u64 << (b - 1)`, `ebits = b - 1` (`[2^(b-1), 2^b - 1]`)
- `bin_ids` symbols MUST be at most `W` for an unsigned type of `W` bits, and at most `W - 1`
  for a signed type of `W` bits.

![The implicit Pow2 table: bin b holds 2^(b-1) to 2^b - 1 with b - 1 remainder bits](docs/format-v1/pow2-table.svg)

### 2. `Explicit` (`table == 1`)

- `lowers` has length `num_bins` in `1..=256`, strictly increasing (`lowers[i] < lowers[i + 1]`).
- Every `lowers[i] <= max_ordered`.
- `ebits` has the same length `num_bins`, with each entry in `0..=ordered_bits`.
- `bin_ids` symbols MUST be in `0..num_bins`.
- Every row `i` with `b = bin_ids[i]` satisfies `lowers[b] <= q < lowers[b] + 2^ebits[b]`
  with no overflow past `u64::MAX`, `q <= max_ordered`, and `q < lowers[b + 1]` when `b + 1 < num_bins`.
  So bin `b` holds exactly the values in `[lowers[b], lowers[b + 1])`: a value's bin is the
  last bin whose lower bound is at most the value. The width `2^ebits[b]` may reach past
  `lowers[b + 1]`, and a bin may hold no rows.
- Tables are not canonical. Readers accept any table that meets these rules, so writers may
  change how they learn bins without changing the format.

![Explicit bins: a bin's width may reach past the next lower bound, but each value belongs to the last bin whose lower bound is at most the value](docs/format-v1/explicit-table.svg)

## Block and 4-way interleaved `raw_bits` layout

Rows are partitioned into independently decodable blocks of `block_size` rows (a positive
multiple of `4`, default `8,192`). The final block may have `1..=block_size` rows, so only the
final block can end in a partial quad. `num_blocks = ceil(N / block_size)`. A row's width is
`w(i) = ebits[bin_ids[i]]`.

![23 rows in blocks of 8: rows go round lanes 0 to 3, and rows after the last full quad go to lane 0](docs/format-v1/blocks-and-lanes.svg)

### Remainder streams: empty or present

`raw_lane_offsets` and `raw_bits` are either both empty or both present.

- **Empty**: every row has `w(i) == 0` and reconstructs as `q = lowers[bin_ids[i]]`. Required
  when `N == 0`.
- **Present**: `N > 0`, with the layout below. Allowed even when every row has `w(i) == 0`.

Writers may choose either form whenever every row has width `0`. The crate's `Pow2` writer
omits the streams when no row has remainder bits. Its `Explicit` writer omits them only when
every bin in the table has width `0`.

![Remainder streams are both empty or both present](docs/format-v1/buffers.svg)

### Present streams

- `raw_lane_offsets` contains `4 * num_blocks + 1` little-endian `u32` byte offsets into
  `raw_bits`:
  - For block `b ∈ 0..num_blocks`, entries `4*b + 0 .. 4*b + 3` give the starting byte offsets of
    lanes `0, 1, 2, 3` of block `b`.
  - Entry `4 * num_blocks` is the exclusive end byte offset `end_off` of the final block's lane `3`.
  - Lanes are contiguous: `off[0] == 0`, and each entry equals the previous entry plus the
    previous lane's length in bytes. A lane's length is exactly `ceil(lane_bits / 8)`, where
    `lane_bits` is the sum of `w(i)` over the lane's rows.
  - Offsets are therefore fully determined by `bin_ids` and the table. They exist for `O(1)`
    block seeking, and `raw_bits` (excluding slack) is limited to `u32::MAX` bytes.
- `raw_bits` has length `>= end_off + 16` (canonical writers emit `end_off + 16` bytes, with the
  final `16` bytes zeroed). The 16-byte trailing slack guarantees that branchless unaligned `u64`
  (for `max_ebits <= 57`) and `u128` (for `58 <= max_ebits <= 64`) loads never read past the end of
  `raw_bits`.
- Within a block of `blen` rows (`quads = blen / 4`):
  - For each quad `q ∈ 0..quads`, rows `4*q + k` (`k ∈ 0..4`) append `ebits[bin_ids[4*q + k]]`
    LSB-first bits of `rem = q_val - lowers[b]` to **lane `k`**.
  - Any trailing `blen % 4` rows (`0..=3` rows at indices `4*quads .. blen`) append their remainders
    to **lane `0`** after quad `quads - 1`.
  - At the end of each block, each lane is rounded up to a whole byte (`ceil(lane_bits / 8)`), with
    unused high bits zeroed.

![Each lane offset points at the start of its lane in raw_bits; the last entry points at the end, before 16 zero bytes](docs/format-v1/lane-offsets.svg)

## Validation invariants

Readers MUST reject a column if any structural rule fails. These rules need one pass over
`bin_ids` and no remainder decoding (`BinnedParts::validate`):

1. `value_type`, `table` or `layout` is not a value listed in [Metadata](#metadata).
2. `features != 0`.
3. `block_size` is `0` or not a multiple of `4`.
4. `tz` exceeds the type's maximum (`0` for integers, `10` for `f16`, `23` for `f32`, `52` for `f64`).
5. `Pow2` on a float type, with `tz != 0`, or with non-empty `lowers` or `ebits`.
6. `Explicit` with `lowers.is_empty()`, `lowers.len() > 256`, `lowers.len() != ebits.len()`,
   non-strictly-increasing `lowers`, any `lowers[i] > max_ordered`, or any `ebits[i] > ordered_bits`.
7. Any bin ID outside the table, or above the `Pow2` limit for the type.
8. Exactly one of `raw_lane_offsets` and `raw_bits` is empty; or both are present with `N == 0`;
   or both are empty while some row has `w(i) > 0`.
9. Present streams with `raw_lane_offsets.len() != (4 * num_blocks + 1) * 4`, any lane offset or
   length that differs from the rules above, or `raw_bits.len() < end_off + 16`.

A column that passes these rules is safe to decode: no read leaves `raw_bits`. The per-row rules
(a value within its bin, below the next bin's lower bound, without overflow, and within
`max_ordered`) need decoding. Writers MUST follow them. Readers SHOULD check them when they
cannot trust the writer (`Validated::check_values`), and MUST NOT rely on them for memory
safety.

![validate() checks the structure, Validated decodes safely, and check_values() checks every row](docs/format-v1/reading.svg)

## Host slicing and validity

The format describes whole columns. A host that slices a column keeps its own `offset` and `len`,
and keeps the streams of every block the slice touches. That includes the `bin_ids` of rows
before `offset` in the first block and after the slice in the last block, because lane cursors
depend on the widths of every earlier row in the block.

Null rows (when the host has a validity mask) still carry a bin ID and a remainder that meet every
rule above. Writers may store any valid value for them, and readers ignore the decoded value.

![A host slice of rows 3 to 9 keeps the bin IDs of both whole blocks](docs/format-v1/slicing.svg)

## Conformance

[`tests/fixtures/v1`](tests/fixtures/v1) holds one text file per test vector: the metadata, the
three streams in hex, and the raw bits of each value. Each vector is checked in four ways:

1. It passes structural and per-row validation.
2. The typed decoders return the stored values.
3. A reference reader written from this document alone (`tests/common/mod.rs`) and the
   bijections agree with the crate's decoder.
4. The writer, given the stored table, reproduces the stored bytes exactly.

To add a vector, append a case to `tests/format_v1.rs` and run
`cargo test --test format_v1 -- --ignored bless`. Bless rewrites every vector from its case,
so a format change shows up as a diff in `tests/fixtures/v1`.

## Extension rules

These rules apply once v1 is frozen.

- Every v1 column, and every vector in `tests/fixtures/v1`, remains readable forever.
- A new bin-table kind or remainder layout takes a new `table` or `layout` value. Readers that
  do not know the value reject the column.
- An optional addition that combines with any table and layout takes a new `features` bit.
  Readers that do not know a set bit reject the column.
- A change that makes some v1 column decode differently is a new format version, not a v1
  extension, with its own vectors.
- Host containers MUST ignore unknown trailing children beyond their declared child count.

![Extension points: new table and layout values and feature bits, which readers that do not know them reject](docs/format-v1/extension.svg)
