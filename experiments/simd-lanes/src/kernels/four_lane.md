# 4-lane (format v1) AVX2 / AVX-512 decoders: notes

Machine: Emerald Rapids (Golden Cove core), about 3.0 GHz under zmm load. Numbers are ns/row from
`taskset -c 1 bench` (min of 31 reps, 1M rows, 128 blocks). Another benchmark shared the machine, so
treat differences under 3-5% as noise.

## Final results (full run, ns/row)

| dataset | crate bmi2 | scalar4 (mine) | BEST avx2 | BEST avx512 |
|---|---|---|---|---|
| u16 pow2 skewed | 0.856 | 0.620 | 0.316 | 0.194 |
| u16 explicit 4 clusters | 0.862 | 0.611 | 0.376 | 0.204 |
| u16 explicit 40 clusters | 0.881 | 0.618 | 0.495 | 0.260 |
| u16 explicit uniform | 0.845 | 0.626 | 0.313 | 0.217 |
| u32 pow2 skewed | 0.943 | 0.634 | 0.479 | 0.308 |
| u32 explicit 4 clusters | 0.875 | 0.626 | 0.499 | 0.278 |
| u32 explicit 40 clusters | 0.884 | 0.635 | 0.624 (scalar4) | 0.352 |
| u32 explicit uniform | 0.925 | 0.681 | 0.497 | 0.363 |
| u64 pow2 skewed | 0.680 | 0.678 | 0.553 | 0.530 |
| u64 explicit 4 clusters | 0.659 | 0.666 | 0.663 (scalar4) | 0.494 |
| u64 explicit 40 clusters | 0.676 | 0.678 | 0.664 (scalar4) | 0.562 |
| u64 explicit uniform | 0.696 | 0.691 | 0.619 | 0.599 |
| u64 explicit uniform 64-bit | 0.913 | 0.93-0.97 | 0.94-0.97 (scalar4) | 0.93-0.99 (scalar4) |

The u64 rows are close to the DRAM floor: 8 B/row out, 1 B id, 2.3-8.4 B/row packed. In cache
(`prof`, SAME=1, one block decoded again and again) BEST avx512 u64 runs at 0.38-0.45 ns/row.

## Layout facts the kernels rely on

* Row i of a block goes to lane i % 4 (the trailing n % 4 rows go to lane 0; `common::tail`
  handles them). So a 16-row step holds 4 rows per lane. With ids "lane-major" (byte 4l + j =
  row 4j + l), a dword holds one lane's 4 rows, and a byte-domain prefix sum within the dword
  (x += x << 8; x += x << 16) gives every row's bit offset in its lane. That works while
  4 * max_width + 7 < 256, that is, widths <= 57.
* Lane cursors advance by the dword totals (x >> 24). That is the only loop-carried chain:
  2-3 adds per step.

## AVX-512 winners

* **u16: `decode_u16_v3`** (64 rows per iteration, software-pipelined). Byte-domain widths come from
  vpermb / vpermi2b / two vpermi2b + blend, depending on the bin count. The window byte addresses
  of the next chunk are computed and stored (as two ymm halves: a zmm store does not forward to
  loads from its upper half, about 22 vs 9 cycles) before the current chunk is extracted. Each
  extraction takes 32-byte windows per lane pair, built with vmovdqu ymm + vinserti64x4. The word
  y = r | w << 11 is built by vpermi2b from (R, W8). The two window bytes come from vpermi2b (or
  vpermi2w in the v3w variant, which ran within noise). vpshrdvw does the funnel shift, and the
  mask is sllv(ones, w) andn. lo is two byte planes vpermb-ed on ids permuted to row order, plus
  vpunpck. About 60 vector uops per 64 rows; port 5 is the limit (vpermi2b costs 2 cycles).
* **u32: `decode_u32`**, with a 64-row chunk split into 4 steps of 16 rows. `Pro4` computes the
  dword prefix and the window addresses. Window dwords come from vpermt2d (idx = y >> 5 and +1),
  then vpshrdvd and the mask. LLVM wanted to fuse vpermt2q + vpermb into vpermt2b (2 cycles),
  and an `opaque()` asm barrier stops it. lo is vpermt2d (<= 32 bins), computed 1 << (id - 1)
  (pow2), four vpermt2d + test-mask blends (<= 128 bins), or a gather.
* **u64: `decode_u64`**, the same structure with qwords and vpshrdvq. lo modes, new this round: pow2
  computed (`sllv(1, id - 1)`), vpermt2q (<= 16 bins), 2 x vpermt2q + mask blend (<= 32 bins),
  gather (> 32 bins). The pow2 widths are computed with `subs_epu8(id, 1)` (BTab TC 3). In cache:
  pow2 0.48 -> 0.39, 4 clusters 0.48 -> 0.45 ns/row.
* Widths 58..64 (only "u64 uniform 64-bit") use `common::scalar4::<_, true>`: 4 interleaved lane
  cursors, a branch-free 64-bit funnel ((a >> s) | ((b << 1) << (63 - s))), and bzhi, which leaves
  w = 64 untouched. It runs at 0.93-0.97, on par with the crate (0.91-0.98).

## AVX2 winners

* **u16: `avx2::decode_u16_v2`**: 16-row steps with ids broadcast to both halves. Half A reads lanes 0/1
  and half B lanes 2/3. Each 128-bit lane takes its own 16-byte window (xmm load + vinserti128 from
  memory). vpshufb pulls 4 bytes per row, vpsrlvd shifts by the bit offset, and a vpsllvd mask
  applies. Then packusdw, vpermd, vpshufb into row order, and lo from two vpshufb byte planes.
  The cursor/address step runs one step ahead (v2). Widths and lo use vpshufb (<= 16 bins),
  2 x vpshufb + blend (<= 32), computed values (pow2), or one dword gather of `lo | eb << 16`
  (> 32 bins).
* **u32 / u64: `avx2w`**: one 16-byte window covers 2 rows of a lane (<= 2 * 57 + 7 bits), so a
  step needs 8 windows. The window byte offset of the second pair comes from the byte prefix
  (r_2 >> 3). Each ymm holds lane g (low half) and lane g + 2 (high half). Rows are qwords via
  vpshufb, then vpsrlvq. Row order costs one vshufps + vpermd per 8 rows (u32), or just
  vpunpck{l,h}qdq (u64, thanks to the (g, g + 2) pairing).
  For u64, "left-justify then shift down" ((d << (64 - s - w)) >> (64 - w)) saves the mask. For
  pow2 tables, OR-ing bit 63 before the right shift puts in the implicit leading one, which
  removes the lo path (64 - id as the shift handles id 0). The front is pipelined one step ahead.
* `BEST avx2` sends u32 with > 32 bins and u64 with > 8 bins or > 57 bits to `scalar4`. There
  the AVX2 gathers (vpgatherdd ymm about 4 cycles, vpgatherdq ymm about 2.4 cycles) cost more
  than the scalar loop: u32 40 clusters 0.79-0.93 (avx2) vs 0.64 (scalar4); u64 4 clusters 0.75
  vs 0.67.

## What did not help (measured)

* Software prefetch of the 4 lane streams in avx512 u64 (256 or 1024 B ahead): 0.549 -> 0.548 /
  0.569 (pow2), 0.633 -> 0.639 / 0.634 (uniform). The hardware prefetchers already track the
  streams.
* Non-temporal stores: 8 B/row write = 0.53 vs 0.316 ns/row with regular stores.
* Merge-masked loads (vmovdqu8 zmm{k}): 2.8 cycles throughput. Plain loads + vinserti are used instead.
* AVX2 u16 "v3" (only the address chain pipelined; per-row values recomputed to save registers):
  0.35-0.51 vs v2 0.31-0.50. Not better.
* AVX2 qword gathers giving lo and width at once (u32 `lo | eb << 32`, u64 `lo << 8 | eb`, WM 4):
  u32 40 clusters got worse (0.83 -> 0.93). Gather issue cost, not element count, dominates.
* Lane-major + transposes for u64, gathers for u16, and multishift-qword u16 were all rejected on
  op counts (more port-5 uops than the chosen designs).

## Caveats

* The crate builds with `target-cpu=native`, so LLVM puts EVEX encodings (ymm16-31, masked
  vpshufb, vpermt2b) into the AVX2 kernels even with `opaque` barriers in place. To get a true
  AVX2 build of the same code: `RUSTFLAGS="-C target-cpu=x86-64-v3" CARGO_TARGET_DIR=../tgt-v3
  cargo build --release`. Pure-AVX2 numbers for u16 (v1 / v2): pow2 0.36 / 0.39, 4 clusters
  0.42 / 0.46-0.49, 40 clusters 0.60 / 0.53, uniform 0.36 / 0.37. With only 16 ymm registers, v2's
  pipelining spills, so v1 is the better pick for a pure AVX2 target.
* The 4-lane format serializes 4 rows per lane per step. An 8-lane layout, evaluated separately, beats
  these kernels on some u64 sets: 0.458-0.52 vs 0.50-0.53 on pow2.
