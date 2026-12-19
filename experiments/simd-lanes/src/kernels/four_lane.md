# 4-lane (format v1) AVX2 / AVX-512 decoders: design notes

Current numbers come from the `Benchmark SIMD lanes` workflow (Intel and AMD AVX-512 machines).

## Layout facts the kernels rely on

* Row i of a block goes to lane i % 4; the trailing n % 4 rows go to lane 0 (`common::tail`).
  A 16-row step therefore holds 4 rows per lane. With ids "lane-major" (byte 4l + j = row
  4j + l), a dword holds one lane's 4 rows, and a byte-domain prefix sum within it
  (x += x << 8; x += x << 16) gives every row's bit offset in its lane. That works while
  4 * max_width + 7 < 256, that is, widths <= 57.
* Lane cursors advance by the dword totals (x >> 24): the only loop-carried chain, 2-3 adds per
  step.
* Widths 58..64 use `common::scalar4::<_, true>`: 4 interleaved lane cursors, a branch-free
  64-bit funnel ((a >> s) | ((b << 1) << (63 - s))), and bzhi.

## AVX-512 (`avx512.rs`)

* **u16 `decode_u16_v3`**: 64 rows per iteration, software-pipelined. Widths come from
  vpermb / vpermi2b / two vpermi2b + blend, by bin count. The next chunk's window addresses are
  stored as two ymm halves (a zmm store does not forward to loads of its upper half) before the
  current chunk is extracted. Per lane pair, 32-byte windows are built with vmovdqu ymm +
  vinserti64x4; vpermi2b fetches the two window bytes, vpshrdvw funnels, sllv(ones, w) andn
  masks. lo is two byte planes vpermb-ed on ids. Port 5 is the limit.
* **u32 `decode_u32`** / **u64 `decode_u64`**: 64-row chunks in 4 steps of 16 rows. `Pro4`
  computes the prefix and window addresses; window dwords/qwords come from vpermt2d/q, then
  vpshrdv and the mask. An `opaque()` asm barrier stops LLVM fusing vpermt2q + vpermb into the
  slower vpermt2b. lo: computed for Pow2, vpermt2 (<= 16/32 bins), two vpermt2 + blend, or a
  gather above 32 bins.

## AVX2 (`avx2.rs`, `avx2w.rs`)

* **u16 `avx2::decode_u16_v2`**: 16-row steps, ids broadcast to both halves (lanes 0/1 and 2/3).
  Each 128-bit half takes a 16-byte window; vpshufb pulls 4 bytes per row, vpsrlvd shifts,
  vpsllvd masks, then packusdw / vpermd / vpshufb restore row order. Address step runs one step
  ahead. Widths and lo: vpshufb (<= 16 bins), two vpshufb + blend (<= 32), computed (Pow2), or a
  dword gather of `lo | eb << 16`.
* **u32 / u64 `avx2w`**: one 16-byte window covers 2 rows of a lane, so a step needs 8 windows.
  Each ymm holds lanes g and g + 2, so u64 row order is just vpunpck{l,h}qdq. u64 uses
  "left-justify then shift down" to skip the mask; Pow2 ORs in the implicit leading bit.
* `BEST avx2` sends u32 with > 32 bins and u64 with > 8 bins or > 57 bits to `scalar4`: AVX2
  gathers cost more than the scalar loop there.

## Measured and rejected

* Software prefetch, non-temporal stores, merge-masked loads: no gain or slower.
* AVX2 qword gathers fetching lo and width together: slower (gather issue cost dominates).
* Lane-major + transposes for u64, gathers for u16, multishift-qword u16: more port-5 uops.
* 8 lanes: wins u64 on AVX-512 by 5-15%, loses u16/u32 by 7-15%, and costs size. Keep 4.

## Caveat

`target-cpu=native` lets LLVM put EVEX encodings into the AVX2 kernels; CI times them from an
`x86-64-v3` build and checks that build has no AVX-512 instructions in them.
