// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX-512 (F, BW, VBMI, VBMI2) 4-way unpackers.
//!
//! A 64-row chunk is four steps of 16 rows, four rows per lane. The bin IDs are reordered lane by
//! lane, so one dword holds a lane's four rows. A byte-wise running total of their widths then
//! gives every row's bit offset in its lane at once. This needs `4 * 57 + 7 < 256`, so the
//! widths must be at most 57 bits. Each lane's rows come out of one 32-byte
//! window per step with `vpermt2q` and the `vpshrdvq` funnel shift; no gathers are needed for
//! the widths.
//!
//! The window addresses of the next chunk are computed before the current chunk is read, which
//! takes the cursor chain off the critical path. Each chunk checks the last window of every lane
//! against the end of `raw_bits`, and the remaining rows go to the scalar reader.

use core::arch::asm;
use core::arch::x86_64::__m512i;
use core::arch::x86_64::_MM_PERM_BBBB;
use core::arch::x86_64::_MM_PERM_DDDD;
use core::arch::x86_64::_bzhi_u64;
use core::arch::x86_64::_mm_loadu_si64;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_store_si256;
use core::arch::x86_64::_mm512_add_epi8;
use core::arch::x86_64::_mm512_add_epi32;
use core::arch::x86_64::_mm512_add_epi64;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_andnot_si512;
use core::arch::x86_64::_mm512_castsi256_si512;
use core::arch::x86_64::_mm512_castsi512_si256;
use core::arch::x86_64::_mm512_cvtepu8_epi64;
use core::arch::x86_64::_mm512_extracti64x4_epi64;
use core::arch::x86_64::_mm512_i64gather_epi64;
use core::arch::x86_64::_mm512_inserti64x4;
use core::arch::x86_64::_mm512_load_si512;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_blend_epi8;
use core::arch::x86_64::_mm512_mask_blend_epi64;
use core::arch::x86_64::_mm512_maskz_shuffle_epi32;
use core::arch::x86_64::_mm512_movepi8_mask;
use core::arch::x86_64::_mm512_permutex2var_epi8;
use core::arch::x86_64::_mm512_permutex2var_epi32;
use core::arch::x86_64::_mm512_permutex2var_epi64;
use core::arch::x86_64::_mm512_permutexvar_epi8;
use core::arch::x86_64::_mm512_set_epi64;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_shrdv_epi64;
use core::arch::x86_64::_mm512_shuffle_epi8;
use core::arch::x86_64::_mm512_slli_epi32;
use core::arch::x86_64::_mm512_slli_epi64;
use core::arch::x86_64::_mm512_sllv_epi64;
use core::arch::x86_64::_mm512_srli_epi32;
use core::arch::x86_64::_mm512_srli_epi64;
use core::arch::x86_64::_mm512_store_si512;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_sub_epi8;
use core::arch::x86_64::_mm512_sub_epi32;
use core::arch::x86_64::_mm512_sub_epi64;
use core::arch::x86_64::_mm512_subs_epu8;
use core::arch::x86_64::_mm512_ternarylogic_epi64;
use core::arch::x86_64::_mm512_test_epi64_mask;
use core::arch::x86_64::_mm512_unpackhi_epi32;
use core::arch::x86_64::_mm512_unpacklo_epi32;
use core::arch::x86_64::_mm512_xor_si512;

use super::TableShape;
use crate::pack::DecodeLuts;
use crate::pack::decode::unpack_fixed;

/// Rows per chunk.
const CHUNK: usize = 64;
/// Bytes of each lane window.
const WINDOW: usize = 32;

/// How [`ByteTable::get`] finds a byte: `<= 64` entries, `<= 128`, `<= 256`, or Pow2 widths.
const T64: u8 = 0;
const T128: u8 = 1;
const T256: u8 = 2;
const TPOW2: u8 = 3;

/// Lower bounds of `u64` rows: `<= 16` entries in registers, a gather, computed Pow2 bounds, or
/// `<= 32` entries in registers.
const L16: u8 = 0;
const LGATHER: u8 = 1;
const LPOW2: u8 = 2;
const L32: u8 = 3;

/// 256 bytes in four registers, looked up 64 at a time.
#[derive(Clone, Copy)]
struct ByteTable([__m512i; 4]);

impl ByteTable {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
    fn new(bytes: &[u8; 256]) -> Self {
        let p = bytes.as_ptr();
        // SAFETY: The four loads cover exactly the 256 bytes.
        Self(core::array::from_fn(|k| unsafe {
            _mm512_loadu_si512(p.add(64 * k).cast())
        }))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
    fn get<const T: u8>(&self, idx: __m512i) -> __m512i {
        match T {
            T64 => _mm512_permutexvar_epi8(idx, self.0[0]),
            T128 => _mm512_permutex2var_epi8(self.0[0], idx, self.0[1]),
            // Pow2 widths are `id - 1`, with 0 for IDs 0 and 1.
            TPOW2 => _mm512_subs_epu8(idx, _mm512_set1_epi8(1)),
            _ => {
                let low = _mm512_permutex2var_epi8(self.0[0], idx, self.0[1]);
                let high = _mm512_permutex2var_epi8(self.0[2], idx, self.0[3]);
                _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), low, high)
            }
        }
    }
}

/// Stops LLVM from merging the shuffles on either side, which turns `vpermt2q` + `vpermb`
/// into one slower `vpermt2b`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
fn opaque(mut x: __m512i) -> __m512i {
    // SAFETY: An empty template leaves the register unchanged.
    unsafe {
        asm!("/* {0} */", inout(zmm_reg) x, options(pure, nomem, nostack, preserves_flags));
    }
    x
}

#[repr(C, align(64))]
struct Vector([u8; 64]);

impl Vector {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
    fn load(&self) -> __m512i {
        // SAFETY: The array is 64 bytes and 64-byte aligned.
        unsafe { _mm512_load_si512(self.0.as_ptr().cast()) }
    }
}

/// A vector constant from one value per byte, dword or qword.
macro_rules! vector {
    ($bytes:literal, |$k:ident| $f:expr) => {{
        let mut a = [0u8; 64];
        let mut $k = 0;
        while $k < 64 / $bytes {
            let v = ($f as u64).to_le_bytes();
            let mut b = 0;
            while b < $bytes {
                a[$bytes * $k + b] = v[b];
                b += 1;
            }
            $k += 1;
        }
        Vector(a)
    }};
}

/// IDs in lane order: byte `16 * lane + j` takes row `4 * j + lane`.
static LANE_ORDER: Vector = vector!(1, |k| 4 * (k % 16) + k / 16);
/// Dword `4 * lane + s` takes the cursor of step `s`.
static CURSORS: Vector = vector!(4, |k| {
    let (lane, s) = (k / 4, k % 4);
    if s < 2 {
        4 * lane + 2 * s
    } else {
        16 + 4 * lane + 2 * (s - 2)
    }
});
/// Broadcast byte 0 of each dword.
static DWORD_BYTE0: Vector = vector!(1, |k| k / 4 * 4 % 16);
/// Qwords of the offsets and widths of steps 0 and 2 (`STEP_ROWS[0]`), or 1 and 3.
static STEP_ROWS: [Vector; 2] = [
    vector!(8, |k| if k < 4 { 2 * k } else { 8 + 2 * (k - 4) }),
    vector!(8, |k| if k < 4 {
        2 * k + 1
    } else {
        8 + 2 * (k - 4) + 1
    }),
];
/// Output `(u, h)` of a step pair: qword `k` holds the offset (byte 0) and width (byte 2) of
/// lane `k % 4`, row `4 * u + 2 * h + k / 4`.
macro_rules! row_fields {
    ($u:expr, $h:expr) => {
        vector!(8, |k| {
            let (lane, j) = (k % 4, 4 * $u + 2 * $h + k / 4);
            (8 * lane + j) | (32 + 8 * lane + j) << 16
        })
    };
}
static ROW_FIELDS: [[Vector; 2]; 2] = [
    [row_fields!(0, 0), row_fields!(0, 1)],
    [row_fields!(1, 0), row_fields!(1, 1)],
];
/// The lane in byte 1 of each qword, which selects its window.
static QWORD_LANE: Vector = vector!(8, |k| (k % 4) << 8);

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Qwords([u64; 8]);

/// The window addresses of one chunk: step `s` of lane `l` at `[s / 2].0[2 * l + s % 2]`.
type Addresses = [Qwords; 2];

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
fn address(a: &Addresses, lane: usize, step: usize) -> usize {
    // A volatile read keeps the stored addresses in memory. Moving them through vector
    // registers instead costs more than the store-to-load forwarding.
    // SAFETY: The index is in bounds and the reference is valid.
    unsafe { core::ptr::read_volatile(&raw const a[step / 2].0[2 * lane + step % 2]) as usize }
}

/// Two 32-byte windows per register: lanes 0 and 1, then lanes 2 and 3.
///
/// # Safety
///
/// Every window of `step` must lie in `bits`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
unsafe fn windows(bits: *const u8, a: &Addresses, step: usize) -> (__m512i, __m512i) {
    // SAFETY: The caller checked that the windows lie in `bits`.
    unsafe {
        let pair = |l: usize| {
            _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(bits.add(address(a, l, step)).cast())),
                _mm256_loadu_si256(bits.add(address(a, l + 1, step)).cast()),
            )
        };
        (pair(0), pair(2))
    }
}

/// Computes a chunk's widths and offsets and stores its window addresses.
struct Prologue {
    lane_order: __m512i,
    cursors: __m512i,
    dword_byte0: __m512i,
}

impl Prologue {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
    fn new() -> Self {
        Self {
            lane_order: LANE_ORDER.load(),
            cursors: CURSORS.load(),
            dword_byte0: DWORD_BYTE0.load(),
        }
    }

    /// Returns the widths and in-window bit offsets of the 64 rows in lane order, and moves the
    /// lane cursors in `v` (qwords `2 * lane` and `2 * lane + 1`) past the chunk.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
    fn run<const T: u8>(
        &self,
        ids: __m512i,
        widths: &ByteTable,
        v: &mut __m512i,
        out: &mut Addresses,
    ) -> (__m512i, __m512i) {
        let w = widths.get::<T>(_mm512_permutexvar_epi8(self.lane_order, ids));
        // Inclusive running totals of the four widths in each dword.
        let x = _mm512_add_epi8(w, _mm512_slli_epi32::<8>(w));
        let x = _mm512_add_epi8(x, _mm512_slli_epi32::<16>(x));
        let before = _mm512_sub_epi8(x, w);
        // Bits of each step, then the cursors of the four steps of each lane.
        let step = _mm512_srli_epi32::<24>(x);
        let pair = _mm512_add_epi32(step, _mm512_slli_epi64::<32>(step));
        let incl = _mm512_add_epi32(
            pair,
            _mm512_maskz_shuffle_epi32(0xCCCC, pair, _MM_PERM_BBBB),
        );
        let excl = _mm512_sub_epi32(incl, step);
        let zero = _mm512_setzero_si512();
        let early = _mm512_add_epi64(*v, _mm512_unpacklo_epi32(excl, zero));
        let late = _mm512_add_epi64(*v, _mm512_unpackhi_epi32(excl, zero));
        *v = _mm512_add_epi64(*v, _mm512_maskz_shuffle_epi32(0x5555, incl, _MM_PERM_DDDD));
        let early_bytes = _mm512_srli_epi64::<3>(early);
        let late_bytes = _mm512_srli_epi64::<3>(late);
        // Two ymm stores: a zmm store does not forward to loads from its upper half.
        // SAFETY: Each `Qwords` is 64 bytes and 64-byte aligned.
        unsafe {
            let p = out[0].0.as_mut_ptr();
            _mm256_store_si256(p.cast(), _mm512_castsi512_si256(early_bytes));
            _mm256_store_si256(p.add(4).cast(), _mm512_extracti64x4_epi64::<1>(early_bytes));
            let p = out[1].0.as_mut_ptr();
            _mm256_store_si256(p.cast(), _mm512_castsi512_si256(late_bytes));
            _mm256_store_si256(p.add(4).cast(), _mm512_extracti64x4_epi64::<1>(late_bytes));
        }
        let cursor_bits = _mm512_and_si512(
            _mm512_permutex2var_epi32(early, self.cursors, late),
            _mm512_set1_epi8(7),
        );
        let offsets = _mm512_add_epi8(_mm512_shuffle_epi8(cursor_bits, self.dword_byte0), before);
        (w, offsets)
    }
}

/// The lane cursors as two copies of each, in bits.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
fn cursor_vector(bits: [usize; 4]) -> __m512i {
    let [a, b, c, d] = bits.map(|x| x as i64);
    _mm512_set_epi64(d, d, c, c, b, b, a, a)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
fn cursor_bits(v: __m512i) -> [usize; 4] {
    let mut q = Qwords([0; 8]);
    // SAFETY: `q` is 64 bytes and 64-byte aligned.
    unsafe { _mm512_store_si512(q.0.as_mut_ptr().cast(), v) };
    core::array::from_fn(|lane| q.0[2 * lane] as usize)
}

/// Decodes the rows after `start` with the scalar BMI2 reader.
///
/// # Safety
///
/// `start` is a multiple of 4, `cursors` address the lanes of row `start`, and the block upholds
/// the [`unpack_u64`] requirements.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
unsafe fn finish<const SIGNED: bool>(
    syms: &[u8],
    start: usize,
    mut cursors: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u64],
) {
    let sign = if SIGNED { 1 << 63 } else { 0 };
    // SAFETY: The caller guarantees the cursors and the 16 bytes of padding.
    unsafe {
        unpack_fixed::<false, _>(
            &syms[start..],
            &mut cursors,
            raw_bits,
            &luts.eb,
            &mut dst[start..],
            |i, word| (luts.lo[i] ^ sign).wrapping_add(_bzhi_u64(word, u32::from(luts.eb[i]))),
        );
    }
}

/// Unpacks a block into `u64` values, or into `i64` bit patterns when `SIGNED`.
///
/// # Safety
///
/// The CPU supports AVX-512 F, BW, VBMI and VBMI2 and BMI2. `dst.len() == syms.len()`, every
/// ID's width is at most 57 bits, and the lanes start at `lane_byte_offs` in
/// `raw_bits` and are followed by 16 bytes of padding.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
pub(super) unsafe fn unpack_u64<const SIGNED: bool>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    shape: TableShape,
    dst: &mut [u64],
) {
    // SAFETY: The caller upholds the block requirements; each arm only reads the table entries
    // that the shape covers.
    unsafe {
        match (shape.pow2, shape.bins) {
            (true, _) => {
                unpack_u64_with::<SIGNED, TPOW2, LPOW2>(syms, lane_byte_offs, raw_bits, luts, dst);
            }
            (_, ..=16) => {
                unpack_u64_with::<SIGNED, T64, L16>(syms, lane_byte_offs, raw_bits, luts, dst);
            }
            (_, ..=32) => {
                unpack_u64_with::<SIGNED, T64, L32>(syms, lane_byte_offs, raw_bits, luts, dst);
            }
            (_, ..=64) => {
                unpack_u64_with::<SIGNED, T64, LGATHER>(syms, lane_byte_offs, raw_bits, luts, dst);
            }
            (_, ..=128) => {
                unpack_u64_with::<SIGNED, T128, LGATHER>(syms, lane_byte_offs, raw_bits, luts, dst);
            }
            _ => {
                unpack_u64_with::<SIGNED, T256, LGATHER>(syms, lane_byte_offs, raw_bits, luts, dst);
            }
        }
    }
}

/// # Safety
///
/// As for [`unpack_u64`], and every ID is below the table size that `T` and `L` cover.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
#[expect(
    clippy::many_single_char_names,
    reason = "the names follow the layout notes at the top of the module"
)]
unsafe fn unpack_u64_with<const SIGNED: bool, const T: u8, const L: u8>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u64],
) {
    let n = syms.len();
    let ids = syms.as_ptr();
    let bits = raw_bits.as_ptr();
    let out = dst.as_mut_ptr();
    let widths = ByteTable::new(&luts.eb);
    let lo = luts.lo.as_ptr();
    // SAFETY: `lo` has 256 entries.
    let lowers: [__m512i; 4] =
        core::array::from_fn(|k| unsafe { _mm512_loadu_si512(lo.add(8 * k).cast()) });
    let prologue = Prologue::new();
    let step_rows = STEP_ROWS.each_ref().map(|v| v.load());
    let row_fields = ROW_FIELDS
        .each_ref()
        .map(|r| r.each_ref().map(|v| v.load()));
    let qword_lane = QWORD_LANE.load();
    let fields = _mm512_set1_epi64(0x00ff_00ff);
    let ones = _mm512_set1_epi64(-1);
    let one = _mm512_set1_epi64(1);
    let sixteen = _mm512_set1_epi64(16);
    let sign = _mm512_set1_epi64(if SIGNED { i64::MIN } else { 0 });

    let mut v = cursor_vector(lane_byte_offs.map(|o| o * 8));
    let mut done = v;
    // Two address buffers: the next chunk's prologue runs before this chunk is read.
    let mut addresses = [[Qwords([0; 8]); 2]; 2];
    let (mut w, mut r) = (_mm512_setzero_si512(), _mm512_setzero_si512());
    let mut i = 0;
    // SAFETY: Loads of IDs and stores of rows stay below `n`. Window loads happen only after
    // the last window of every lane (step 3) was checked against the end of `raw_bits`, and
    // each lane's earlier windows start before its last one.
    unsafe {
        if n >= CHUNK {
            (w, r) = prologue.run::<T>(
                _mm512_loadu_si512(ids.cast()),
                &widths,
                &mut v,
                &mut addresses[0],
            );
        }
        while i + CHUNK <= n {
            let a = addresses[(i / CHUNK) & 1];
            // The callers do not promise that lane 3 comes last in memory.
            let last = (0..4).map(|lane| address(&a, lane, 3)).fold(0, usize::max);
            if last + WINDOW > raw_bits.len() {
                break;
            }
            let (cw, cr) = (w, r);
            let next = v;
            if i + 2 * CHUNK <= n {
                (w, r) = prologue.run::<T>(
                    _mm512_loadu_si512(ids.add(i + CHUNK).cast()),
                    &widths,
                    &mut v,
                    &mut addresses[(i / CHUNK + 1) & 1],
                );
            }
            for half in 0..2 {
                let rw = opaque(_mm512_permutex2var_epi64(cr, step_rows[half], cw));
                for u in 0..2 {
                    let s = 2 * half + u;
                    let (ta, tb) = windows(bits, &a, s);
                    for h in 0..2 {
                        // Byte 0 is the offset, byte 1 the lane and byte 2 the width.
                        let y = _mm512_ternarylogic_epi64::<0xEA>(
                            opaque(_mm512_permutexvar_epi8(row_fields[u][h], rw)),
                            fields,
                            qword_lane,
                        );
                        let low = _mm512_srli_epi64::<6>(y);
                        let ql = _mm512_permutex2var_epi64(ta, low, tb);
                        let qh = _mm512_permutex2var_epi64(ta, _mm512_add_epi64(low, one), tb);
                        let field = _mm512_shrdv_epi64(ql, qh, y);
                        let keep = _mm512_sllv_epi64(ones, _mm512_srli_epi64::<16>(y));
                        let row = i + 16 * s + 8 * h;
                        let id = _mm512_cvtepu8_epi64(_mm_loadu_si64(ids.add(row)));
                        let base = match L {
                            L16 => _mm512_permutex2var_epi64(lowers[0], id, lowers[1]),
                            // `1 << (id - 1)`, and 0 for ID 0.
                            LPOW2 => _mm512_sllv_epi64(one, _mm512_sub_epi64(id, one)),
                            L32 => _mm512_mask_blend_epi64(
                                _mm512_test_epi64_mask(id, sixteen),
                                _mm512_permutex2var_epi64(lowers[0], id, lowers[1]),
                                _mm512_permutex2var_epi64(lowers[2], id, lowers[3]),
                            ),
                            _ => _mm512_i64gather_epi64::<8>(id, lo.cast()),
                        };
                        let value = _mm512_add_epi64(_mm512_andnot_si512(keep, field), base);
                        _mm512_storeu_si512(out.add(row).cast(), _mm512_xor_si512(value, sign));
                    }
                }
            }
            done = next;
            i += CHUNK;
        }
        finish::<SIGNED>(syms, i, cursor_bits(done), raw_bits, luts, dst);
    }
}
