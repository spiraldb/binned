// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX-512 (F, BW, VBMI, VBMI2) 4-way unpackers.
//!
//! A 64-row chunk is four steps of four rows per lane. Byte-wise running totals of the widths
//! give every row's bit offset at once, which needs widths of at most 57 bits (`4 * 57 + 7 <
//! 256`). Rows come out of one 32-byte window per lane and step with `vpermt2q` and `vpshrdvq`.
//! The `u32` kernel takes 16 rows per step from dwords of the same windows; the `u16` kernel
//! sums eight 16-bit widths per lane, so each half-chunk reads one window per lane.
//! The next chunk's window addresses are computed before this chunk is read, every lane's last
//! window is checked against the end of `raw_bits`, and the BMI2 reader finishes the block.

use core::arch::asm;
use core::arch::x86_64::__m512i;
use core::arch::x86_64::_MM_PERM_BBBB;
use core::arch::x86_64::_MM_PERM_DDDD;
use core::arch::x86_64::_mm_loadu_si64;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_store_si256;
use core::arch::x86_64::_mm512_add_epi8;
use core::arch::x86_64::_mm512_add_epi16;
use core::arch::x86_64::_mm512_add_epi32;
use core::arch::x86_64::_mm512_add_epi64;
use core::arch::x86_64::_mm512_and_si512;
use core::arch::x86_64::_mm512_andnot_si512;
use core::arch::x86_64::_mm512_castsi256_si512;
use core::arch::x86_64::_mm512_castsi512_si256;
use core::arch::x86_64::_mm512_cvtepu8_epi32;
use core::arch::x86_64::_mm512_cvtepu8_epi64;
use core::arch::x86_64::_mm512_extracti64x4_epi64;
use core::arch::x86_64::_mm512_i32gather_epi32;
use core::arch::x86_64::_mm512_i64gather_epi64;
use core::arch::x86_64::_mm512_inserti64x4;
use core::arch::x86_64::_mm512_load_si512;
use core::arch::x86_64::_mm512_loadu_si512;
use core::arch::x86_64::_mm512_mask_blend_epi8;
use core::arch::x86_64::_mm512_mask_blend_epi32;
use core::arch::x86_64::_mm512_mask_blend_epi64;
use core::arch::x86_64::_mm512_maskz_shuffle_epi32;
use core::arch::x86_64::_mm512_movepi8_mask;
use core::arch::x86_64::_mm512_multishift_epi64_epi8;
use core::arch::x86_64::_mm512_or_si512;
use core::arch::x86_64::_mm512_permutex2var_epi8;
use core::arch::x86_64::_mm512_permutex2var_epi32;
use core::arch::x86_64::_mm512_permutex2var_epi64;
use core::arch::x86_64::_mm512_permutexvar_epi8;
use core::arch::x86_64::_mm512_set_epi64;
use core::arch::x86_64::_mm512_set1_epi8;
use core::arch::x86_64::_mm512_set1_epi16;
use core::arch::x86_64::_mm512_set1_epi32;
use core::arch::x86_64::_mm512_set1_epi64;
use core::arch::x86_64::_mm512_setzero_si512;
use core::arch::x86_64::_mm512_shrdv_epi16;
use core::arch::x86_64::_mm512_shrdv_epi32;
use core::arch::x86_64::_mm512_shrdv_epi64;
use core::arch::x86_64::_mm512_shuffle_epi8;
use core::arch::x86_64::_mm512_shuffle_epi32;
use core::arch::x86_64::_mm512_slli_epi16;
use core::arch::x86_64::_mm512_slli_epi32;
use core::arch::x86_64::_mm512_slli_epi64;
use core::arch::x86_64::_mm512_sllv_epi16;
use core::arch::x86_64::_mm512_sllv_epi32;
use core::arch::x86_64::_mm512_sllv_epi64;
use core::arch::x86_64::_mm512_srai_epi32;
use core::arch::x86_64::_mm512_srai_epi64;
use core::arch::x86_64::_mm512_srli_epi16;
use core::arch::x86_64::_mm512_srli_epi32;
use core::arch::x86_64::_mm512_srli_epi64;
use core::arch::x86_64::_mm512_store_si512;
use core::arch::x86_64::_mm512_storeu_si512;
use core::arch::x86_64::_mm512_sub_epi8;
use core::arch::x86_64::_mm512_sub_epi32;
use core::arch::x86_64::_mm512_sub_epi64;
use core::arch::x86_64::_mm512_subs_epu8;
use core::arch::x86_64::_mm512_ternarylogic_epi32;
use core::arch::x86_64::_mm512_ternarylogic_epi64;
use core::arch::x86_64::_mm512_test_epi32_mask;
use core::arch::x86_64::_mm512_test_epi64_mask;
use core::arch::x86_64::_mm512_unpackhi_epi8;
use core::arch::x86_64::_mm512_unpackhi_epi32;
use core::arch::x86_64::_mm512_unpacklo_epi8;
use core::arch::x86_64::_mm512_unpacklo_epi32;
use core::arch::x86_64::_mm512_unpacklo_epi64;
use core::arch::x86_64::_mm512_xor_si512;

use super::Kernel;
use super::Narrow;
use super::PackedBlock;
use super::TableShape;
use super::Unpack;
use super::bmi2;
use crate::float::ordered_quant_to_f32;
use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;
use crate::pack::DecodeLuts;
use crate::pack::decode::MAX_SINGLE_WORD_BITS;

/// Output conversion applied to decoded ordered values.
const OUT_UNSIGNED: u8 = 0;
const OUT_SIGNED: u8 = 1;
const OUT_FLOAT_TZ0: u8 = 2;
const OUT_FLOAT_TZ: u8 = 3;

/// One specialisation of a vector unpacker that also carries a float `tz` shift.
type UnpackTz<T> = unsafe fn(&[u8], [usize; 4], &[u8], &DecodeLuts, u8, &mut [T]) -> usize;

/// Rows per chunk.
pub(super) const CHUNK: usize = 64;
/// Bytes of each lane window.
pub(super) const WINDOW: usize = 32;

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
static CURSORS: Vector = vector!(4, |k| 16 * (k % 4 / 2) + 4 * (k / 4) + 2 * (k % 2));
/// Broadcast byte 0 of each dword.
static DWORD_BYTE0: Vector = vector!(1, |k| k / 4 * 4 % 16);
/// Qwords of the offsets and widths of steps 0 and 1 (`STEP_ROWS[0]`), or 2 and 3.
static STEP_ROWS: [Vector; 2] = [vector!(8, |k| 2 * k), vector!(8, |k| 2 * k + 1)];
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

/// The byte addresses of two windows per lane: window `k` of lane `l` at `[2 * l + k]`.
type Addresses = Qwords;

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
fn address(a: &Addresses, lane: usize, k: usize) -> usize {
    // A volatile read keeps the stored addresses in memory. Moving them through vector
    // registers instead costs more than the store-to-load forwarding.
    // SAFETY: The index is in bounds and the reference is valid.
    unsafe { core::ptr::read_volatile(&raw const a.0[2 * lane + k]) as usize }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
fn store_addresses(out: &mut Addresses, bytes: __m512i) {
    let p = out.0.as_mut_ptr();
    // Two ymm stores: a zmm store does not forward to loads from its upper half.
    // SAFETY: `Qwords` is 64 bytes and 64-byte aligned.
    unsafe {
        _mm256_store_si256(p.cast(), _mm512_castsi512_si256(bytes));
        _mm256_store_si256(p.add(4).cast(), _mm512_extracti64x4_epi64::<1>(bytes));
    }
}

/// Two 32-byte windows per register: lanes 0 and 1, then lanes 2 and 3.
///
/// # Safety
///
/// Window `k` of every lane must lie in `bits`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
unsafe fn windows(bits: *const u8, a: &Addresses, k: usize) -> (__m512i, __m512i) {
    // SAFETY: The caller checked that the windows lie in `bits`.
    unsafe {
        let pair = |l: usize| {
            _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(bits.add(address(a, l, k)).cast())),
                _mm256_loadu_si256(bits.add(address(a, l + 1, k)).cast()),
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
    /// lane cursors in `v` (qwords `2 * lane` and `2 * lane + 1`) past the chunk. Stores the
    /// window of step `s` as window `s % 2` of `out[s / 2]`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
    fn run<const T: u8>(
        &self,
        ids: __m512i,
        widths: &ByteTable,
        v: &mut __m512i,
        out: &mut [Addresses; 2],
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
        store_addresses(&mut out[0], early_bytes);
        store_addresses(&mut out[1], late_bytes);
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

/// The unpackers for AVX-512 F, BW, VBMI and VBMI2 with BMI2.
pub(super) struct Avx512Vbmi2;

impl Avx512Vbmi2 {
    /// Unpacks a block directly into `f64` values when AVX-512 VBMI2 is available and widths fit
    /// in a single unaligned word (`<= 57`).
    ///
    /// # Safety
    ///
    /// Same preconditions as [`crate::pack::unpack_block_4way_f64`].
    #[inline]
    pub(super) unsafe fn try_unpack_f64(
        b: PackedBlock<'_>,
        luts: &DecodeLuts,
        tz: u8,
        dst: &mut [f64],
    ) -> Option<usize> {
        if !(b.suits_vector_or_scan(MAX_SINGLE_WORD_BITS, luts) && super::has_avx512_vbmi2()) {
            return None;
        }
        // SAFETY: `f64` and `u64` have identical layout and every bit pattern is valid.
        let bits = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()) };
        // SAFETY: The CPU features and widths were checked, and the caller upholds the bounds.
        Some(unsafe {
            if tz == 0 {
                unpack_u64::<OUT_FLOAT_TZ0>(b.syms, b.lane_byte_offs, b.raw_bits, luts, 0, bits)
            } else {
                unpack_u64::<OUT_FLOAT_TZ>(b.syms, b.lane_byte_offs, b.raw_bits, luts, tz, bits)
            }
        })
    }

    /// Unpacks a block directly into `f32` values when AVX-512 VBMI2 is available and widths fit
    /// in 32 bits.
    ///
    /// # Safety
    ///
    /// Same preconditions as [`crate::pack::unpack_block_4way_f32`].
    #[inline]
    pub(super) unsafe fn try_unpack_f32(
        b: PackedBlock<'_>,
        luts: &DecodeLuts,
        tz: u8,
        dst: &mut [f32],
    ) -> Option<usize> {
        if !(b.suits_vector_or_scan(32, luts) && super::has_avx512_vbmi2()) {
            return None;
        }
        // SAFETY: `f32` and `u32` have identical layout and every bit pattern is valid.
        let bits = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()) };
        // SAFETY: The CPU features and widths were checked, and the caller upholds the bounds.
        Some(unsafe {
            if tz == 0 {
                unpack_u32::<OUT_FLOAT_TZ0>(b.syms, b.lane_byte_offs, b.raw_bits, luts, 0, bits)
            } else {
                unpack_u32::<OUT_FLOAT_TZ>(b.syms, b.lane_byte_offs, b.raw_bits, luts, tz, bits)
            }
        })
    }
}

impl Kernel<u64> for Avx512Vbmi2 {
    #[inline]
    unsafe fn try_unpack(b: PackedBlock<'_>, luts: &DecodeLuts, dst: &mut [u64]) -> Option<usize> {
        if !(b.suits_vector_or_scan(MAX_SINGLE_WORD_BITS, luts) && super::has_avx512_vbmi2()) {
            return None;
        }
        // SAFETY: The CPU features and widths were checked, and the caller upholds the bounds.
        Some(unsafe {
            unpack_u64::<OUT_UNSIGNED>(b.syms, b.lane_byte_offs, b.raw_bits, luts, 0, dst)
        })
    }
}

impl Kernel<i64> for Avx512Vbmi2 {
    #[inline]
    unsafe fn try_unpack(b: PackedBlock<'_>, luts: &DecodeLuts, dst: &mut [i64]) -> Option<usize> {
        if !(b.suits_vector_or_scan(MAX_SINGLE_WORD_BITS, luts) && super::has_avx512_vbmi2()) {
            return None;
        }
        // SAFETY: `i64` and `u64` have the same layout.
        let bits = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()) };
        // SAFETY: As for `u64`.
        Some(unsafe {
            unpack_u64::<OUT_SIGNED>(b.syms, b.lane_byte_offs, b.raw_bits, luts, 0, bits)
        })
    }
}

impl<T: Narrow> Kernel<T> for Avx512Vbmi2 {
    #[inline]
    unsafe fn try_unpack(b: PackedBlock<'_>, luts: &DecodeLuts, dst: &mut [T]) -> Option<usize> {
        let bits = 8 * size_of::<T>();
        if !(b.suits_vector_or_scan(bits as u8, luts) && super::has_avx512_vbmi2()) {
            return None;
        }
        let (syms, offs, raw, out) = (b.syms, b.lane_byte_offs, b.raw_bits, dst.as_mut_ptr());
        // SAFETY: Every `Narrow` output has the layout of `u32` or `u16`, as its size says. The
        // CPU features and widths were checked, and the caller upholds the bounds.
        Some(unsafe {
            use core::slice::from_raw_parts_mut as rows;
            match (bits, T::SIGN != 0) {
                (32, false) => unpack_u32::<OUT_UNSIGNED>(
                    syms,
                    offs,
                    raw,
                    luts,
                    0,
                    rows(out.cast(), dst.len()),
                ),
                (32, true) => {
                    unpack_u32::<OUT_SIGNED>(syms, offs, raw, luts, 0, rows(out.cast(), dst.len()))
                }
                (16, false) => {
                    unpack_u16::<false>(syms, offs, raw, luts, rows(out.cast(), dst.len()))
                }
                (16, true) => {
                    unpack_u16::<true>(syms, offs, raw, luts, rows(out.cast(), dst.len()))
                }
                _ => return None,
            }
        })
    }
}

/// Unpacks a block into `u64`, `i64`, or `f64` bit patterns according to `OUT`. Returns the
/// rows the vector loop decoded; the BMI2 reader decoded the rest.
///
/// # Safety
///
/// The CPU supports AVX-512 F, BW, VBMI and VBMI2 and BMI2. `dst.len() == syms.len()`, every
/// ID's width is at most 57 bits, and the lanes start at `lane_byte_offs` in `raw_bits` and are
/// followed by 16 bytes of padding.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
unsafe fn unpack_u64<const OUT: u8>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [u64],
) -> usize {
    // Scanned here, so the scan runs at AVX-512 width.
    let shape = TableShape::of(syms, luts);
    let unpack: UnpackTz<u64> = match (shape.pow2, shape.bins) {
        (true, _) => unpack_u64_with::<OUT, TPOW2, LPOW2>,
        (_, ..=16) => unpack_u64_with::<OUT, T64, L16>,
        (_, ..=32) => unpack_u64_with::<OUT, T64, L32>,
        (_, ..=64) => unpack_u64_with::<OUT, T64, LGATHER>,
        (_, ..=128) => unpack_u64_with::<OUT, T128, LGATHER>,
        _ => unpack_u64_with::<OUT, T256, LGATHER>,
    };
    // SAFETY: The caller upholds the block requirements, and each arm only reads the table
    // entries that the shape covers.
    unsafe { unpack(syms, lane_byte_offs, raw_bits, luts, tz, dst) }
}

/// # Safety
///
/// As for [`unpack_u64`], and every ID is below the table size that `T` and `L` cover.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
#[expect(
    clippy::many_single_char_names,
    reason = "the names follow the layout notes at the top of the module"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one kernel, whose state stays in registers"
)]
unsafe fn unpack_u64_with<const OUT: u8, const T: u8, const L: u8>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [u64],
) -> usize {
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
    let sign = _mm512_set1_epi64(i64::MIN);
    let shift_v = _mm512_set1_epi64(i64::from(tz));
    let shifted_mask = _mm512_set1_epi64((u64::MAX << tz) as i64);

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
            let last = (0..4)
                .map(|lane| address(&a[1], lane, 1))
                .fold(0, usize::max);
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
                #[expect(clippy::needless_range_loop, reason = "`u` also picks rows")]
                for u in 0..2 {
                    let s = 2 * half + u;
                    let (ta, tb) = windows(bits, &a[half], u);
                    #[expect(clippy::needless_range_loop, reason = "`h` also picks rows")]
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
                        // For floats, `0x4B` on `(x, x >> 63, sign)` computes `x ^ sign` when
                        // bit 63 is 1 and `!x` when bit 63 is 0.
                        let out_v = match OUT {
                            OUT_UNSIGNED => value,
                            OUT_SIGNED => _mm512_xor_si512(value, sign),
                            OUT_FLOAT_TZ0 => _mm512_ternarylogic_epi64::<0x4B>(
                                value,
                                _mm512_srai_epi64::<63>(value),
                                sign,
                            ),
                            _ => {
                                let shifted = _mm512_sllv_epi64(value, shift_v);
                                _mm512_and_si512(
                                    _mm512_ternarylogic_epi64::<0x4B>(
                                        shifted,
                                        _mm512_srai_epi64::<63>(shifted),
                                        sign,
                                    ),
                                    shifted_mask,
                                )
                            }
                        };
                        _mm512_storeu_si512(out.add(row).cast(), out_v);
                    }
                }
            }
            done = next;
            i += CHUNK;
        }
        match OUT {
            OUT_UNSIGNED => bmi2::unpack_rest(
                &syms[i..],
                cursor_bits(done),
                raw_bits,
                luts,
                &mut dst[i..],
                u64::wrapping_add,
            ),
            OUT_SIGNED => bmi2::unpack_rest(
                &syms[i..],
                cursor_bits(done),
                raw_bits,
                luts,
                &mut dst[i..],
                |b, e| (b ^ (1 << 63)).wrapping_add(e),
            ),
            OUT_FLOAT_TZ0 => bmi2::unpack_rest(
                &syms[i..],
                cursor_bits(done),
                raw_bits,
                luts,
                &mut dst[i..],
                |b, e| ordered_to_f64_tz0(b.wrapping_add(e)).to_bits(),
            ),
            _ => {
                let width_mask = u64::MAX >> tz;
                let top_bit = 1u64 << (63 - tz);
                bmi2::unpack_rest(
                    &syms[i..],
                    cursor_bits(done),
                    raw_bits,
                    luts,
                    &mut dst[i..],
                    |b, e| {
                        ordered_quant_to_f64(b.wrapping_add(e), tz, width_mask, top_bit).to_bits()
                    },
                );
            }
        }
    }
    i
}

/// Lower bounds of `u32` rows: up to 128 entries in eight registers.
const L128: u8 = 4;

/// Output step `u` of a step pair as `u32` rows: dword `k` holds the offset (byte 0) and width
/// (byte 2) of lane `k % 4`, row `4 * u + k / 4`.
macro_rules! row_dwords {
    ($u:expr) => {
        vector!(4, |k| {
            let (lane, j) = (k % 4, 4 * $u + k / 4);
            (8 * lane + j) | (32 + 8 * lane + j) << 16
        })
    };
}
static ROW_DWORDS: [Vector; 2] = [row_dwords!(0), row_dwords!(1)];
/// The lane in byte 1 of each dword, which selects its window.
static DWORD_LANE: Vector = vector!(4, |k| (k % 4) << 8);

/// Unpacks a block into `u32`, `i32`, or `f32` bit patterns according to `OUT`. Returns the
/// rows the vector loop decoded.
///
/// # Safety
///
/// As for [`unpack_u64`], with widths of at most 32 bits.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
unsafe fn unpack_u32<const OUT: u8>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [u32],
) -> usize {
    let shape = TableShape::of(syms, luts);
    let unpack: UnpackTz<u32> = match (shape.pow2, shape.bins) {
        (true, _) => unpack_u32_with::<OUT, TPOW2, LPOW2>,
        (_, ..=32) => unpack_u32_with::<OUT, T64, L32>,
        (_, ..=64) => unpack_u32_with::<OUT, T64, L128>,
        (_, ..=128) => unpack_u32_with::<OUT, T128, L128>,
        _ => unpack_u32_with::<OUT, T256, LGATHER>,
    };
    // SAFETY: As in `unpack_u64`.
    unsafe { unpack(syms, lane_byte_offs, raw_bits, luts, tz, dst) }
}

/// # Safety
///
/// As for [`unpack_u32`], and every ID is below the table size that `T` and `L` cover.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
#[expect(
    clippy::many_single_char_names,
    reason = "the names follow the layout notes at the top of the module"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one kernel, whose state stays in registers"
)]
unsafe fn unpack_u32_with<const OUT: u8, const T: u8, const L: u8>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    tz: u8,
    dst: &mut [u32],
) -> usize {
    let n = syms.len();
    let ids = syms.as_ptr();
    let bits = raw_bits.as_ptr();
    let out = dst.as_mut_ptr();
    let widths = ByteTable::new(&luts.eb);
    let lo = luts.lo.as_ptr();
    let mut low_words = [0u32; 128];
    if L == L32 || L == L128 {
        for (w, &l) in low_words.iter_mut().zip(&luts.lo) {
            *w = l as u32;
        }
    }
    // SAFETY: `low_words` has 128 entries.
    let lowers: [__m512i; 8] = core::array::from_fn(|k| unsafe {
        _mm512_loadu_si512(low_words.as_ptr().add(16 * k).cast())
    });
    let prologue = Prologue::new();
    let step_rows = STEP_ROWS.each_ref().map(|v| v.load());
    let row_dwords = ROW_DWORDS.each_ref().map(|v| v.load());
    let dword_lane = DWORD_LANE.load();
    let fields = _mm512_set1_epi32(0x00ff_00ff);
    let ones = _mm512_set1_epi32(-1);
    let one = _mm512_set1_epi32(1);
    let (id32, id64) = (_mm512_set1_epi32(32), _mm512_set1_epi32(64));
    let sign = _mm512_set1_epi32(i32::MIN);
    let shift_v = _mm512_set1_epi32(i32::from(tz));
    let shifted_mask = _mm512_set1_epi32((u32::MAX << tz) as i32);

    let mut v = cursor_vector(lane_byte_offs.map(|o| o * 8));
    let mut done = v;
    let mut addresses = [[Qwords([0; 8]); 2]; 2];
    let (mut w, mut r) = (_mm512_setzero_si512(), _mm512_setzero_si512());
    let mut i = 0;
    // SAFETY: As in `unpack_u64_with`.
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
            let last = (0..4)
                .map(|lane| address(&a[1], lane, 1))
                .fold(0, usize::max);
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
                #[expect(clippy::needless_range_loop, reason = "`u` also picks rows")]
                for u in 0..2 {
                    let s = 2 * half + u;
                    let (ta, tb) = windows(bits, &a[half], u);
                    // Byte 0 is the offset, byte 1 the lane and byte 2 the width.
                    let y = _mm512_ternarylogic_epi32::<0xEA>(
                        opaque(_mm512_permutexvar_epi8(row_dwords[u], rw)),
                        fields,
                        dword_lane,
                    );
                    let low = _mm512_srli_epi32::<5>(y);
                    let dl = _mm512_permutex2var_epi32(ta, low, tb);
                    let dh = _mm512_permutex2var_epi32(ta, _mm512_add_epi32(low, one), tb);
                    let field = _mm512_shrdv_epi32(dl, dh, y);
                    let keep = _mm512_sllv_epi32(ones, _mm512_srli_epi32::<16>(y));
                    let row = i + 16 * s;
                    let id = _mm512_cvtepu8_epi32(_mm_loadu_si128(ids.add(row).cast()));
                    let base = match L {
                        L32 => _mm512_permutex2var_epi32(lowers[0], id, lowers[1]),
                        // `1 << (id - 1)`, and 0 for ID 0 or IDs past 32.
                        LPOW2 => _mm512_sllv_epi32(one, _mm512_sub_epi32(id, one)),
                        L128 => {
                            let quarter = |q: usize| {
                                _mm512_permutex2var_epi32(lowers[2 * q], id, lowers[2 * q + 1])
                            };
                            let by5 = _mm512_test_epi32_mask(id, id32);
                            _mm512_mask_blend_epi32(
                                _mm512_test_epi32_mask(id, id64),
                                _mm512_mask_blend_epi32(by5, quarter(0), quarter(1)),
                                _mm512_mask_blend_epi32(by5, quarter(2), quarter(3)),
                            )
                        }
                        // The low dword of each `u64` lower bound.
                        _ => _mm512_i32gather_epi32::<8>(id, lo.cast()),
                    };
                    let value = _mm512_add_epi32(_mm512_andnot_si512(keep, field), base);
                    let out_v = match OUT {
                        OUT_UNSIGNED => value,
                        OUT_SIGNED => _mm512_xor_si512(value, sign),
                        OUT_FLOAT_TZ0 => _mm512_ternarylogic_epi32::<0x4B>(
                            value,
                            _mm512_srai_epi32::<31>(value),
                            sign,
                        ),
                        _ => {
                            let shifted = _mm512_sllv_epi32(value, shift_v);
                            _mm512_and_si512(
                                _mm512_ternarylogic_epi32::<0x4B>(
                                    shifted,
                                    _mm512_srai_epi32::<31>(shifted),
                                    sign,
                                ),
                                shifted_mask,
                            )
                        }
                    };
                    _mm512_storeu_si512(out.add(row).cast(), out_v);
                }
            }
            done = next;
            i += CHUNK;
        }
        match OUT {
            OUT_UNSIGNED => bmi2::unpack_rest(
                &syms[i..],
                cursor_bits(done),
                raw_bits,
                luts,
                &mut dst[i..],
                |b, e| b.wrapping_add(e) as u32,
            ),
            OUT_SIGNED => bmi2::unpack_rest(
                &syms[i..],
                cursor_bits(done),
                raw_bits,
                luts,
                &mut dst[i..],
                |b, e| b.wrapping_add(e) as u32 ^ (1 << 31),
            ),
            OUT_FLOAT_TZ0 => bmi2::unpack_rest(
                &syms[i..],
                cursor_bits(done),
                raw_bits,
                luts,
                &mut dst[i..],
                |b, e| ordered_quant_to_f32(b.wrapping_add(e), 0, u32::MAX, 1u32 << 31).to_bits(),
            ),
            _ => {
                let width_mask = u32::MAX >> tz;
                let top_bit = 1u32 << (31 - tz);
                bmi2::unpack_rest(
                    &syms[i..],
                    cursor_bits(done),
                    raw_bits,
                    luts,
                    &mut dst[i..],
                    |b, e| {
                        ordered_quant_to_f32(b.wrapping_add(e), tz, width_mask, top_bit).to_bits()
                    },
                );
            }
        }
    }
    i
}

/// IDs in the order whose looked-up bytes `vpunpck{l,h}bw` turn into row-ordered words.
static LOWER_ORDER: Vector = vector!(1, |k| {
    let (q, i) = (k / 16, k % 16);
    if i < 8 { 8 * q + i } else { 32 + 8 * q + i - 8 }
});
/// Both bytes of word `p` take bits `16 * p + 3..` of the qword, the byte index of its row.
static WORD_BYTE: Vector = vector!(1, |k| 16 * ((k % 8) / 2) + 3);
/// Row `k` of group `g` as a word of its offset (low byte, `r`) and width and lane (high byte,
/// the second table): lane `k % 4`, lane row `k / 4 + 8 * g`.
macro_rules! group_words {
    ($g:expr) => {
        vector!(2, |k| {
            let at = 16 * (k % 4) + k / 4 + 8 * $g;
            at | (at + 64) << 8
        })
    };
}
static GROUP_WORDS: [Vector; 2] = [group_words!(0), group_words!(1)];
/// Broadcast byte 0 of each qword.
static QWORD_BYTE0: Vector = vector!(1, |k| (k % 16) / 8 * 8);
/// The lane of each byte in lane order.
static BYTE_LANE: Vector = vector!(1, |k| k / 16);

/// The `u16` prologue: two groups of eight rows per lane, with a window each.
struct Prologue16 {
    lane_order: __m512i,
    lower_order: __m512i,
    qword_byte0: __m512i,
    byte_lane: __m512i,
}

impl Prologue16 {
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
    fn new() -> Self {
        Self {
            lane_order: LANE_ORDER.load(),
            lower_order: LOWER_ORDER.load(),
            qword_byte0: QWORD_BYTE0.load(),
            byte_lane: BYTE_LANE.load(),
        }
    }

    /// Returns the offsets, the widths and lanes (`w << 3 | lane`), and the lower bounds of
    /// rows 0..32 and 32..64. Stores the window of group `g` as window `g` of `out`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
    fn run<const T: u8>(
        &self,
        ids: __m512i,
        widths: &ByteTable,
        lowers: &[ByteTable; 2],
        v: &mut __m512i,
        out: &mut Addresses,
    ) -> [__m512i; 4] {
        let w = widths.get::<T>(_mm512_permutexvar_epi8(self.lane_order, ids));
        // Inclusive running totals of the eight widths in each qword.
        let x = _mm512_add_epi8(w, _mm512_slli_epi64::<8>(w));
        let x = _mm512_add_epi8(x, _mm512_slli_epi64::<16>(x));
        let x = _mm512_add_epi8(x, _mm512_slli_epi64::<32>(x));
        let group = _mm512_srli_epi64::<56>(x);
        let at = _mm512_add_epi64(*v, _mm512_unpacklo_epi64(_mm512_setzero_si512(), group));
        *v = _mm512_add_epi64(
            *v,
            _mm512_add_epi64(group, _mm512_shuffle_epi32::<0x4E>(group)),
        );
        store_addresses(out, _mm512_srli_epi64::<3>(at));
        let cursor = _mm512_and_si512(
            _mm512_shuffle_epi8(at, self.qword_byte0),
            _mm512_set1_epi8(7),
        );
        let offsets = _mm512_add_epi8(cursor, _mm512_sub_epi8(x, w));
        let lanes = _mm512_or_si512(_mm512_slli_epi16::<3>(w), self.byte_lane);
        let order = _mm512_permutexvar_epi8(self.lower_order, ids);
        let (low, high) = (lowers[0].get::<T>(order), lowers[1].get::<T>(order));
        [
            offsets,
            lanes,
            _mm512_unpacklo_epi8(low, high),
            _mm512_unpackhi_epi8(low, high),
        ]
    }
}

/// Unpacks a block into the low 16 bits of each value, with bit 15 flipped when `SIGNED`.
/// Returns the rows the vector loop decoded.
///
/// # Safety
///
/// As for [`unpack_u64`], with widths of at most 16 bits.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
unsafe fn unpack_u16<const SIGNED: bool>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u16],
) -> usize {
    let shape = TableShape::of(syms, luts);
    let unpack: Unpack<u16> = match shape.bins {
        ..=64 => unpack_u16_with::<SIGNED, T64>,
        65..=128 => unpack_u16_with::<SIGNED, T128>,
        _ => unpack_u16_with::<SIGNED, T256>,
    };
    // SAFETY: As in `unpack_u64`.
    unsafe { unpack(syms, lane_byte_offs, raw_bits, luts, dst) }
}

/// # Safety
///
/// As for [`unpack_u16`], and every ID is below the table size that `T` covers.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
#[expect(
    clippy::many_single_char_names,
    reason = "the names follow the layout notes at the top of the module"
)]
unsafe fn unpack_u16_with<const SIGNED: bool, const T: u8>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u16],
) -> usize {
    let n = syms.len();
    let ids = syms.as_ptr();
    let bits = raw_bits.as_ptr();
    let out = dst.as_mut_ptr();
    let widths = ByteTable::new(&luts.eb);
    // The two low bytes of each lower bound, as byte tables of the size `T` reads.
    let size = match T {
        T64 => 64,
        T128 => 128,
        _ => 256,
    };
    let mut planes = [[0u8; 256]; 2];
    for (k, &l) in luts.lo.iter().enumerate().take(size) {
        [planes[0][k], planes[1][k]] = (l as u16).to_le_bytes();
    }
    let lowers = planes.each_ref().map(|p| ByteTable::new(p));
    let prologue = Prologue16::new();
    let group_words = GROUP_WORDS.each_ref().map(|v| v.load());
    let word_byte = WORD_BYTE.load();
    let next_byte = _mm512_set1_epi16(0x0100);
    let next_word = _mm512_set1_epi16(0x0202);
    let seven = _mm512_set1_epi16(7);
    let ones = _mm512_set1_epi16(-1);
    let sign = _mm512_set1_epi16(if SIGNED { i16::MIN } else { 0 });

    let mut v = cursor_vector(lane_byte_offs.map(|o| o * 8));
    let mut done = v;
    let mut addresses = [Qwords([0; 8]); 2];
    let mut state = [_mm512_setzero_si512(); 4];
    let mut i = 0;
    // SAFETY: Loads of IDs and stores of rows stay below `n`. Window loads happen only after
    // the window of every lane's second group was checked against the end of `raw_bits`, and
    // each lane's first window starts before its second.
    unsafe {
        if n >= CHUNK {
            state = prologue.run::<T>(
                _mm512_loadu_si512(ids.cast()),
                &widths,
                &lowers,
                &mut v,
                &mut addresses[0],
            );
        }
        while i + CHUNK <= n {
            let a = addresses[(i / CHUNK) & 1];
            let last = (0..4).map(|lane| address(&a, lane, 1)).fold(0, usize::max);
            if last + WINDOW > raw_bits.len() {
                break;
            }
            let [offsets, lanes, lo_a, lo_b] = state;
            let next = v;
            if i + 2 * CHUNK <= n {
                state = prologue.run::<T>(
                    _mm512_loadu_si512(ids.add(i + CHUNK).cast()),
                    &widths,
                    &lowers,
                    &mut v,
                    &mut addresses[(i / CHUNK + 1) & 1],
                );
            }
            for (g, base) in [lo_a, lo_b].into_iter().enumerate() {
                let (ta, tb) = windows(bits, &a, g);
                let y = _mm512_permutex2var_epi8(offsets, group_words[g], lanes);
                // `y >> 3` is the row's byte in its window plus 32 bytes per lane.
                let low = _mm512_add_epi16(_mm512_multishift_epi64_epi8(word_byte, y), next_byte);
                let wl = _mm512_permutex2var_epi8(ta, low, tb);
                let wh = _mm512_permutex2var_epi8(ta, _mm512_add_epi16(low, next_word), tb);
                let field = _mm512_shrdv_epi16(wl, wh, _mm512_and_si512(y, seven));
                let keep = _mm512_sllv_epi16(ones, _mm512_srli_epi16::<11>(y));
                let value = _mm512_add_epi16(_mm512_andnot_si512(keep, field), base);
                _mm512_storeu_si512(out.add(i + 32 * g).cast(), _mm512_xor_si512(value, sign));
            }
            done = next;
            i += CHUNK;
        }
        bmi2::unpack_rest(
            &syms[i..],
            cursor_bits(done),
            raw_bits,
            luts,
            &mut dst[i..],
            |b, e| b.wrapping_add(e) as u16 ^ if SIGNED { 1 << 15 } else { 0 },
        );
    }
    i
}
