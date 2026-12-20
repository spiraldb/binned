// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX2 (with BMI2) 4-way unpackers for small and Pow2 tables.
//!
//! A 16-row step reads two 16-byte windows per lane, one per pair of rows, with `vpshufb`. Each
//! field is left-justified and shifted back down, so it needs no mask, and a Pow2 bound is the
//! leading one just above it. Bounds come from registers: at most 8 bins, or Pow2 up to bin 57.

use core::arch::asm;
use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm256_add_epi8;
use core::arch::x86_64::_mm256_add_epi32;
use core::arch::x86_64::_mm256_add_epi64;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_blend_epi32;
use core::arch::x86_64::_mm256_broadcastsi128_si256;
use core::arch::x86_64::_mm256_castsi128_si256;
use core::arch::x86_64::_mm256_inserti128_si256;
use core::arch::x86_64::_mm256_load_si256;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_permutevar8x32_epi32;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_set1_epi32;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setr_epi32;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_slli_epi32;
use core::arch::x86_64::_mm256_sllv_epi64;
use core::arch::x86_64::_mm256_srli_epi16;
use core::arch::x86_64::_mm256_srli_epi32;
use core::arch::x86_64::_mm256_srlv_epi64;
use core::arch::x86_64::_mm256_store_si256;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_sub_epi8;
use core::arch::x86_64::_mm256_subs_epu8;
use core::arch::x86_64::_mm256_unpackhi_epi64;
use core::arch::x86_64::_mm256_unpacklo_epi64;
use core::arch::x86_64::_mm256_xor_si256;

use super::Kernel;
use super::PackedBlock;
use super::TableShape;
use super::Unpack;
use super::bmi2;
use crate::pack::DecodeLuts;
use crate::pack::decode::MAX_SINGLE_WORD_BITS;

/// Rows per step.
pub(super) const STEP: usize = 16;
/// Bytes of each window.
const WINDOW: usize = 16;

/// Widths and lower bounds from one register (`<= 4` bins), computed for Pow2, or two registers
/// (`<= 8`).
const L4: u8 = 0;
const LPOW2: u8 = 1;
const L8: u8 = 2;

/// Whether the kernel takes this table. Larger tables need gathers, which cost more than the
/// BMI2 reader. A Pow2 field also needs room for its leading one after up to 7 bits of offset,
/// so its widths stop at 56 bits (bin 57).
#[inline]
pub(super) fn supports(shape: TableShape) -> bool {
    shape.bins <= 8 || (shape.pow2 && shape.bins <= 58)
}

/// A quick filter before the scan of the IDs: tables with an empty 9th entry usually have at
/// most 8 bins, and Pow2 tables start `0, 1, 2, 4`.
#[inline]
fn may_support(luts: &DecodeLuts) -> bool {
    (luts.lo[8] == 0 && luts.eb[8] == 0) || luts.lo[1..4] == crate::POW2_LOWERS[1..4]
}

/// Stops LLVM from merging shuffles across this point.
#[inline]
#[target_feature(enable = "avx2,bmi2")]
fn opaque(mut x: __m256i) -> __m256i {
    // SAFETY: An empty template leaves the register unchanged.
    unsafe {
        asm!("/* {0} */", inout(ymm_reg) x, options(pure, nomem, nostack, preserves_flags));
    }
    x
}

#[repr(C, align(32))]
struct Vector([u8; 32]);

impl Vector {
    #[inline]
    #[target_feature(enable = "avx2,bmi2")]
    fn load(&self) -> __m256i {
        // SAFETY: The array is 32 bytes and 32-byte aligned.
        unsafe { _mm256_load_si256(self.0.as_ptr().cast()) }
    }
}

/// A vector constant from one value per byte.
macro_rules! bytes {
    (|$b:ident| $f:expr) => {{
        let mut a = [0u8; 32];
        let mut $b = 0;
        while $b < 32 {
            a[$b] = $f as u8;
            $b += 1;
        }
        Vector(a)
    }};
}

/// IDs in lane order within each half: byte `4 * lane + j` takes row `4 * j + lane`.
static LANE_ORDER: Vector = bytes!(|b| {
    let i = b % 16;
    4 * (i % 4) + i / 4
});
/// Broadcast byte 0 of each dword.
static DWORD_BYTE0: Vector = bytes!(|b| (b % 16) / 4 * 4);
/// Byte `0..8` of each qword.
static QWORD_BYTES: Vector = bytes!(|b| b % 8);
/// Qword `k` of half `h` in the register of pair `p` and lane `g`: lane `g + 2 * h`, row
/// `2 * p + k`. With `ZERO`, only the qword's low byte is kept, for shift counts.
macro_rules! pair_rows {
    ($p:expr, $g:expr, $zero:expr) => {
        bytes!(|b| {
            let (h, k) = (b / 16, (b % 16) / 8);
            if $zero && b % 8 != 0 {
                0x80
            } else {
                4 * ($g + 2 * h) + 2 * $p + k
            }
        })
    };
}
static PAIR_ROWS: [[Vector; 2]; 2] = [
    [pair_rows!(0, 0, false), pair_rows!(0, 1, false)],
    [pair_rows!(1, 0, false), pair_rows!(1, 1, false)],
];
static PAIR_COUNTS: [[Vector; 2]; 2] = [
    [pair_rows!(0, 0, true), pair_rows!(0, 1, true)],
    [pair_rows!(1, 0, true), pair_rows!(1, 1, true)],
];
/// Both dwords of qword `k` take the ID of row `4 * c + k`.
macro_rules! row_ids {
    ($c:expr) => {
        bytes!(|b| if b % 4 == 0 { 4 * $c + b / 8 } else { 0x80 })
    };
}
static ROW_IDS: [Vector; 4] = [row_ids!(0), row_ids!(1), row_ids!(2), row_ids!(3)];

/// Two address buffers: lane `l`'s window for pair `p` at `8 * slot + 4 * p + l`.
#[repr(C, align(32))]
struct Addresses([u32; 16]);

/// What a step's prologue leaves for the step.
#[derive(Clone, Copy)]
struct Front {
    /// The step's IDs in row order, in both halves.
    row_order: __m256i,
    /// Byte offset of each row in its window.
    bytes: __m256i,
    /// Left shift that puts the top of each field at bit 63.
    left: __m256i,
    /// Right shift that brings the field back down.
    right: __m256i,
}

/// The unpackers for AVX2 with BMI2.
pub(super) struct Avx2Bmi2;

impl Kernel<u64> for Avx2Bmi2 {
    #[inline]
    unsafe fn try_unpack(b: PackedBlock<'_>, luts: &DecodeLuts, dst: &mut [u64]) -> Option<usize> {
        if !(b.suits_vector(MAX_SINGLE_WORD_BITS) && super::has_avx2() && super::has_bmi2()) {
            return None;
        }
        // SAFETY: The CPU features and widths were checked, and the caller upholds the bounds.
        unsafe { unpack_u64::<false>(b.syms, b.lane_byte_offs, b.raw_bits, luts, dst) }
    }
}

impl Kernel<i64> for Avx2Bmi2 {
    #[inline]
    unsafe fn try_unpack(b: PackedBlock<'_>, luts: &DecodeLuts, dst: &mut [i64]) -> Option<usize> {
        if !(b.suits_vector(MAX_SINGLE_WORD_BITS) && super::has_avx2() && super::has_bmi2()) {
            return None;
        }
        // SAFETY: `i64` and `u64` have the same layout.
        let bits = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()) };
        // SAFETY: As for `u64`.
        unsafe { unpack_u64::<true>(b.syms, b.lane_byte_offs, b.raw_bits, luts, bits) }
    }
}

/// Unpacks a block into `u64` values, or into `i64` bit patterns when `SIGNED`, if the kernel
/// takes its table. Returns the rows the vector loop decoded, or `None`, writing nothing, if
/// the kernel does not take the block.
///
/// # Safety
///
/// The CPU supports AVX2 and BMI2. `dst.len() == syms.len()`, every ID's width is at most 57
/// bits, and the lanes start at `lane_byte_offs` in `raw_bits` and are followed by 16 bytes of
/// padding.
#[target_feature(enable = "avx2,bmi2")]
unsafe fn unpack_u64<const SIGNED: bool>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u64],
) -> Option<usize> {
    // Byte addresses live in 32-bit lanes.
    if raw_bits.len() >= 1 << 31 || !may_support(luts) {
        return None;
    }
    let shape = TableShape::of(syms, luts);
    if !supports(shape) {
        return None;
    }
    let unpack: Unpack<u64> = match (shape.pow2, shape.bins) {
        (true, _) => unpack_u64_with::<SIGNED, LPOW2>,
        (_, ..=4) => unpack_u64_with::<SIGNED, L4>,
        _ => unpack_u64_with::<SIGNED, L8>,
    };
    // SAFETY: The caller upholds the block requirements, and `supports` limits the IDs to what
    // each arm's tables cover.
    Some(unsafe { unpack(syms, lane_byte_offs, raw_bits, luts, dst) })
}

/// # Safety
///
/// As for [`unpack_u64`], `raw_bits` is shorter than 2 GiB, and every ID is below the table
/// size that `L` covers.
#[target_feature(enable = "avx2,bmi2")]
#[expect(
    clippy::many_single_char_names,
    reason = "the names follow the layout notes at the top of the module"
)]
unsafe fn unpack_u64_with<const SIGNED: bool, const L: u8>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u64],
) -> usize {
    let n = syms.len();
    let ids = syms.as_ptr();
    let bits = raw_bits.as_ptr();
    let out = dst.as_mut_ptr();
    // SAFETY: Both tables are at least 16 entries long.
    let widths = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(luts.eb.as_ptr().cast())) };
    // Low dwords of the first 8 bounds, then their high dwords. With 4 bins, one register
    // holds both halves of all of them.
    let mut halves = [0u32; 16];
    let m = if L == L8 { 8 } else { 4 };
    for k in 0..m {
        (halves[k], halves[m + k]) = (luts.lo[k] as u32, (luts.lo[k] >> 32) as u32);
    }
    // SAFETY: `halves` has 16 dwords.
    let (lo0, lo1) = unsafe {
        (
            _mm256_loadu_si256(halves.as_ptr().cast()),
            _mm256_loadu_si256(halves.as_ptr().add(8).cast()),
        )
    };
    let lane_order = LANE_ORDER.load();
    let dword_byte0 = DWORD_BYTE0.load();
    let qword_bytes = QWORD_BYTES.load();
    let pair_rows = PAIR_ROWS.each_ref().map(|r| r.each_ref().map(|v| v.load()));
    let pair_counts = PAIR_COUNTS
        .each_ref()
        .map(|r| r.each_ref().map(|v| v.load()));
    let row_ids = ROW_IDS.each_ref().map(|v| v.load());
    let high_dword = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
    let upper_half = _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1);
    let one = _mm256_set1_epi8(1);
    let seven = _mm256_set1_epi8(7);
    let sixty_four = _mm256_set1_epi8(64);
    let leading_one = _mm256_set1_epi64x(i64::MIN);
    let sign = _mm256_set1_epi64x(if SIGNED { i64::MIN } else { 0 });

    // Lane cursors as byte addresses and bit offsets, repeated in both halves.
    let [a, b, c, d] = lane_byte_offs.map(|o| o as i32);
    let mut at = _mm256_setr_epi32(a, b, c, d, a, b, c, d);
    let mut bit = _mm256_set1_epi32(0);
    let mut addresses = Addresses([0; 16]);
    let slots = addresses.0.as_mut_ptr();

    // Widths, offsets and window addresses of the step at row `i`; moves the cursors past it.
    // SAFETY (for the closure's body): it is called only for steps that end at or before `n`.
    let front = |i: usize, at: &mut __m256i, bit: &mut __m256i| -> Front {
        // SAFETY: Row `i + 15` is in the block.
        let row_order = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(ids.add(i).cast())) };
        let row_order = opaque(row_order);
        let lanes = opaque(_mm256_shuffle_epi8(row_order, lane_order));
        let w = if L == LPOW2 {
            _mm256_subs_epu8(lanes, one)
        } else {
            opaque(_mm256_shuffle_epi8(widths, lanes))
        };
        let x = _mm256_add_epi8(w, _mm256_slli_epi32::<8>(w));
        let x = _mm256_add_epi8(x, _mm256_slli_epi32::<16>(x));
        let total = _mm256_srli_epi32::<24>(x);
        // Bit offset of each row from its lane's cursor byte.
        let r = _mm256_add_epi8(
            opaque(_mm256_shuffle_epi8(*bit, dword_byte0)),
            _mm256_sub_epi8(x, w),
        );
        // The second pair's window starts at the byte of its first row: byte 2's offset, rounded
        // down to a byte.
        let second = _mm256_and_si256(r, _mm256_set1_epi32(0x00f8_0000));
        let window = _mm256_add_epi32(
            *at,
            _mm256_and_si256(_mm256_srli_epi32::<19>(second), upper_half),
        );
        // SAFETY: Slot `(i / 16) & 1` is in bounds and 32-byte aligned.
        unsafe { _mm256_store_si256(slots.add(8 * ((i / STEP) & 1)).cast(), window) };
        let o = _mm256_sub_epi8(r, _mm256_or_si256(second, _mm256_slli_epi32::<8>(second)));
        let bytes = _mm256_and_si256(_mm256_srli_epi16::<3>(o), _mm256_set1_epi8(0x1f));
        // Pow2 fields are `64 - id` from the top, so ID 0 shifts everything out.
        let right = _mm256_sub_epi8(sixty_four, if L == LPOW2 { lanes } else { w });
        let left = _mm256_sub_epi8(right, _mm256_and_si256(o, seven));
        let moved = _mm256_add_epi32(*bit, total);
        *at = _mm256_add_epi32(*at, _mm256_srli_epi32::<3>(moved));
        *bit = _mm256_and_si256(moved, _mm256_set1_epi32(7));
        Front {
            row_order,
            bytes,
            left,
            right,
        }
    };

    let mut i = 0;
    let (mut at_done, mut bit_done) = (at, bit);
    if n >= STEP {
        let mut f = front(0, &mut at, &mut bit);
        while i + STEP <= n {
            let slot = 8 * ((i / STEP) & 1);
            // SAFETY: The slot is in bounds.
            let a = |k: usize| unsafe { core::ptr::read_volatile(slots.add(slot + k)) } as usize;
            // Each lane's second window starts after its first. The callers do not promise
            // that lane 3 comes last in memory.
            if (4..8).map(a).fold(0, usize::max) + WINDOW > raw_bits.len() {
                break;
            }
            let Front {
                row_order,
                bytes,
                left,
                right,
            } = f;
            let (at_next, bit_next) = (at, bit);
            if i + 2 * STEP <= n {
                f = front(i + STEP, &mut at, &mut bit);
            }
            for p in 0..2 {
                let fields: [__m256i; 2] = core::array::from_fn(|g| {
                    // SAFETY: The windows were checked against the end of `raw_bits`.
                    let win = unsafe {
                        _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(_mm_loadu_si128(bits.add(a(4 * p + g)).cast())),
                            _mm_loadu_si128(bits.add(a(4 * p + g + 2)).cast()),
                        )
                    };
                    let take = _mm256_add_epi8(
                        opaque(_mm256_shuffle_epi8(bytes, pair_rows[p][g])),
                        qword_bytes,
                    );
                    let d = _mm256_shuffle_epi8(win, take);
                    let u =
                        _mm256_sllv_epi64(d, opaque(_mm256_shuffle_epi8(left, pair_counts[p][g])));
                    let u = if L == LPOW2 {
                        _mm256_or_si256(u, leading_one)
                    } else {
                        u
                    };
                    _mm256_srlv_epi64(u, opaque(_mm256_shuffle_epi8(right, pair_counts[p][g])))
                });
                let rows = [
                    opaque(_mm256_unpacklo_epi64(fields[0], fields[1])),
                    opaque(_mm256_unpackhi_epi64(fields[0], fields[1])),
                ];
                for (h, value) in rows.into_iter().enumerate() {
                    let row = i + 8 * p + 4 * h;
                    let value = if L == LPOW2 {
                        value
                    } else {
                        let id = opaque(_mm256_shuffle_epi8(row_order, row_ids[2 * p + h]));
                        let base = if L == L8 {
                            _mm256_blend_epi32::<0xaa>(
                                _mm256_permutevar8x32_epi32(lo0, id),
                                _mm256_permutevar8x32_epi32(lo1, id),
                            )
                        } else {
                            _mm256_permutevar8x32_epi32(lo0, _mm256_add_epi32(id, high_dword))
                        };
                        _mm256_add_epi64(value, base)
                    };
                    // SAFETY: Rows `row..row + 4` are in the block.
                    unsafe {
                        _mm256_storeu_si256(out.add(row).cast(), _mm256_xor_si256(value, sign));
                    }
                }
            }
            (at_done, bit_done) = (at_next, bit_next);
            i += STEP;
        }
    }
    let mut a = [0u32; 8];
    let mut b = [0u32; 8];
    // SAFETY: Both arrays are 32 bytes.
    unsafe {
        _mm256_storeu_si256(a.as_mut_ptr().cast(), at_done);
        _mm256_storeu_si256(b.as_mut_ptr().cast(), bit_done);
    }
    let cursors: [usize; 4] = core::array::from_fn(|l| a[l] as usize * 8 + b[l] as usize);
    // SAFETY: `i` is a multiple of 4, the cursors address row `i`, and the caller guarantees
    // the 16 bytes of padding.
    unsafe {
        let sign = if SIGNED { 1 << 63 } else { 0 };
        bmi2::unpack_rest(
            &syms[i..],
            cursors,
            raw_bits,
            luts,
            &mut dst[i..],
            |b, e| (b ^ sign).wrapping_add(e),
        );
    }
    i
}
