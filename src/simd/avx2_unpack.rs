// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! AVX2 (with BMI2) 4-way unpackers.
//!
//! A 16-row step reads two 16-byte windows per lane, one per pair of rows, with `vpshufb`. Each
//! field is left-justified and shifted back down, so it needs no mask. The `u64` kernel takes
//! Pow2 tables, whose bound is the leading one just above each field; with explicit tables, even
//! of 4 or 8 bins in registers, it measured no faster than the BMI2 reader. The `u16` and `u32`
//! (and `f32`) kernels read one 16-byte window per lane and step (up to 16 bits for 16-bit
//! outputs and up to 25 bits for 32-bit outputs) and gather entries of tables over 32 bins.

use core::arch::asm;
use core::arch::x86_64::__m256i;
use core::arch::x86_64::_mm_cvtsi32_si128;
use core::arch::x86_64::_mm_loadu_si128;
use core::arch::x86_64::_mm_srli_si128;
use core::arch::x86_64::_mm_store_si128;
use core::arch::x86_64::_mm256_add_epi8;
use core::arch::x86_64::_mm256_add_epi16;
use core::arch::x86_64::_mm256_add_epi32;
use core::arch::x86_64::_mm256_and_si256;
use core::arch::x86_64::_mm256_andnot_si256;
use core::arch::x86_64::_mm256_blendv_epi8;
use core::arch::x86_64::_mm256_blendv_ps;
use core::arch::x86_64::_mm256_broadcastsi128_si256;
use core::arch::x86_64::_mm256_castps_si256;
use core::arch::x86_64::_mm256_castsi128_si256;
use core::arch::x86_64::_mm256_castsi256_ps;
use core::arch::x86_64::_mm256_castsi256_si128;
use core::arch::x86_64::_mm256_cvtepu8_epi32;
use core::arch::x86_64::_mm256_i32gather_epi32;
use core::arch::x86_64::_mm256_inserti128_si256;
use core::arch::x86_64::_mm256_load_si256;
use core::arch::x86_64::_mm256_loadu_si256;
use core::arch::x86_64::_mm256_or_si256;
use core::arch::x86_64::_mm256_packus_epi16;
use core::arch::x86_64::_mm256_packus_epi32;
use core::arch::x86_64::_mm256_permute2x128_si256;
use core::arch::x86_64::_mm256_permute4x64_epi64;
use core::arch::x86_64::_mm256_permutevar8x32_epi32;
use core::arch::x86_64::_mm256_set1_epi8;
use core::arch::x86_64::_mm256_set1_epi16;
use core::arch::x86_64::_mm256_set1_epi32;
use core::arch::x86_64::_mm256_set1_epi64x;
use core::arch::x86_64::_mm256_setr_epi32;
use core::arch::x86_64::_mm256_setzero_si256;
use core::arch::x86_64::_mm256_shuffle_epi8;
use core::arch::x86_64::_mm256_sll_epi32;
use core::arch::x86_64::_mm256_slli_epi16;
use core::arch::x86_64::_mm256_slli_epi32;
use core::arch::x86_64::_mm256_sllv_epi32;
use core::arch::x86_64::_mm256_sllv_epi64;
use core::arch::x86_64::_mm256_srai_epi32;
use core::arch::x86_64::_mm256_srli_epi16;
use core::arch::x86_64::_mm256_srli_epi32;
use core::arch::x86_64::_mm256_srlv_epi32;
use core::arch::x86_64::_mm256_srlv_epi64;
use core::arch::x86_64::_mm256_store_si256;
use core::arch::x86_64::_mm256_storeu_si256;
use core::arch::x86_64::_mm256_sub_epi8;
use core::arch::x86_64::_mm256_sub_epi32;
use core::arch::x86_64::_mm256_subs_epu8;
use core::arch::x86_64::_mm256_unpackhi_epi8;
use core::arch::x86_64::_mm256_unpackhi_epi32;
use core::arch::x86_64::_mm256_unpackhi_epi64;
use core::arch::x86_64::_mm256_unpacklo_epi8;
use core::arch::x86_64::_mm256_unpacklo_epi32;
use core::arch::x86_64::_mm256_unpacklo_epi64;
use core::arch::x86_64::_mm256_xor_si256;

use super::Kernel;
use super::Narrow;
use super::PackedBlock;
use super::TableShape;
use super::bmi2;
use crate::float::ordered_quant_to_f32;
use crate::pack::DecodeLuts;
use crate::pack::decode::MAX_SINGLE_WORD_BITS;
use crate::pack::decode::MAX_U32_BITS;

/// Rows per step.
pub(super) const STEP: usize = 16;
/// Bytes of each window.
const WINDOW: usize = 16;

/// Whether the kernel takes this table. A Pow2 field needs room for its leading one after up to
/// 7 bits of offset, so its widths stop at 56 bits (bin 57).
#[inline]
pub(super) fn supports(shape: TableShape) -> bool {
    shape.pow2 && shape.bins <= 58
}

/// A quick filter before the scan of the IDs: Pow2 tables start `0, 1, 2, 4`.
#[inline]
fn may_support(luts: &DecodeLuts) -> bool {
    luts.lo[1..4] == crate::POW2_LOWERS[1..4]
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

/// Two address buffers: lane `l`'s window for pair `p` at `8 * slot + 4 * p + l`.
#[repr(C, align(32))]
struct Addresses([u32; 16]);

/// The 16-byte windows at `address(low)` and `address(high)`, one per half.
///
/// # Safety
///
/// Both windows must lie in `bits`.
#[inline]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn windows(
    bits: *const u8,
    address: impl Fn(usize) -> usize,
    low: usize,
    high: usize,
) -> __m256i {
    // SAFETY: The caller checked that the windows lie in `bits`.
    unsafe {
        _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(bits.add(address(low)).cast())),
            _mm_loadu_si128(bits.add(address(high)).cast()),
        )
    }
}

/// What a step's prologue leaves for the step.
#[derive(Clone, Copy)]
struct Front {
    /// Byte offset of each row in its window.
    bytes: __m256i,
    /// Left shift that puts the top of each field at bit 63.
    left: __m256i,
    /// Right shift that brings the field back down.
    right: __m256i,
}

/// The unpackers for AVX2 with BMI2.
pub(super) struct Avx2Bmi2;

impl Avx2Bmi2 {
    /// Unpacks a block directly into `f32` values when AVX2 + BMI2 are available and every row's
    /// remainder width is at most [`MAX_U32_BITS`] (`25`).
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
        if !(super::has_avx2()
            && super::has_bmi2()
            && b.raw_bits.len() < 1 << 31
            && b.suits_vector_or_scan(MAX_U32_BITS, luts))
        {
            return None;
        }
        // SAFETY: `f32` and `u32` have identical layout and every bit pattern is valid.
        let rows = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()) };
        // SAFETY: CPU features and widths were checked, and the caller upholds the bounds.
        unsafe { unpack_u32::<OUT_FLOAT>(b.syms, b.lane_byte_offs, b.raw_bits, luts, 0, tz, rows) }
    }
}

impl Kernel<u64> for Avx2Bmi2 {
    #[inline]
    unsafe fn try_unpack(b: PackedBlock<'_>, luts: &DecodeLuts, dst: &mut [u64]) -> Option<usize> {
        if !(super::has_avx2()
            && super::has_bmi2()
            && may_support(luts)
            && b.raw_bits.len() < 1 << 31
            && b.suits_vector_or_scan(MAX_SINGLE_WORD_BITS, luts))
        {
            return None;
        }
        // SAFETY: The CPU features and widths were checked, and the caller upholds the bounds.
        unsafe { unpack_u64::<false>(b.syms, b.lane_byte_offs, b.raw_bits, luts, dst) }
    }
}

impl Kernel<i64> for Avx2Bmi2 {
    #[inline]
    unsafe fn try_unpack(b: PackedBlock<'_>, luts: &DecodeLuts, dst: &mut [i64]) -> Option<usize> {
        if !(super::has_avx2()
            && super::has_bmi2()
            && may_support(luts)
            && b.raw_bits.len() < 1 << 31
            && b.suits_vector_or_scan(MAX_SINGLE_WORD_BITS, luts))
        {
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
    // SAFETY: The caller upholds the block requirements, and `supports` checked the table.
    Some(unsafe { unpack_u64_pow2::<SIGNED>(syms, lane_byte_offs, raw_bits, luts, dst) })
}

/// # Safety
///
/// As for [`unpack_u64`], `raw_bits` is shorter than 2 GiB, and the IDs index a Pow2 table up
/// to bin 57.
#[target_feature(enable = "avx2,bmi2")]
#[expect(
    clippy::many_single_char_names,
    reason = "the names follow the layout notes at the top of the module"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one kernel, whose state stays in registers"
)]
unsafe fn unpack_u64_pow2<const SIGNED: bool>(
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
    let lane_order = LANE_ORDER.load();
    let dword_byte0 = DWORD_BYTE0.load();
    let qword_bytes = QWORD_BYTES.load();
    let pair_rows = PAIR_ROWS.each_ref().map(|r| r.each_ref().map(|v| v.load()));
    let pair_counts = PAIR_COUNTS
        .each_ref()
        .map(|r| r.each_ref().map(|v| v.load()));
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
        let w = _mm256_subs_epu8(lanes, one);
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
        let right = _mm256_sub_epi8(sixty_four, lanes);
        let left = _mm256_sub_epi8(right, _mm256_and_si256(o, seven));
        let moved = _mm256_add_epi32(*bit, total);
        *at = _mm256_add_epi32(*at, _mm256_srli_epi32::<3>(moved));
        *bit = _mm256_and_si256(moved, _mm256_set1_epi32(7));
        Front { bytes, left, right }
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
            let Front { bytes, left, right } = f;
            let (at_next, bit_next) = (at, bit);
            if i + 2 * STEP <= n {
                f = front(i + STEP, &mut at, &mut bit);
            }
            for p in 0..2 {
                let fields: [__m256i; 2] = core::array::from_fn(|g| {
                    // SAFETY: The windows were checked against the end of `raw_bits`.
                    let win = unsafe { windows(bits, a, 4 * p + g, 4 * p + g + 2) };
                    let take = _mm256_add_epi8(
                        opaque(_mm256_shuffle_epi8(bytes, pair_rows[p][g])),
                        qword_bytes,
                    );
                    let d = _mm256_shuffle_epi8(win, take);
                    let u =
                        _mm256_sllv_epi64(d, opaque(_mm256_shuffle_epi8(left, pair_counts[p][g])));
                    let u = _mm256_or_si256(u, leading_one);
                    _mm256_srlv_epi64(u, opaque(_mm256_shuffle_epi8(right, pair_counts[p][g])))
                });
                let rows = [
                    opaque(_mm256_unpacklo_epi64(fields[0], fields[1])),
                    opaque(_mm256_unpackhi_epi64(fields[0], fields[1])),
                ];
                for (h, value) in rows.into_iter().enumerate() {
                    let row = i + 8 * p + 4 * h;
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
    let cursors = cursor_bits(at_done, bit_done);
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

/// Where the narrow kernels take widths and bounds from: an 8-, 16- or 32-entry table, the Pow2
/// rule, or gathered entries.
const W16: u8 = 0;
const WPOW2: u8 = 1;
const W32: u8 = 2;
const WGATHER: u8 = 3;
const W8: u8 = 4;

/// Output mode for [`unpack_u32_with`].
const OUT_INT: u8 = 0;
const OUT_SIGNED_POW2: u8 = 1;
const OUT_FLOAT: u8 = 2;

/// Two 16-entry byte tables in both halves, looked up by the low five bits of each byte.
#[derive(Clone, Copy)]
struct ByteTable32([__m256i; 2]);

impl ByteTable32 {
    #[inline]
    #[target_feature(enable = "avx2,bmi2")]
    fn new(bytes: &[u8; 32]) -> Self {
        // SAFETY: The two loads cover the 32 bytes.
        Self(core::array::from_fn(|h| unsafe {
            _mm256_broadcastsi128_si256(_mm_loadu_si128(bytes.as_ptr().add(16 * h).cast()))
        }))
    }

    #[inline]
    #[target_feature(enable = "avx2,bmi2")]
    fn get<const W: u8>(&self, idx: __m256i) -> __m256i {
        let low = opaque(_mm256_shuffle_epi8(self.0[0], idx));
        if W == W32 {
            // Bit 4 of each index moves to bit 7, which picks the second table.
            let high = opaque(_mm256_shuffle_epi8(self.0[1], idx));
            _mm256_blendv_epi8(low, high, _mm256_slli_epi16::<3>(idx))
        } else {
            low
        }
    }
}

/// The first 32 bytes of a table, with entries past `bins` cleared.
fn first_32(table: impl Fn(usize) -> u8, bins: usize) -> [u8; 32] {
    core::array::from_fn(|k| if k < bins { table(k) } else { 0 })
}

/// The lane cursors in bits, from byte addresses and bit offsets.
#[inline]
#[target_feature(enable = "avx2,bmi2")]
fn cursor_bits(at: __m256i, bit: __m256i) -> [usize; 4] {
    let mut a = [0u32; 8];
    let mut b = [0u32; 8];
    // SAFETY: Both arrays are 32 bytes.
    unsafe {
        _mm256_storeu_si256(a.as_mut_ptr().cast(), at);
        _mm256_storeu_si256(b.as_mut_ptr().cast(), bit);
    }
    core::array::from_fn(|l| a[l] as usize * 8 + b[l] as usize)
}

/// Half `h` of the register for lanes `2 * k` and `2 * k + 1` takes lane `2 * k + h`: its rows
/// as zero-extended dwords (`DWORDS`), or as their byte repeated four times.
macro_rules! lane_rows {
    ($k:expr, $dwords:expr) => {
        bytes!(|b| {
            let (h, i) = (b / 16, b % 16);
            let at = 4 * (2 * $k + h) + i / 4;
            if $dwords && i % 4 != 0 { 0x80 } else { at }
        })
    };
}
static LANE_DWORDS: [Vector; 2] = [lane_rows!(0, true), lane_rows!(1, true)];
static LANE_BYTES: [Vector; 2] = [lane_rows!(0, false), lane_rows!(1, false)];
/// After `vpackusdw` and `vpermd`, each half holds words `a0 a1 b0 b1 c0 c1 d0 d1` of lanes
/// `a..d`; this puts them in row order.
static WORD_ORDER: Vector = bytes!(|b| {
    let i = b % 16;
    let w = i / 2;
    2 * ((w % 4) * 2 + w / 4) + (i & 1)
});

/// What a `u16` step's prologue leaves for the step.
#[derive(Clone, Copy)]
struct Front16 {
    ids: __m256i,
    lanes: __m256i,
    widths: __m256i,
    bytes: __m256i,
    shift: __m256i,
    /// With [`WGATHER`], `lo | eb << 16` of the rows of lanes 0 and 1, then 2 and 3.
    gathered: [__m256i; 2],
}

impl<T: Narrow> Kernel<T> for Avx2Bmi2 {
    #[inline]
    unsafe fn try_unpack(b: PackedBlock<'_>, luts: &DecodeLuts, dst: &mut [T]) -> Option<usize> {
        if !(super::has_avx2() && super::has_bmi2() && b.raw_bits.len() < 1 << 31) {
            return None;
        }
        match size_of::<T>() {
            2 => {
                if !b.suits_vector_or_scan(16, luts) {
                    return None;
                }
                // SAFETY: A 2-byte `Narrow` output has the layout of `u16`.
                let rows =
                    unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()) };
                // SAFETY: The CPU features and widths were checked, and the caller upholds bounds.
                unsafe {
                    if T::SIGN == 0 {
                        unpack_u16::<false>(b.syms, b.lane_byte_offs, b.raw_bits, luts, rows)
                    } else {
                        unpack_u16::<true>(b.syms, b.lane_byte_offs, b.raw_bits, luts, rows)
                    }
                }
            }
            4 => {
                if !b.suits_vector_or_scan(MAX_U32_BITS, luts) {
                    return None;
                }
                // SAFETY: A 4-byte `Narrow` output has the layout of `u32`.
                let rows =
                    unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()) };
                let sign_xor = if T::SIGN == 0 { 0 } else { 1u32 << 31 };
                // SAFETY: The CPU features and widths were checked, and the caller upholds bounds.
                unsafe {
                    unpack_u32::<OUT_INT>(
                        b.syms,
                        b.lane_byte_offs,
                        b.raw_bits,
                        luts,
                        sign_xor,
                        0,
                        rows,
                    )
                }
            }
            _ => None,
        }
    }
}

/// Unpacks a block into the low 16 bits of each value, with bit 15 flipped when `SIGNED`.
/// Returns the rows the vector loop decoded, or `None`, writing nothing, for a block of 2 GiB or
/// more, whose byte addresses don't fit the 32-bit lanes.
///
/// # Safety
///
/// As for [`unpack_u64`], with widths of at most 16 bits.
#[target_feature(enable = "avx2,bmi2")]
unsafe fn unpack_u16<const SIGNED: bool>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    dst: &mut [u16],
) -> Option<usize> {
    if raw_bits.len() >= 1 << 31 {
        return None;
    }
    let shape = TableShape::of(syms, luts);
    let unpack = match (shape.pow2, shape.bins) {
        (true, _) => unpack_u16_with::<SIGNED, WPOW2>,
        (_, ..=16) => unpack_u16_with::<SIGNED, W16>,
        (_, ..=32) => unpack_u16_with::<SIGNED, W32>,
        _ => unpack_u16_with::<SIGNED, WGATHER>,
    };
    // SAFETY: The caller upholds the block requirements, and each arm only reads the table
    // entries that the shape covers.
    Some(unsafe { unpack(syms, lane_byte_offs, raw_bits, luts, shape.bins, dst) })
}

/// # Safety
///
/// As for [`unpack_u16`], and every ID is below the table size that `W` covers.
#[target_feature(enable = "avx2,bmi2")]
#[expect(
    clippy::many_single_char_names,
    reason = "the names follow the layout notes at the top of the module"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one kernel, whose state stays in registers"
)]
unsafe fn unpack_u16_with<const SIGNED: bool, const W: u8>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    bin_count: usize,
    dst: &mut [u16],
) -> usize {
    let n = syms.len();
    let ids = syms.as_ptr();
    let bits = raw_bits.as_ptr();
    let out = dst.as_mut_ptr();
    let small = W == W16 || W == W32;
    let table_len = if small { bin_count } else { 0 };
    let widths = ByteTable32::new(&first_32(|k| luts.eb[k], table_len));
    let lowers = [
        ByteTable32::new(&first_32(|k| luts.lo[k] as u8, table_len)),
        ByteTable32::new(&first_32(|k| (luts.lo[k] >> 8) as u8, table_len)),
    ];
    let sign = _mm256_set1_epi16(if SIGNED { i16::MIN } else { 0 });
    let mut entries = [0u32; 256];
    if W == WGATHER {
        for (k, e) in entries.iter_mut().enumerate().take(bin_count) {
            *e = u32::from(luts.lo[k] as u16) | u32::from(luts.eb[k]) << 16;
        }
    }
    let lane_order = LANE_ORDER.load();
    let dword_byte0 = DWORD_BYTE0.load();
    let lane_dwords = LANE_DWORDS.each_ref().map(|v| v.load());
    let lane_bytes = LANE_BYTES.each_ref().map(|v| v.load());
    let word_order = WORD_ORDER.load();
    let pack_order = _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7);
    let gathered_widths = _mm256_setr_epi32(0, 4, 1, 5, 0, 4, 1, 5);
    let byte_steps = _mm256_set1_epi32(0x0302_0100);
    let ones = _mm256_set1_epi32(-1);
    let one = _mm256_set1_epi32(1);
    let low16 = _mm256_set1_epi32(0xffff);

    let [a, b, c, d] = lane_byte_offs.map(|o| o as i32);
    let mut at = _mm256_setr_epi32(a, b, c, d, a, b, c, d);
    let mut bit = _mm256_set1_epi32(0);
    let mut addresses = Addresses([0; 16]);
    let slots = addresses.0.as_mut_ptr();

    // Widths, offsets and the lanes' window addresses of the step at row `i`; moves the cursors
    // past it. Each lane reads one window, at its cursor byte.
    let front = |i: usize, at: &mut __m256i, bit: &mut __m256i| -> Front16 {
        // SAFETY: Row `i + 15` is in the block.
        let row_order =
            opaque(unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(ids.add(i).cast())) });
        let lanes = opaque(_mm256_shuffle_epi8(row_order, lane_order));
        let mut gathered = [_mm256_setzero_si256(); 2];
        let w = match W {
            WPOW2 => _mm256_subs_epu8(lanes, _mm256_set1_epi8(1)),
            WGATHER => {
                for (k, g) in gathered.iter_mut().enumerate() {
                    let idx = _mm256_shuffle_epi8(lanes, lane_dwords[k]);
                    // SAFETY: The table has 256 entries.
                    *g = unsafe { _mm256_i32gather_epi32::<4>(entries.as_ptr().cast(), idx) };
                }
                let p = _mm256_packus_epi32(
                    _mm256_srli_epi32::<16>(gathered[0]),
                    _mm256_srli_epi32::<16>(gathered[1]),
                );
                let p = _mm256_packus_epi16(p, p);
                _mm256_permutevar8x32_epi32(p, gathered_widths)
            }
            _ => widths.get::<W>(lanes),
        };
        let x = _mm256_add_epi8(w, _mm256_slli_epi32::<8>(w));
        let x = _mm256_add_epi8(x, _mm256_slli_epi32::<16>(x));
        let total = _mm256_srli_epi32::<24>(x);
        // SAFETY: Slot `(i / 16) & 1` is in bounds and 32-byte aligned.
        unsafe {
            _mm_store_si128(
                slots.add(8 * ((i / STEP) & 1)).cast(),
                _mm256_castsi256_si128(*at),
            );
        }
        let r = _mm256_add_epi8(
            opaque(_mm256_shuffle_epi8(*bit, dword_byte0)),
            _mm256_sub_epi8(x, w),
        );
        let moved = _mm256_add_epi32(*bit, total);
        *at = _mm256_add_epi32(*at, _mm256_srli_epi32::<3>(moved));
        *bit = _mm256_and_si256(moved, _mm256_set1_epi32(7));
        Front16 {
            ids: row_order,
            lanes,
            widths: w,
            bytes: _mm256_and_si256(_mm256_srli_epi16::<3>(r), _mm256_set1_epi8(0x1f)),
            shift: _mm256_and_si256(r, _mm256_set1_epi8(7)),
            gathered,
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
            if (0..4).map(a).fold(0, usize::max) + WINDOW > raw_bits.len() {
                break;
            }
            let c = f;
            let (at_next, bit_next) = (at, bit);
            if i + 2 * STEP <= n {
                f = front(i + STEP, &mut at, &mut bit);
            }
            let rows: [__m256i; 2] = core::array::from_fn(|k| {
                // SAFETY: The windows were checked against the end of `raw_bits`.
                let win = unsafe { windows(bits, a, 2 * k, 2 * k + 1) };
                let take = _mm256_add_epi8(
                    opaque(_mm256_shuffle_epi8(c.bytes, lane_bytes[k])),
                    byte_steps,
                );
                let d = _mm256_shuffle_epi8(win, take);
                let field =
                    _mm256_srlv_epi32(d, opaque(_mm256_shuffle_epi8(c.shift, lane_dwords[k])));
                let wd = if W == WGATHER {
                    _mm256_srli_epi32::<16>(c.gathered[k])
                } else {
                    opaque(_mm256_shuffle_epi8(c.widths, lane_dwords[k]))
                };
                let value = _mm256_andnot_si256(_mm256_sllv_epi32(ones, wd), field);
                // The pack below saturates, so these bounds wrap to 16 bits first.
                match W {
                    WPOW2 => {
                        let id = opaque(_mm256_shuffle_epi8(c.lanes, lane_dwords[k]));
                        let base = _mm256_sllv_epi32(one, _mm256_sub_epi32(id, one));
                        _mm256_and_si256(_mm256_add_epi32(value, base), low16)
                    }
                    WGATHER => _mm256_and_si256(_mm256_add_epi32(value, c.gathered[k]), low16),
                    _ => value,
                }
            });
            let p = _mm256_packus_epi32(rows[0], rows[1]);
            let p = _mm256_shuffle_epi8(
                opaque(_mm256_permutevar8x32_epi32(p, pack_order)),
                word_order,
            );
            let p = if small {
                let (low, high) = (lowers[0].get::<W>(c.ids), lowers[1].get::<W>(c.ids));
                let base = _mm256_permute2x128_si256::<0x20>(
                    opaque(_mm256_unpacklo_epi8(low, high)),
                    opaque(_mm256_unpackhi_epi8(low, high)),
                );
                _mm256_add_epi16(p, base)
            } else {
                p
            };
            // SAFETY: Rows `i..i + 16` are in the block.
            unsafe { _mm256_storeu_si256(out.add(i).cast(), _mm256_xor_si256(p, sign)) };
            (at_done, bit_done) = (at_next, bit_next);
            i += STEP;
        }
    }
    // SAFETY: `i` is a multiple of 4, the cursors address row `i`, and the caller guarantees
    // the 16 bytes of padding.
    unsafe {
        let cursors = cursor_bits(at_done, bit_done);
        bmi2::unpack_rest(
            &syms[i..],
            cursors,
            raw_bits,
            luts,
            &mut dst[i..],
            |b, e| b.wrapping_add(e) as u16 ^ if SIGNED { 1 << 15 } else { 0 },
        );
    }
    i
}

/// Blends 32-bit lanes of `a` (bit 31 of `mask` is 0) and `b` (bit 31 of `mask` is 1).
#[inline]
#[target_feature(enable = "avx2,bmi2")]
fn blend_u32(a: __m256i, b: __m256i, mask: __m256i) -> __m256i {
    _mm256_castps_si256(_mm256_blendv_ps(
        _mm256_castsi256_ps(a),
        _mm256_castsi256_ps(b),
        _mm256_castsi256_ps(mask),
    ))
}

/// Up to 32 `u32` lower bounds held in four 256-bit registers and looked up with `vpermd`.
#[derive(Clone, Copy)]
struct LoTable32([__m256i; 4]);

impl LoTable32 {
    #[inline]
    #[target_feature(enable = "avx2,bmi2")]
    fn new(values: &[u32; 32]) -> Self {
        // SAFETY: Four unaligned 32-byte loads cover the 32 `u32`s.
        Self(core::array::from_fn(|k| unsafe {
            _mm256_loadu_si256(values.as_ptr().add(8 * k).cast())
        }))
    }

    #[inline]
    #[target_feature(enable = "avx2,bmi2")]
    fn get<const W: u8>(&self, idx: __m256i) -> __m256i {
        let a = _mm256_permutevar8x32_epi32(self.0[0], idx);
        match W {
            W8 => a,
            W16 => {
                let b = _mm256_permutevar8x32_epi32(self.0[1], idx);
                blend_u32(a, b, _mm256_slli_epi32::<28>(idx))
            }
            _ => {
                let b = _mm256_permutevar8x32_epi32(self.0[1], idx);
                let c = _mm256_permutevar8x32_epi32(self.0[2], idx);
                let d = _mm256_permutevar8x32_epi32(self.0[3], idx);
                let bit3 = _mm256_slli_epi32::<28>(idx);
                let bit4 = _mm256_slli_epi32::<27>(idx);
                blend_u32(blend_u32(a, b, bit3), blend_u32(c, d, bit3), bit4)
            }
        }
    }
}

/// Unpacks a block into 32-bit values (`u32`, `i32`, or `f32` bit patterns) using one 16-byte
/// window per lane per 16-row step (`max_ebits <= 25`).
///
/// # Safety
///
/// As for [`unpack_u64`], with every ID in `syms` having width at most [`MAX_U32_BITS`].
#[target_feature(enable = "avx2,bmi2")]
unsafe fn unpack_u32<const OUT: u8>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    sign_xor: u32,
    tz: u8,
    dst: &mut [u32],
) -> Option<usize> {
    if raw_bits.len() >= 1 << 31 {
        return None;
    }
    let shape = TableShape::of(syms, luts);
    let pow2 = shape.pow2 && shape.bins <= usize::from(MAX_U32_BITS) + 2;
    // SAFETY: The caller upholds the block bounds and each arm covers every ID in `syms`.
    let done = unsafe {
        if pow2 {
            if OUT == OUT_INT && sign_xor != 0 {
                unpack_u32_with::<OUT_SIGNED_POW2, WPOW2>(
                    syms,
                    lane_byte_offs,
                    raw_bits,
                    luts,
                    shape.bins,
                    sign_xor,
                    tz,
                    dst,
                )
            } else {
                unpack_u32_with::<OUT, WPOW2>(
                    syms,
                    lane_byte_offs,
                    raw_bits,
                    luts,
                    shape.bins,
                    0,
                    tz,
                    dst,
                )
            }
        } else {
            let unpack = match shape.bins {
                ..=8 => unpack_u32_with::<OUT, W8>,
                9..=16 => unpack_u32_with::<OUT, W16>,
                17..=32 => unpack_u32_with::<OUT, W32>,
                _ => unpack_u32_with::<OUT, WGATHER>,
            };
            unpack(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                shape.bins,
                sign_xor,
                tz,
                dst,
            )
        }
    };
    Some(done)
}

/// # Safety
///
/// As for [`unpack_u32`], and every ID in `syms` fits the table mode `W`.
#[target_feature(enable = "avx2,bmi2")]
#[expect(
    clippy::many_single_char_names,
    reason = "the names follow the layout notes at the top of the module"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one kernel, whose state stays in registers"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "matches unpack_u16_with plus sign_xor and float tz"
)]
unsafe fn unpack_u32_with<const OUT: u8, const W: u8>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    bin_count: usize,
    sign_xor: u32,
    tz: u8,
    dst: &mut [u32],
) -> usize {
    let n = syms.len();
    let ids = syms.as_ptr();
    let bits = raw_bits.as_ptr();
    let out = dst.as_mut_ptr();
    let small = W == W8 || W == W16 || W == W32;
    let table_len = if small { bin_count } else { 0 };
    let widths = ByteTable32::new(&first_32(|k| luts.eb[k], table_len));
    let mut lo_small = [0u32; 32];
    if small {
        for (k, slot) in lo_small.iter_mut().enumerate().take(bin_count) {
            *slot = (luts.lo[k] as u32) ^ sign_xor;
        }
    }
    let lowers = LoTable32::new(&lo_small);
    let mut eb_entries = [0u32; 256];
    let mut lo_entries = [0u32; 256];
    if W == WGATHER {
        for k in 0..bin_count {
            eb_entries[k] = u32::from(luts.eb[k]);
            lo_entries[k] = (luts.lo[k] as u32) ^ sign_xor;
        }
    }
    let lane_order = LANE_ORDER.load();
    let dword_byte0 = DWORD_BYTE0.load();
    let lane_dwords = LANE_DWORDS.each_ref().map(|v| v.load());
    let lane_bytes = LANE_BYTES.each_ref().map(|v| v.load());
    let gathered_widths = _mm256_setr_epi32(0, 4, 1, 5, 0, 4, 1, 5);
    let byte_steps = _mm256_set1_epi32(0x0302_0100);
    let ones = _mm256_set1_epi32(-1);
    let one = _mm256_set1_epi32(1);
    let sign_v = _mm256_set1_epi32(i32::MIN);
    let shift_128 = _mm_cvtsi32_si128(i32::from(tz));
    let low_mask = _mm256_set1_epi32(((u32::MAX << tz) & 0x7fff_ffff) as i32);

    let [a, b, c, d] = lane_byte_offs.map(|o| o as i32);
    let mut at = _mm256_setr_epi32(a, b, c, d, a, b, c, d);
    let mut bit = _mm256_set1_epi32(0);
    let mut addresses = Addresses([0; 16]);
    let slots = addresses.0.as_mut_ptr();

    let front = |i: usize, at: &mut __m256i, bit: &mut __m256i| -> Front16 {
        // SAFETY: Row `i + 15` is in the block.
        let row_order =
            opaque(unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(ids.add(i).cast())) });
        let lanes = opaque(_mm256_shuffle_epi8(row_order, lane_order));
        let mut gathered = [_mm256_setzero_si256(); 2];
        let w = match W {
            WPOW2 => _mm256_subs_epu8(lanes, _mm256_set1_epi8(1)),
            WGATHER => {
                for (k, g) in gathered.iter_mut().enumerate() {
                    let idx = _mm256_shuffle_epi8(lanes, lane_dwords[k]);
                    // SAFETY: `eb_entries` has 256 entries.
                    *g = unsafe { _mm256_i32gather_epi32::<4>(eb_entries.as_ptr().cast(), idx) };
                }
                let p = _mm256_packus_epi32(gathered[0], gathered[1]);
                let p = _mm256_packus_epi16(p, p);
                _mm256_permutevar8x32_epi32(p, gathered_widths)
            }
            _ => widths.get::<W>(lanes),
        };
        let x = _mm256_add_epi8(w, _mm256_slli_epi32::<8>(w));
        let x = _mm256_add_epi8(x, _mm256_slli_epi32::<16>(x));
        let total = _mm256_srli_epi32::<24>(x);
        // SAFETY: Slot `(i / 16) & 1` is in bounds and 32-byte aligned.
        unsafe {
            _mm_store_si128(
                slots.add(8 * ((i / STEP) & 1)).cast(),
                _mm256_castsi256_si128(*at),
            );
        }
        let r = _mm256_add_epi8(
            opaque(_mm256_shuffle_epi8(*bit, dword_byte0)),
            _mm256_sub_epi8(x, w),
        );
        let moved = _mm256_add_epi32(*bit, total);
        *at = _mm256_add_epi32(*at, _mm256_srli_epi32::<3>(moved));
        *bit = _mm256_and_si256(moved, _mm256_set1_epi32(7));
        Front16 {
            ids: row_order,
            lanes,
            widths: w,
            bytes: _mm256_and_si256(_mm256_srli_epi16::<3>(r), _mm256_set1_epi8(0x1f)),
            shift: _mm256_and_si256(r, _mm256_set1_epi8(7)),
            gathered,
        }
    };

    let finish = |v: __m256i| -> __m256i {
        match OUT {
            OUT_SIGNED_POW2 => _mm256_xor_si256(v, sign_v),
            OUT_FLOAT => {
                let shifted = _mm256_sll_epi32(v, shift_128);
                let flipped = _mm256_xor_si256(shifted, sign_v);
                let neg = _mm256_srai_epi32::<31>(flipped);
                _mm256_xor_si256(flipped, _mm256_and_si256(neg, low_mask))
            }
            _ => v,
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
            if (0..4).map(a).fold(0, usize::max) + WINDOW > raw_bits.len() {
                break;
            }
            let c = f;
            let (at_next, bit_next) = (at, bit);
            if i + 2 * STEP <= n {
                f = front(i + STEP, &mut at, &mut bit);
            }
            let rows: [__m256i; 2] = core::array::from_fn(|k| {
                // SAFETY: The windows were checked against the end of `raw_bits`.
                let win = unsafe { windows(bits, a, 2 * k, 2 * k + 1) };
                let take = _mm256_add_epi8(
                    opaque(_mm256_shuffle_epi8(c.bytes, lane_bytes[k])),
                    byte_steps,
                );
                let d = _mm256_shuffle_epi8(win, take);
                let field =
                    _mm256_srlv_epi32(d, opaque(_mm256_shuffle_epi8(c.shift, lane_dwords[k])));
                let wd = if W == WGATHER {
                    c.gathered[k]
                } else {
                    opaque(_mm256_shuffle_epi8(c.widths, lane_dwords[k]))
                };
                let value = _mm256_andnot_si256(_mm256_sllv_epi32(ones, wd), field);
                if W == WPOW2 {
                    let id = opaque(_mm256_shuffle_epi8(c.lanes, lane_dwords[k]));
                    let base = _mm256_sllv_epi32(one, _mm256_sub_epi32(id, one));
                    _mm256_add_epi32(value, base)
                } else {
                    value
                }
            });
            // Transpose `[l0 | l1]` and `[l2 | l3]` into row-order `[r0..r8]` and `[r8..r16]`.
            let p0 = _mm256_permute2x128_si256::<0x20>(rows[0], rows[1]);
            let p1 = _mm256_permute2x128_si256::<0x31>(rows[0], rows[1]);
            let mut out0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpacklo_epi32(p0, p1));
            let mut out1 = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpackhi_epi32(p0, p1));
            if W != WPOW2 {
                let id128 = _mm256_castsi256_si128(c.ids);
                let idx0 = _mm256_cvtepu8_epi32(id128);
                let idx1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(id128));
                let (lo0, lo1) = if small {
                    (lowers.get::<W>(idx0), lowers.get::<W>(idx1))
                } else {
                    // SAFETY: `lo_entries` has 256 entries.
                    unsafe {
                        (
                            _mm256_i32gather_epi32::<4>(lo_entries.as_ptr().cast(), idx0),
                            _mm256_i32gather_epi32::<4>(lo_entries.as_ptr().cast(), idx1),
                        )
                    }
                };
                out0 = _mm256_add_epi32(out0, lo0);
                out1 = _mm256_add_epi32(out1, lo1);
            }
            // SAFETY: Rows `i..i + 16` are in the block.
            unsafe {
                _mm256_storeu_si256(out.add(i).cast(), finish(out0));
                _mm256_storeu_si256(out.add(i + 8).cast(), finish(out1));
            }
            (at_done, bit_done) = (at_next, bit_next);
            i += STEP;
        }
    }
    // SAFETY: `i` is a multiple of 4, the cursors address row `i`, and the caller guarantees
    // the 16 bytes of padding.
    unsafe {
        let cursors = cursor_bits(at_done, bit_done);
        if OUT == OUT_FLOAT {
            let wm = u32::MAX >> tz;
            let tb = 1u32 << (31 - tz);
            bmi2::unpack_rest(
                &syms[i..],
                cursors,
                raw_bits,
                luts,
                &mut dst[i..],
                |b, e| ordered_quant_to_f32(b.wrapping_add(e), tz, wm, tb).to_bits(),
            );
        } else {
            bmi2::unpack_rest(
                &syms[i..],
                cursors,
                raw_bits,
                luts,
                &mut dst[i..],
                |b, e| (b.wrapping_add(e) as u32) ^ sign_xor,
            );
        }
    }
    i
}
