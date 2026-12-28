// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! ISA-specific SIMD kernels for 4-way interleaved packing and unpacking.
//!
//! On x86-64, AVX-512 with VBMI2 unpacks `u64` and `i64` remainders of up to
//! 57 bits, and 32- and 16-bit outputs whose remainders fit them. AVX2 with
//! BMI2 does so for `u64` and `i64` with Pow2 tables, and for `u16` and `i16`
//! with any table. BMI2 extracts the rest and wide unshifted float remainders.
//! AVX2 and AVX-512 also vectorize the float conversion when each remainder
//! fits in a single unaligned word. Zero-width dictionaries of at most eight
//! (AVX2) or sixteen (AVX-512F) entries use permutations.

use crate::pack::DecodeLuts;
#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::pack::decode::MAX_SINGLE_WORD_BITS;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
    not(miri)
))]
mod arm_encode;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx2_unpack;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod avx512_vbmi;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod bmi2;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod dictionary;
#[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
mod neon;
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little",
    not(miri)
))]
mod neon_narrow;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod pow2;
mod validate;

pub(crate) use validate::scan_block_pow2;
pub(crate) use validate::scan_block_table;

/// Whether the CPU has every listed feature: detected at run time with `std`, and otherwise
/// known only from the compile-time target features.
#[cfg(all(target_arch = "x86_64", not(miri)))]
macro_rules! cpu_has {
    ($($feature:tt),+) => {{
        #[cfg(feature = "std")]
        {
            $(std::arch::is_x86_feature_detected!($feature))&&+
        }
        #[cfg(not(feature = "std"))]
        {
            cfg!(all($(target_feature = $feature),+))
        }
    }};
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_avx512f() -> bool {
    cpu_has!("avx512f")
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_avx2() -> bool {
    cpu_has!("avx2")
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_bmi2() -> bool {
    cpu_has!("bmi2")
}

/// AVX-512 F, BW, VBMI and VBMI2 with BMI2, for the integer unpackers.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn has_avx512_vbmi2() -> bool {
    cpu_has!("avx512f", "avx512bw", "avx512vbmi", "avx512vbmi2", "bmi2")
}

/// Expand a zero-width dictionary block through a register permutation.
///
/// # Safety
///
/// `dst` must have one writable 64-bit slot per ID.
#[inline]
pub(crate) unsafe fn try_expand_dictionary(
    syms: &[u8],
    luts: &DecodeLuts,
    dst: *mut u64,
    convert: impl Fn(u64) -> u64,
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        // SAFETY: The caller supplies one slot per ID.
        unsafe { dictionary::try_expand(syms, luts, dst, convert) }
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = (syms, luts, dst, convert);
        false
    }
}

/// Whether an integer vector kernel decodes a block of one ID faster than a shared cursor.
/// The AVX-512 VBMI2 kernels measured faster; the BMI2 and NEON readers slower.
#[inline]
pub(crate) fn vector_takes_repeated() -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        has_avx512_vbmi2()
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        false
    }
}

/// The part of a block's bin table that its IDs can reach.
#[cfg(all(
    not(miri),
    any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    )
))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TableShape {
    /// One more than the block's largest ID.
    pub(crate) bins: usize,
    /// Whether those entries match the implicit Pow2 table, so they can be computed.
    pub(crate) pow2: bool,
}

#[cfg(all(
    not(miri),
    any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    )
))]
impl TableShape {
    /// Vector kernels look entries up by the low bits of an ID, so they size their tables by
    /// the IDs present, not by the table.
    #[inline]
    pub(crate) fn of(syms: &[u8], luts: &DecodeLuts) -> Self {
        let bins = usize::from(syms.iter().fold(0, |a, &b| a.max(b))) + 1;
        let pow2 = bins <= crate::POW2_LOWERS.len()
            && luts.lo[..bins] == crate::POW2_LOWERS[..bins]
            && luts.eb[..bins] == crate::POW2_EBITS[..bins];
        Self { bins, pow2 }
    }
}

/// One specialisation of a vector unpacker, picked per block. Returns the rows its vector loop
/// decoded.
#[cfg(all(target_arch = "x86_64", not(miri)))]
type Unpack<T> = unsafe fn(&[u8], [usize; 4], &[u8], &DecodeLuts, &mut [T]) -> usize;

/// One block's packed IDs and remainders, as the `unpack_block_4way_*` functions take them.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[derive(Clone, Copy)]
struct PackedBlock<'a> {
    syms: &'a [u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &'a [u8],
    max_ebits: u8,
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
impl PackedBlock<'_> {
    /// Whether a vector kernel for widths of at most `max_bits` should take the block: it has a
    /// chunk to pay off, and every lane's first window fits. Blocks whose lanes are empty or
    /// nearly so sit at the end of `raw_bits`, and the scalar reader is faster for them.
    #[inline]
    fn suits_vector(&self, max_bits: u8) -> bool {
        (1..=max_bits).contains(&self.max_ebits)
            && self.syms.len() >= avx512_vbmi::CHUNK
            && self
                .lane_byte_offs
                .iter()
                .all(|&o| o + avx512_vbmi::WINDOW <= self.raw_bits.len())
    }
}

/// A vector unpacker into `T` for one instruction set. Each kernel checks the CPU and the block
/// itself, so the dispatchers try them in order.
#[cfg(all(target_arch = "x86_64", not(miri)))]
trait Kernel<T> {
    /// Unpacks `block` if the CPU supports the kernel and the kernel takes the block. Returns
    /// the rows its vector loop decoded, the BMI2 reader having decoded the rest, or `None`,
    /// writing nothing.
    ///
    /// # Safety
    ///
    /// Same preconditions as [`crate::pack::unpack_block_4way_u64`].
    unsafe fn try_unpack(block: PackedBlock<'_>, luts: &DecodeLuts, dst: &mut [T])
    -> Option<usize>;
}

/// Packs narrow Pow2 blocks with SIMD, preserving the scalar stream layout.
///
/// # Safety
///
/// `max_ebits` bounds every remainder width and `syms.len() == vals.len()`.
/// Each lane has space for `vals.len() / 4 + vals.len() % 4` remainders at that
/// width, plus 16 bytes of trailing slack.
#[inline]
pub(crate) unsafe fn try_pack_pow2(
    vals: &[u64],
    syms: &mut [u8],
    max_ebits: u8,
    lanes: [&mut [u8]; 4],
) -> Option<[usize; 4]> {
    if max_ebits > 28 {
        return None;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if vals.len() >= 8 && has_avx2() {
        let has_cd = cpu_has!("avx512cd");
        if has_avx512f() && has_cd {
            // SAFETY: Required CPU features were checked. Caller guarantees lane capacity.
            return Some(unsafe { pow2::pack_avx512(vals, syms, lanes) });
        }
        // SAFETY: AVX2 was checked. Caller guarantees lane capacity.
        return Some(unsafe { pow2::pack_avx2(vals, syms, lanes) });
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    ))]
    if vals.len() >= 64 {
        let lanes = lanes.map(<[u8]>::as_mut_ptr);
        let has_sve = {
            #[cfg(feature = "std")]
            {
                std::arch::is_aarch64_feature_detected!("sve")
            }
            #[cfg(not(feature = "std"))]
            {
                cfg!(target_feature = "sve")
            }
        };
        // SAFETY: Feature checks passed and the caller upholds the buffer bounds.
        return Some(unsafe {
            if has_sve {
                arm_encode::pack_sve(vals, syms, lanes)
            } else {
                arm_encode::pack_neon(vals, syms, lanes)
            }
        });
    }
    let _ = (vals, syms, lanes);
    None
}

/// Dispatches to an ISA-specific SIMD 4-way `u64` unpacker if available. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_u64`].
#[inline]
pub(crate) unsafe fn try_unpack_4way_u64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [u64],
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        let block = PackedBlock {
            syms,
            lane_byte_offs,
            raw_bits,
            max_ebits,
        };
        // SAFETY: The caller upholds the block bounds.
        let taken = unsafe { avx512_vbmi::Avx512Vbmi2::try_unpack(block, luts, dst) }
            // SAFETY: As above.
            .or_else(|| unsafe { avx2_unpack::Avx2Bmi2::try_unpack(block, luts, dst) });
        if taken.is_some() {
            return true;
        }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits > 0 && has_bmi2() {
        // SAFETY: BMI2 was checked and the caller upholds the block bounds.
        unsafe {
            bmi2::unpack(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                dst,
                u64::wrapping_add,
            );
        }
        return true;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // Remainder decoding needs a full NEON chunk. The zero-width
        // dictionary loop can still expand four or eight IDs at a time.
        if syms.len() < 16 && max_ebits != 0 {
            return false;
        }
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_u64_neon(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst);
        }
        true
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    {
        let _ = (syms, lane_byte_offs, raw_bits, luts, max_ebits, dst);
        false
    }
}

/// An output narrower than `u64`: the low bits of each decoded value, with the top bit flipped
/// for signed outputs, whose values are ordered by flipping their sign bit.
pub(crate) trait Narrow: Copy {
    /// The bit that signed outputs flip, or 0.
    const SIGN: u64;

    /// The low bits of `value`.
    fn truncate(value: u64) -> Self;

    /// The row for a decoded `u64` value.
    #[inline]
    fn narrow(value: u64) -> Self {
        Self::truncate(value ^ Self::SIGN)
    }
}

macro_rules! impl_narrow {
    ($($ty:ty: $sign:expr),+ $(,)?) => {$(
        impl Narrow for $ty {
            const SIGN: u64 = $sign;

            #[inline]
            fn truncate(value: u64) -> Self {
                value as $ty
            }
        }
    )+};
}

impl_narrow!(u32: 0, i32: 1 << 31, u16: 0, i16: 1 << 15);

/// Rows from which flipping a copy of the 4 KiB bounds table beats an XOR per row.
#[cfg(all(target_arch = "x86_64", not(miri)))]
const FLIP_COPY_ROWS: usize = 512;

/// A copy of `luts` whose lower bounds have their `sign` bit flipped.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
fn flip_lowers(luts: &DecodeLuts, sign: u64) -> DecodeLuts {
    DecodeLuts {
        lo: luts.lo.map(|lower| lower ^ sign),
        eb: luts.eb,
        mask: luts.mask,
    }
}

/// Dispatches to an ISA-specific 4-way unpacker into a narrow output if available. Returns
/// `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_u64`].
#[inline]
pub(crate) unsafe fn try_unpack_4way_narrow<T: Narrow>(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [T],
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        let block = PackedBlock {
            syms,
            lane_byte_offs,
            raw_bits,
            max_ebits,
        };
        // SAFETY: The caller upholds the block bounds.
        let taken = unsafe { avx512_vbmi::Avx512Vbmi2::try_unpack(block, luts, dst) }
            // SAFETY: As above.
            .or_else(|| unsafe { avx2_unpack::Avx2Bmi2::try_unpack(block, luts, dst) });
        if taken.is_some() {
            return true;
        }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits > 0 && has_bmi2() {
        if T::SIGN != 0 && syms.len() >= FLIP_COPY_ROWS {
            // Flipping a copy of the bounds keeps the XOR out of the per-row loop: the low bits
            // of `(lower ^ sign) + extra` are those of `(lower + extra) ^ sign`.
            let flipped = flip_lowers(luts, T::SIGN);
            // SAFETY: BMI2 was checked and the caller upholds the block bounds.
            unsafe {
                bmi2::unpack(
                    syms,
                    lane_byte_offs,
                    raw_bits,
                    &flipped,
                    max_ebits,
                    dst,
                    |base, extra| T::truncate(base.wrapping_add(extra)),
                );
            }
        } else {
            // SAFETY: As above.
            unsafe {
                bmi2::unpack(
                    syms,
                    lane_byte_offs,
                    raw_bits,
                    luts,
                    max_ebits,
                    dst,
                    |base, extra| T::narrow(base.wrapping_add(extra)),
                );
            }
        }
        return true;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_narrow_neon(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                dst,
            );
        }
        true
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    {
        let _ = (syms, lane_byte_offs, raw_bits, luts, max_ebits, dst);
        false
    }
}

/// Dispatches to an ISA-specific SIMD 4-way `i64` unpacker if available. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_i64`].
#[inline]
pub(crate) unsafe fn try_unpack_4way_i64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [i64],
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        let block = PackedBlock {
            syms,
            lane_byte_offs,
            raw_bits,
            max_ebits,
        };
        // SAFETY: The caller upholds the block bounds.
        let taken = unsafe { avx512_vbmi::Avx512Vbmi2::try_unpack(block, luts, dst) }
            // SAFETY: As above.
            .or_else(|| unsafe { avx2_unpack::Avx2Bmi2::try_unpack(block, luts, dst) });
        if taken.is_some() {
            return true;
        }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits > 0 && has_bmi2() {
        // Flipping a copy of the bounds keeps the XOR out of the per-row loop, once the block
        // has enough rows to pay for the copy.
        if syms.len() >= FLIP_COPY_ROWS {
            let flipped = flip_lowers(luts, 1 << 63);
            // SAFETY: BMI2 was checked and the caller upholds the block bounds.
            unsafe {
                bmi2::unpack(
                    syms,
                    lane_byte_offs,
                    raw_bits,
                    &flipped,
                    max_ebits,
                    dst,
                    |base, extra| base.wrapping_add(extra).cast_signed(),
                );
            }
        } else {
            // SAFETY: As above.
            unsafe {
                bmi2::unpack(
                    syms,
                    lane_byte_offs,
                    raw_bits,
                    luts,
                    max_ebits,
                    dst,
                    |base, extra| (base ^ 1 << 63).wrapping_add(extra).cast_signed(),
                );
            }
        }
        return true;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // For short signed blocks the scalar reader can flip the sign bit
        // per result more cheaply than NEON can bias all 256 table entries.
        if syms.len() <= 128 {
            return false;
        }
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_i64_neon(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst);
        }
        true
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    {
        let _ = (syms, lane_byte_offs, raw_bits, luts, max_ebits, dst);
        false
    }
}

/// Dispatches to an ISA-specific SIMD 4-way `f64` unpacker if available. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_f64`].
#[inline]
pub(crate) unsafe fn try_unpack_4way_f64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    tz: u8,
    dst: &mut [f64],
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if max_ebits > MAX_SINGLE_WORD_BITS && tz == 0 && has_bmi2() {
        // SAFETY: BMI2 was checked and the caller upholds the block bounds.
        unsafe {
            bmi2::unpack_wide_f64(syms, lane_byte_offs, raw_bits, luts, dst);
        }
        return true;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // Remainder decoding needs a full NEON chunk. The zero-width
        // dictionary loop can still expand four or eight IDs at a time.
        if syms.len() < 16 && max_ebits != 0 {
            return false;
        }
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon::unpack_block_4way_f64_neon(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                tz,
                dst,
            );
        }
        true
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if (1..=MAX_SINGLE_WORD_BITS).contains(&max_ebits) {
            let block = PackedBlock {
                syms,
                lane_byte_offs,
                raw_bits,
                max_ebits,
            };
            // SAFETY: The caller upholds the block bounds and `tz <= 52`.
            if unsafe { avx512_vbmi::Avx512Vbmi2::try_unpack_f64(block, luts, tz, dst) }.is_some() {
                return true;
            }
            if has_avx512f() {
                // SAFETY: Runtime/compile-time AVX-512F check passed; caller upholds unpack preconditions.
                unsafe {
                    avx512::unpack_block_4way_f64_avx512(
                        syms,
                        lane_byte_offs,
                        raw_bits,
                        luts,
                        tz,
                        dst,
                    );
                }
                return true;
            }
            if has_avx2() {
                // SAFETY: Runtime/compile-time AVX2 check passed; caller upholds unpack preconditions.
                unsafe {
                    avx2::unpack_block_4way_f64_avx2(syms, lane_byte_offs, raw_bits, luts, tz, dst);
                }
                return true;
            }
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
    {
        let _ = (syms, lane_byte_offs, raw_bits, luts, max_ebits, tz, dst);
        false
    }
}

/// Dispatches to an ISA-specific SIMD 4-way `f32` unpacker if available. Returns `true` if handled.
///
/// # Safety
///
/// Same preconditions as [`crate::pack::unpack_block_4way_f32`].
#[inline]
pub(crate) unsafe fn try_unpack_4way_f32(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    tz: u8,
    dst: &mut [f32],
) -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little",
        not(miri)
    ))]
    {
        // SAFETY: Target has NEON and caller upholds unpack preconditions.
        unsafe {
            neon_narrow::try_unpack_f32_neon(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                tz,
                dst,
            )
        }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if (1..=32).contains(&max_ebits) {
            let block = PackedBlock {
                syms,
                lane_byte_offs,
                raw_bits,
                max_ebits,
            };
            // SAFETY: The caller upholds the block bounds and `tz <= 23`.
            if unsafe { avx512_vbmi::Avx512Vbmi2::try_unpack_f32(block, luts, tz, dst) }.is_some() {
                return true;
            }
            if has_avx2() {
                // SAFETY: Runtime/compile-time AVX2 check passed; caller upholds unpack preconditions.
                unsafe {
                    avx2::unpack_block_4way_f32_avx2(syms, lane_byte_offs, raw_bits, luts, tz, dst);
                }
                return true;
            }
        }
        false
    }
    #[cfg(not(any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little",
            not(miri)
        ),
        all(target_arch = "x86_64", not(miri))
    )))]
    {
        let _ = (syms, lane_byte_offs, raw_bits, luts, max_ebits, tz, dst);
        false
    }
}

#[cfg(test)]
mod unpack_tests;

#[cfg(test)]
mod tests {
    use super::try_pack_pow2;

    #[test]
    fn scalar_fallback_leaves_buffers_untouched() {
        for (len, width) in [(7, 28), (64, 29)] {
            let mut ids = [0xff; 64];
            let mut lanes = [[0xaa; 80]; 4];
            // SAFETY: All values have zero width and the buffers also fit the given bound.
            let packed = unsafe {
                try_pack_pow2(
                    &[0; 64][..len],
                    &mut ids[..len],
                    width,
                    lanes.each_mut().map(<[u8; 80]>::as_mut_slice),
                )
            };
            assert_eq!(packed, None);
            assert_eq!(ids, [0xff; 64]);
            assert_eq!(lanes, [[0xaa; 80]; 4]);
        }
    }
}
