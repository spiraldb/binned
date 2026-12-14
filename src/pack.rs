// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! 4-way interleaved branchless `raw_bits` packing and unpacking.

#![expect(
    clippy::cast_ptr_alignment,
    reason = "all u64/u128 pointer casts use read_unaligned/write_unaligned"
)]

use alloc::vec;
use alloc::vec::Vec;

use crate::dp::find_bin_8;
use crate::dp::find_bin_16;
use crate::dp::find_bin_32;
use crate::dp::find_bin_64;
use crate::dp::find_bin_128;
use crate::dp::find_bin_256;
use crate::float::ordered_quant_to_f64;
use crate::float::ordered_to_f64_tz0;

/// Precomputed 256-entry lookup tables `(lowers, ebits, masks)` for branchless 4-way unpacking.
pub struct DecodeLuts {
    /// Per-bin lower bound in ordered-`u64` space.
    pub lo: [u64; 256],
    /// Per-bin extra bit width (`0..=64`).
    pub eb: [u8; 256],
    /// Per-bin bit mask (`(1 << eb) - 1`, or `u64::MAX` when `eb == 64`).
    pub mask: [u64; 256],
}

impl DecodeLuts {
    /// Builds 256-entry lookup tables from `lowers` and `ebits` slices of equal length (`<= 256`).
    #[must_use]
    pub fn from_slices(lowers: &[u64], ebits: &[u8]) -> Self {
        let mut lo = [0u64; 256];
        let mut eb = [0u8; 256];
        let mut mask = [0u64; 256];
        let n = lowers.len().min(ebits.len()).min(256);
        for i in 0..n {
            lo[i] = lowers[i];
            eb[i] = ebits[i];
            mask[i] = if ebits[i] >= 64 {
                u64::MAX
            } else {
                (1u64 << ebits[i]) - 1
            };
        }
        Self { lo, eb, mask }
    }
}

#[inline]
pub(crate) unsafe fn write_bits_u128(ptr: *mut u8, bit_off: usize, delta: u64) {
    // SAFETY: Caller guarantees `ptr` has >= 16 bytes slack past `bit_off >> 3`.
    unsafe {
        let p = ptr.add(bit_off >> 3).cast::<u128>();
        p.write_unaligned(p.read_unaligned() | (u128::from(delta) << (bit_off & 7)));
    }
}

#[inline]
fn pack_block_4way(
    block_vals: &[u64],
    block_syms: &mut [u8],
    lowers_256: &[u64; 256],
    ebits_256: &[u8; 256],
    num_bins: usize,
    max_ebits: u8,
    lanes: [&mut [u8]; 4],
) -> [usize; 4] {
    let [p0, p1, p2, p3] = lanes.map(<[u8]>::as_mut_ptr);
    let blen = block_vals.len();
    let quads = blen / 4;
    let last_bin = num_bins - 1;
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (0usize, 0usize, 0usize, 0usize);

    macro_rules! pack_loop_u64 {
        ($n:expr, $find:ident) => {{
            let mut l = [u64::MAX; $n];
            l.copy_from_slice(&lowers_256[..$n]);
            let (mut buf0, mut buf1, mut buf2, mut buf3) = (0u64, 0u64, 0u64, 0u64);
            let sym_ptr = block_syms.as_mut_ptr();
            for q in 0..quads {
                let base = q * 4;
                let (u0, u1, u2, u3) = (
                    block_vals[base],
                    block_vals[base + 1],
                    block_vals[base + 2],
                    block_vals[base + 3],
                );
                let i0 = $find(&l, last_bin, u0);
                let i1 = $find(&l, last_bin, u1);
                let i2 = $find(&l, last_bin, u2);
                let i3 = $find(&l, last_bin, u3);
                let eb0 = usize::from(ebits_256[i0]);
                let eb1 = usize::from(ebits_256[i1]);
                let eb2 = usize::from(ebits_256[i2]);
                let eb3 = usize::from(ebits_256[i3]);
                let d0 = u0.wrapping_sub(l[i0]);
                let d1 = u1.wrapping_sub(l[i1]);
                let d2 = u2.wrapping_sub(l[i2]);
                let d3 = u3.wrapping_sub(l[i3]);
                // SAFETY: `p0..p3` have >= 16B slack past max written bit, `eb <= 56`,
                // and `base + 4 <= block_syms.len()`.
                unsafe {
                    sym_ptr
                        .add(base)
                        .cast::<u32>()
                        .write_unaligned(u32::from_le_bytes([
                            i0 as u8, i1 as u8, i2 as u8, i3 as u8,
                        ]));
                    let sh0 = bo0 & 7;
                    let w0 = buf0 | (d0 << sh0);
                    p0.add(bo0 >> 3).cast::<u64>().write_unaligned(w0);
                    buf0 = w0 >> ((sh0 + eb0) & !7);
                    bo0 += eb0;

                    let sh1 = bo1 & 7;
                    let w1 = buf1 | (d1 << sh1);
                    p1.add(bo1 >> 3).cast::<u64>().write_unaligned(w1);
                    buf1 = w1 >> ((sh1 + eb1) & !7);
                    bo1 += eb1;

                    let sh2 = bo2 & 7;
                    let w2 = buf2 | (d2 << sh2);
                    p2.add(bo2 >> 3).cast::<u64>().write_unaligned(w2);
                    buf2 = w2 >> ((sh2 + eb2) & !7);
                    bo2 += eb2;

                    let sh3 = bo3 & 7;
                    let w3 = buf3 | (d3 << sh3);
                    p3.add(bo3 >> 3).cast::<u64>().write_unaligned(w3);
                    buf3 = w3 >> ((sh3 + eb3) & !7);
                    bo3 += eb3;
                }
            }
            for i in (quads * 4)..blen {
                let u = block_vals[i];
                let idx = $find(&l, last_bin, u);
                block_syms[i] = idx as u8;
                let eb = usize::from(ebits_256[idx]);
                let d = u.wrapping_sub(l[idx]);
                // SAFETY: `p0` has >= 16B slack and `eb <= 56`.
                unsafe {
                    let sh = bo0 & 7;
                    let w = buf0 | (d << sh);
                    p0.add(bo0 >> 3).cast::<u64>().write_unaligned(w);
                    buf0 = w >> ((sh + eb) & !7);
                    bo0 += eb;
                }
            }
        }};
    }

    if max_ebits <= 56 {
        if num_bins <= 8 {
            pack_loop_u64!(8, find_bin_8);
        } else if num_bins <= 16 {
            pack_loop_u64!(16, find_bin_16);
        } else if num_bins <= 32 {
            pack_loop_u64!(32, find_bin_32);
        } else if num_bins <= 64 {
            pack_loop_u64!(64, find_bin_64);
        } else if num_bins <= 128 {
            pack_loop_u64!(128, find_bin_128);
        } else {
            pack_loop_u64!(256, find_bin_256);
        }
    } else {
        for q in 0..quads {
            let base = q * 4;
            let (u0, u1, u2, u3) = (
                block_vals[base],
                block_vals[base + 1],
                block_vals[base + 2],
                block_vals[base + 3],
            );
            let i0 = find_bin_256(lowers_256, last_bin, u0);
            let i1 = find_bin_256(lowers_256, last_bin, u1);
            let i2 = find_bin_256(lowers_256, last_bin, u2);
            let i3 = find_bin_256(lowers_256, last_bin, u3);
            block_syms[base] = i0 as u8;
            block_syms[base + 1] = i1 as u8;
            block_syms[base + 2] = i2 as u8;
            block_syms[base + 3] = i3 as u8;
            // SAFETY: `p0..p3` have >= 16B slack.
            unsafe {
                write_bits_u128(p0, bo0, u0.wrapping_sub(lowers_256[i0]));
                write_bits_u128(p1, bo1, u1.wrapping_sub(lowers_256[i1]));
                write_bits_u128(p2, bo2, u2.wrapping_sub(lowers_256[i2]));
                write_bits_u128(p3, bo3, u3.wrapping_sub(lowers_256[i3]));
            }
            bo0 += usize::from(ebits_256[i0]);
            bo1 += usize::from(ebits_256[i1]);
            bo2 += usize::from(ebits_256[i2]);
            bo3 += usize::from(ebits_256[i3]);
        }
        for i in (quads * 4)..blen {
            let u = block_vals[i];
            let idx = find_bin_256(lowers_256, last_bin, u);
            block_syms[i] = idx as u8;
            // SAFETY: `p0` has >= 16B slack.
            unsafe { write_bits_u128(p0, bo0, u.wrapping_sub(lowers_256[idx])) };
            bo0 += usize::from(ebits_256[idx]);
        }
    }
    [bo0, bo1, bo2, bo3]
}

const SLACK: usize = 16;

/// Reuses scratch space across blocks and writes the four lanes in wire order.
pub(crate) struct LaneWriter {
    lanes: [Vec<u8>; 4],
    dirty: [usize; 4],
    clear: bool,
    offsets: Vec<u8>,
    raw: Vec<u8>,
}

impl LaneWriter {
    pub(crate) fn new(n: usize, block_size: usize, max_ebits: u8) -> Self {
        let blocks = n.div_ceil(block_size);
        // Lane zero takes the whole tail. A shorter final block can need more
        // space than a full block, e.g. 7 values after a block of 8.
        let lane_len = |len: usize| len / 4 + len % 4;
        let capacity = lane_len(block_size.min(n)).max(lane_len(n % block_size));
        let width = usize::from(max_ebits);
        let bytes = (capacity * width).div_ceil(8) + SLACK;
        Self {
            lanes: core::array::from_fn(|_| vec![0; bytes]),
            dirty: [0; 4],
            // Wide kernels OR into the scratch buffer. Narrow kernels overwrite it.
            clear: max_ebits > 56,
            offsets: Vec::with_capacity((blocks * 4 + 1) * 4),
            raw: Vec::with_capacity((n * width).div_ceil(8) + blocks * 4 + SLACK),
        }
    }

    #[inline]
    pub(crate) fn lanes(&mut self) -> [&mut [u8]; 4] {
        if self.clear {
            for (lane, len) in self.lanes.iter_mut().zip(self.dirty) {
                lane[..len].fill(0);
            }
        }
        self.lanes.each_mut().map(Vec::as_mut_slice)
    }

    #[inline]
    pub(crate) fn append(&mut self, bits: [usize; 4]) {
        for (i, count) in bits.into_iter().enumerate() {
            let bytes = count.div_ceil(8);
            self.offsets
                .extend_from_slice(&(self.raw.len() as u32).to_le_bytes());
            self.raw.extend_from_slice(&self.lanes[i][..bytes]);
            self.dirty[i] = bytes + SLACK;
        }
    }

    pub(crate) fn finish(mut self) -> (Vec<u8>, Vec<u8>) {
        self.offsets
            .extend_from_slice(&(self.raw.len() as u32).to_le_bytes());
        self.raw.resize(self.raw.len() + SLACK, 0);
        (self.offsets, self.raw)
    }
}

struct PackTable {
    lowers: [u64; 256],
    ebits: [u8; 256],
    len: usize,
    max_ebits: u8,
}

impl PackTable {
    fn new(lowers: &[u64], ebits: &[u8]) -> Self {
        let len = lowers.len().min(ebits.len()).min(256);
        let mut table = Self {
            lowers: [u64::MAX; 256],
            ebits: [0; 256],
            len,
            max_ebits: ebits[..len].iter().copied().max().unwrap_or(0),
        };
        table.lowers[..len].copy_from_slice(&lowers[..len]);
        table.ebits[..len].copy_from_slice(&ebits[..len]);
        table
    }

    fn symbols(&self, ordered: &[u64], syms: &mut [u8]) {
        let last_bin = self.len - 1;
        if self.len <= 8 {
            let mut l = [u64::MAX; 8];
            l.copy_from_slice(&self.lowers[..8]);
            for (dst, &u) in syms.iter_mut().zip(ordered) {
                *dst = find_bin_8(&l, last_bin, u) as u8;
            }
        } else if self.len <= 64 {
            let mut l = [u64::MAX; 64];
            l.copy_from_slice(&self.lowers[..64]);
            for (dst, &u) in syms.iter_mut().zip(ordered) {
                *dst = find_bin_64(&l, last_bin, u) as u8;
            }
        } else if self.len <= 128 {
            let mut l = [u64::MAX; 128];
            l.copy_from_slice(&self.lowers[..128]);
            for (dst, &u) in syms.iter_mut().zip(ordered) {
                *dst = find_bin_128(&l, last_bin, u) as u8;
            }
        } else {
            for (dst, &u) in syms.iter_mut().zip(ordered) {
                *dst = find_bin_256(&self.lowers, last_bin, u) as u8;
            }
        }
    }

    fn pack(&self, vals: &[u64], syms: &mut [u8], writer: &mut LaneWriter) {
        let bits = pack_block_4way(
            vals,
            syms,
            &self.lowers,
            &self.ebits,
            self.len,
            self.max_ebits,
            writer.lanes(),
        );
        writer.append(bits);
    }
}

/// Packs `ordered` values into `(bin_ids, raw_lane_offsets, raw_bits)` with `block_size`-row blocks.
#[must_use]
pub fn pack_4way_from_ordered(
    ordered: &[u64],
    lowers: &[u64],
    ebits: &[u8],
    block_size: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = ordered.len();
    if n == 0 || lowers.is_empty() || ebits.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let block_size = block_size.max(1);
    let table = PackTable::new(lowers, ebits);
    let mut syms = vec![0; n];
    if table.max_ebits == 0 {
        table.symbols(ordered, &mut syms);
        return (syms, Vec::new(), Vec::new());
    }
    let mut writer = LaneWriter::new(n, block_size, table.max_ebits);
    for (vals, ids) in ordered.chunks(block_size).zip(syms.chunks_mut(block_size)) {
        table.pack(vals, ids, &mut writer);
    }
    let (offsets, raw) = writer.finish();
    (syms, offsets, raw)
}

/// Streams blocks of ordered `u64` values via `fill_block(start, dst)` and packs them into
/// `(bin_ids, raw_lane_offsets, raw_bits)` with 16 bytes of trailing slack on `raw_bits`.
#[must_use]
pub fn pack_4way_streaming(
    n: usize,
    lowers: &[u64],
    ebits: &[u8],
    block_size: usize,
    mut fill_block: impl FnMut(usize, &mut [u64]),
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    if n == 0 || lowers.is_empty() || ebits.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let block_size = block_size.max(1);
    let table = PackTable::new(lowers, ebits);
    let mut syms = vec![0; n];
    let mut block_buf = vec![0; block_size.min(n)];
    let mut writer = (table.max_ebits > 0).then(|| LaneWriter::new(n, block_size, table.max_ebits));
    for (index, ids) in syms.chunks_mut(block_size).enumerate() {
        let vals = &mut block_buf[..ids.len()];
        fill_block(index * block_size, vals);
        if let Some(writer) = &mut writer {
            table.pack(vals, ids, writer);
        } else {
            table.symbols(vals, ids);
        }
    }
    let (offsets, raw) = writer.map(LaneWriter::finish).unwrap_or_default();
    (syms, offsets, raw)
}

/// Reads the 4 lane byte offsets for `block_idx` from a little-endian `u32` `raw_lane_offsets` slice.
#[inline]
#[must_use]
pub fn read_lane_offsets(raw_lane_offsets: &[u8], block_idx: usize) -> [usize; 4] {
    let base = block_idx * 16;
    [
        u32::from_le_bytes([
            raw_lane_offsets[base],
            raw_lane_offsets[base + 1],
            raw_lane_offsets[base + 2],
            raw_lane_offsets[base + 3],
        ]) as usize,
        u32::from_le_bytes([
            raw_lane_offsets[base + 4],
            raw_lane_offsets[base + 5],
            raw_lane_offsets[base + 6],
            raw_lane_offsets[base + 7],
        ]) as usize,
        u32::from_le_bytes([
            raw_lane_offsets[base + 8],
            raw_lane_offsets[base + 9],
            raw_lane_offsets[base + 10],
            raw_lane_offsets[base + 11],
        ]) as usize,
        u32::from_le_bytes([
            raw_lane_offsets[base + 12],
            raw_lane_offsets[base + 13],
            raw_lane_offsets[base + 14],
            raw_lane_offsets[base + 15],
        ]) as usize,
    ]
}

/// Unpacks one 4-way interleaved block of `syms` into `dst_ordered` (`u64` ordered values).
///
/// # Safety
///
/// When `max_ebits > 0`, `raw_bits` must have at least 16 bytes of trailing slack past the end of
/// all 4 lanes for this block, and `dst_ordered.len() == syms.len()`.
pub unsafe fn unpack_block_4way_u64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst_ordered: &mut [u64],
) {
    let blen = syms.len();
    debug_assert_eq!(dst_ordered.len(), blen);
    // SAFETY: Caller upholds `unpack_block_4way_u64` preconditions.
    if unsafe {
        crate::simd::try_unpack_4way_u64(
            syms,
            lane_byte_offs,
            raw_bits,
            luts,
            max_ebits,
            dst_ordered,
        )
    } {
        return;
    }
    if max_ebits == 0 {
        for (dst, &s) in dst_ordered.iter_mut().zip(syms.iter()) {
            *dst = luts.lo[usize::from(s)];
        }
        return;
    }
    let raw_ptr = raw_bits.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );
    let quads = blen / 4;
    if max_ebits <= 57 {
        // SAFETY: Caller guarantees `raw_bits` has >= 16 bytes trailing slack and `dst_ordered.len() == blen`.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                *dst_ordered.get_unchecked_mut(base) = luts
                    .lo
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *luts.mask.get_unchecked(s0));
                *dst_ordered.get_unchecked_mut(base + 1) = luts
                    .lo
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *luts.mask.get_unchecked(s1));
                *dst_ordered.get_unchecked_mut(base + 2) = luts
                    .lo
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *luts.mask.get_unchecked(s2));
                *dst_ordered.get_unchecked_mut(base + 3) = luts
                    .lo
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *luts.mask.get_unchecked(s3));
                bo0 += usize::from(*luts.eb.get_unchecked(s0));
                bo1 += usize::from(*luts.eb.get_unchecked(s1));
                bo2 += usize::from(*luts.eb.get_unchecked(s2));
                bo3 += usize::from(*luts.eb.get_unchecked(s3));
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                *dst_ordered.get_unchecked_mut(i) = luts
                    .lo
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *luts.mask.get_unchecked(s));
                bo0 += usize::from(*luts.eb.get_unchecked(s));
            }
        }
    } else {
        // SAFETY: Caller guarantees `raw_bits` has >= 16 bytes trailing slack for u128 unaligned reads.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u128>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u128>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u128>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u128>().read_unaligned();
                *dst_ordered.get_unchecked_mut(base) = luts
                    .lo
                    .get_unchecked(s0)
                    .wrapping_add(((w0 >> (bo0 & 7)) as u64) & *luts.mask.get_unchecked(s0));
                *dst_ordered.get_unchecked_mut(base + 1) = luts
                    .lo
                    .get_unchecked(s1)
                    .wrapping_add(((w1 >> (bo1 & 7)) as u64) & *luts.mask.get_unchecked(s1));
                *dst_ordered.get_unchecked_mut(base + 2) = luts
                    .lo
                    .get_unchecked(s2)
                    .wrapping_add(((w2 >> (bo2 & 7)) as u64) & *luts.mask.get_unchecked(s2));
                *dst_ordered.get_unchecked_mut(base + 3) = luts
                    .lo
                    .get_unchecked(s3)
                    .wrapping_add(((w3 >> (bo3 & 7)) as u64) & *luts.mask.get_unchecked(s3));
                bo0 += usize::from(*luts.eb.get_unchecked(s0));
                bo1 += usize::from(*luts.eb.get_unchecked(s1));
                bo2 += usize::from(*luts.eb.get_unchecked(s2));
                bo3 += usize::from(*luts.eb.get_unchecked(s3));
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u128>().read_unaligned();
                *dst_ordered.get_unchecked_mut(i) = luts
                    .lo
                    .get_unchecked(s)
                    .wrapping_add(((w >> (bo0 & 7)) as u64) & *luts.mask.get_unchecked(s));
                bo0 += usize::from(*luts.eb.get_unchecked(s));
            }
        }
    }
}

/// Fused 4-way branchless block unpack directly into `f64`.
///
/// # Safety
///
/// Same preconditions as [`unpack_block_4way_u64`], plus `tz <= 52`.
pub unsafe fn unpack_block_4way_f64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    tz: u8,
    dst: &mut [f64],
) {
    let blen = syms.len();
    debug_assert_eq!(dst.len(), blen);
    // SAFETY: Caller upholds `unpack_block_4way_f64` preconditions.
    if unsafe {
        crate::simd::try_unpack_4way_f64(syms, lane_byte_offs, raw_bits, luts, max_ebits, tz, dst)
    } {
        return;
    }
    let width_mask = u64::MAX >> tz;
    let top_bit = 1u64 << (63 - tz);
    if max_ebits == 0 {
        if tz == 0 {
            for (d, &s) in dst.iter_mut().zip(syms.iter()) {
                *d = ordered_to_f64_tz0(luts.lo[usize::from(s)]);
            }
        } else {
            for (d, &s) in dst.iter_mut().zip(syms.iter()) {
                *d = ordered_quant_to_f64(luts.lo[usize::from(s)], tz, width_mask, top_bit);
            }
        }
        return;
    }
    let raw_ptr = raw_bits.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );
    let quads = blen / 4;
    if tz == 0 && max_ebits <= 57 {
        // SAFETY: Caller guarantees `raw_bits` has >= 16 bytes trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                let u0 = luts
                    .lo
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *luts.mask.get_unchecked(s0));
                let u1 = luts
                    .lo
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *luts.mask.get_unchecked(s1));
                let u2 = luts
                    .lo
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *luts.mask.get_unchecked(s2));
                let u3 = luts
                    .lo
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *luts.mask.get_unchecked(s3));
                bo0 += usize::from(*luts.eb.get_unchecked(s0));
                bo1 += usize::from(*luts.eb.get_unchecked(s1));
                bo2 += usize::from(*luts.eb.get_unchecked(s2));
                bo3 += usize::from(*luts.eb.get_unchecked(s3));
                *dst.get_unchecked_mut(base) = ordered_to_f64_tz0(u0);
                *dst.get_unchecked_mut(base + 1) = ordered_to_f64_tz0(u1);
                *dst.get_unchecked_mut(base + 2) = ordered_to_f64_tz0(u2);
                *dst.get_unchecked_mut(base + 3) = ordered_to_f64_tz0(u3);
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let u = luts
                    .lo
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *luts.mask.get_unchecked(s));
                bo0 += usize::from(*luts.eb.get_unchecked(s));
                *dst.get_unchecked_mut(i) = ordered_to_f64_tz0(u);
            }
        }
    } else if max_ebits <= 57 {
        // SAFETY: Caller guarantees `raw_bits` has >= 16 bytes trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                let u0 = luts
                    .lo
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *luts.mask.get_unchecked(s0));
                let u1 = luts
                    .lo
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *luts.mask.get_unchecked(s1));
                let u2 = luts
                    .lo
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *luts.mask.get_unchecked(s2));
                let u3 = luts
                    .lo
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *luts.mask.get_unchecked(s3));
                bo0 += usize::from(*luts.eb.get_unchecked(s0));
                bo1 += usize::from(*luts.eb.get_unchecked(s1));
                bo2 += usize::from(*luts.eb.get_unchecked(s2));
                bo3 += usize::from(*luts.eb.get_unchecked(s3));
                *dst.get_unchecked_mut(base) = ordered_quant_to_f64(u0, tz, width_mask, top_bit);
                *dst.get_unchecked_mut(base + 1) =
                    ordered_quant_to_f64(u1, tz, width_mask, top_bit);
                *dst.get_unchecked_mut(base + 2) =
                    ordered_quant_to_f64(u2, tz, width_mask, top_bit);
                *dst.get_unchecked_mut(base + 3) =
                    ordered_quant_to_f64(u3, tz, width_mask, top_bit);
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let u = luts
                    .lo
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *luts.mask.get_unchecked(s));
                bo0 += usize::from(*luts.eb.get_unchecked(s));
                *dst.get_unchecked_mut(i) = ordered_quant_to_f64(u, tz, width_mask, top_bit);
            }
        }
    } else {
        let mut scratch = vec![0u64; blen];
        // SAFETY: Same preconditions as caller.
        unsafe {
            unpack_block_4way_u64(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                &mut scratch,
            );
        }
        for (d, &q) in dst.iter_mut().zip(&scratch) {
            *d = ordered_quant_to_f64(q, tz, width_mask, top_bit);
        }
    }
}

/// Fused 4-way branchless block unpack directly into `i64` (unbiasing `^ (1 << 63)` in registers).
///
/// # Safety
///
/// Same preconditions as [`unpack_block_4way_u64`].
pub unsafe fn unpack_block_4way_i64(
    syms: &[u8],
    lane_byte_offs: [usize; 4],
    raw_bits: &[u8],
    luts: &DecodeLuts,
    max_ebits: u8,
    dst: &mut [i64],
) {
    let blen = syms.len();
    debug_assert_eq!(dst.len(), blen);
    // SAFETY: Caller upholds `unpack_block_4way_i64` preconditions.
    if unsafe {
        crate::simd::try_unpack_4way_i64(syms, lane_byte_offs, raw_bits, luts, max_ebits, dst)
    } {
        return;
    }
    if max_ebits == 0 {
        for (d, &s) in dst.iter_mut().zip(syms.iter()) {
            *d = (luts.lo[usize::from(s)] ^ (1u64 << 63)) as i64;
        }
        return;
    }
    let raw_ptr = raw_bits.as_ptr();
    let (mut bo0, mut bo1, mut bo2, mut bo3) = (
        lane_byte_offs[0] * 8,
        lane_byte_offs[1] * 8,
        lane_byte_offs[2] * 8,
        lane_byte_offs[3] * 8,
    );
    let quads = blen / 4;
    if max_ebits <= 57 {
        // SAFETY: Caller guarantees `raw_bits` has >= 16 bytes trailing slack.
        unsafe {
            for q in 0..quads {
                let base = q * 4;
                let s0 = usize::from(*syms.get_unchecked(base));
                let s1 = usize::from(*syms.get_unchecked(base + 1));
                let s2 = usize::from(*syms.get_unchecked(base + 2));
                let s3 = usize::from(*syms.get_unchecked(base + 3));
                let w0 = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let w1 = raw_ptr.add(bo1 >> 3).cast::<u64>().read_unaligned();
                let w2 = raw_ptr.add(bo2 >> 3).cast::<u64>().read_unaligned();
                let w3 = raw_ptr.add(bo3 >> 3).cast::<u64>().read_unaligned();
                let u0 = luts
                    .lo
                    .get_unchecked(s0)
                    .wrapping_add((w0 >> (bo0 & 7)) & *luts.mask.get_unchecked(s0));
                let u1 = luts
                    .lo
                    .get_unchecked(s1)
                    .wrapping_add((w1 >> (bo1 & 7)) & *luts.mask.get_unchecked(s1));
                let u2 = luts
                    .lo
                    .get_unchecked(s2)
                    .wrapping_add((w2 >> (bo2 & 7)) & *luts.mask.get_unchecked(s2));
                let u3 = luts
                    .lo
                    .get_unchecked(s3)
                    .wrapping_add((w3 >> (bo3 & 7)) & *luts.mask.get_unchecked(s3));
                bo0 += usize::from(*luts.eb.get_unchecked(s0));
                bo1 += usize::from(*luts.eb.get_unchecked(s1));
                bo2 += usize::from(*luts.eb.get_unchecked(s2));
                bo3 += usize::from(*luts.eb.get_unchecked(s3));
                *dst.get_unchecked_mut(base) = (u0 ^ (1u64 << 63)) as i64;
                *dst.get_unchecked_mut(base + 1) = (u1 ^ (1u64 << 63)) as i64;
                *dst.get_unchecked_mut(base + 2) = (u2 ^ (1u64 << 63)) as i64;
                *dst.get_unchecked_mut(base + 3) = (u3 ^ (1u64 << 63)) as i64;
            }
            for i in (quads * 4)..blen {
                let s = usize::from(*syms.get_unchecked(i));
                let w = raw_ptr.add(bo0 >> 3).cast::<u64>().read_unaligned();
                let u = luts
                    .lo
                    .get_unchecked(s)
                    .wrapping_add((w >> (bo0 & 7)) & *luts.mask.get_unchecked(s));
                bo0 += usize::from(*luts.eb.get_unchecked(s));
                *dst.get_unchecked_mut(i) = (u ^ (1u64 << 63)) as i64;
            }
        }
    } else {
        let mut scratch = vec![0u64; blen];
        // SAFETY: Same preconditions as caller.
        unsafe {
            unpack_block_4way_u64(
                syms,
                lane_byte_offs,
                raw_bits,
                luts,
                max_ebits,
                &mut scratch,
            );
        }
        for (d, &u) in dst.iter_mut().zip(&scratch) {
            *d = (u ^ (1u64 << 63)) as i64;
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::pack_4way_from_ordered;
    use super::pack_4way_streaming;
    use crate::pow2::POW2_EBITS;
    use crate::pow2::POW2_LOWERS;

    #[test]
    fn seven_rows_put_the_last_three_remainders_in_lane_zero() {
        let (ids, offsets, raw) =
            pack_4way_from_ordered(&[13, 5, 8, 0, 3, 2, 6], &POW2_LOWERS, &POW2_EBITS, 7);
        assert_eq!(ids, [4, 3, 4, 0, 2, 2, 3]);
        assert_eq!(offsets, [0u32, 1, 2, 3, 3].map(u32::to_le_bytes).concat());
        assert_eq!(&raw[..3], &[0x4d, 1, 0]);
        assert_eq!(&raw[3..], &[0; 16]);
    }

    #[test]
    fn streaming_matches_borrowed_at_lane_and_block_boundaries() {
        for width in [0, 1, 28, 56, 57, 63, 64] {
            let mask = u64::MAX.checked_shr(64 - width).unwrap_or(0);
            let values: Vec<_> = (0..35u64)
                .map(|i| {
                    if i < 8 {
                        mask
                    } else {
                        i.wrapping_mul(0x9e37_79b9) & mask
                    }
                })
                .collect();
            for len in [0, 1, 2, 3, 7, 8, 9, 10, 11, 15, 16, 17, 35] {
                let input = &values[..len];
                for block in [0, 4, 7, 8, 9, 16, 8192] {
                    let widths = [width as u8];
                    let expected = pack_4way_from_ordered(input, &[0], &widths, block);
                    let actual = pack_4way_streaming(len, &[0], &widths, block, |i, dst| {
                        dst.copy_from_slice(&input[i..i + dst.len()]);
                    });
                    assert_eq!(actual, expected, "width={width} len={len} block={block}");
                    if len == 0 || width == 0 {
                        assert!(actual.1.is_empty() && actual.2.is_empty());
                    }
                }
            }
        }
    }
}
