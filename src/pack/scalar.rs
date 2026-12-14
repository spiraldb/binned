// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Scalar bin lookup and four-lane packing for explicit tables.

#![expect(
    clippy::cast_ptr_alignment,
    reason = "all u64/u128 pointer casts use read_unaligned/write_unaligned"
)]

use alloc::vec;
use alloc::vec::Vec;

use super::LaneWriter;
use crate::dp::find_bin_8;
use crate::dp::find_bin_16;
use crate::dp::find_bin_32;
use crate::dp::find_bin_64;
use crate::dp::find_bin_128;
use crate::dp::find_bin_256;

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
