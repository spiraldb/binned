// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use std::hint::black_box;

use binned::DecodeLuts;
use binned::EncodedBinned;
use binned::POW2_EBITS;
use binned::POW2_LOWERS;
use binned::TableKind;
use binned::read_lane_offsets;
use binned::unpack_block_4way_f64;
use binned::unpack_block_4way_i64;
use binned::unpack_block_4way_u64;
use fastlanes::BitPacking;
use fastlanes::FoR;
use pco::ChunkConfig;
use pco::DeltaSpec;
use pco::data_types::Number;
use pco::standalone::simple_compress;
use pco::standalone::simple_decompress;

use crate::Metrics;

pub(super) struct FlU8Packed {
    len: usize,
    widths: Vec<u8>,
    packed: Vec<u8>,
}

pub(super) fn fl_pack_u8(input: &[u8]) -> FlU8Packed {
    let n = input.len();
    let num_blocks = n.div_ceil(1024);
    let mut widths = Vec::with_capacity(num_blocks);
    let mut packed = Vec::with_capacity(n);
    let mut block_in = [0u8; 1024];
    for chunk in input.chunks(1024) {
        let max_v = chunk.iter().copied().max().unwrap_or(0);
        let w = (8 - max_v.leading_zeros()) as usize;
        widths.push(w as u8);
        if w > 0 {
            block_in[..chunk.len()].copy_from_slice(chunk);
            block_in[chunk.len()..].fill(0);
            let out_len = 128 * w; // 1024 * w / 8
            let start = packed.len();
            packed.resize(start + out_len, 0);
            // SAFETY: `block_in.len() == 1024`, `packed[start..].len() == 1024 * w / 8`, `w <= 8`.
            unsafe {
                <u8 as BitPacking>::unchecked_pack(w, &block_in, &mut packed[start..]);
            }
        }
    }
    FlU8Packed {
        len: n,
        widths,
        packed,
    }
}

pub(super) fn fl_unpack_u8(p: &FlU8Packed, out: &mut [u8]) {
    let mut pos = 0usize;
    let mut block_out = [0u8; 1024];
    for (b, &w_u8) in p.widths.iter().enumerate() {
        let w = usize::from(w_u8);
        let dst_start = b * 1024;
        let dst_end = (dst_start + 1024).min(p.len);
        let copy_len = dst_end - dst_start;
        if w == 0 {
            out[dst_start..dst_end].fill(0);
        } else {
            let in_len = 128 * w;
            // SAFETY: `packed[pos..pos + in_len].len() == 1024 * w / 8`, `block_out.len() == 1024`, `w <= 8`.
            unsafe {
                <u8 as BitPacking>::unchecked_unpack(
                    w,
                    &p.packed[pos..pos + in_len],
                    &mut block_out,
                );
            }
            out[dst_start..dst_end].copy_from_slice(&block_out[..copy_len]);
            pos += in_len;
        }
    }
}

impl FlU8Packed {
    pub(super) fn total_bytes(&self) -> usize {
        self.widths.len() + self.packed.len() + 8
    }
}

pub(super) struct FlForU64 {
    len: usize,
    refs: Vec<u64>,
    widths: Vec<u8>,
    packed: Vec<u64>,
}

pub(super) fn fl_for_pack_u64(input: &[u64]) -> FlForU64 {
    let n = input.len();
    let num_blocks = n.div_ceil(1024);
    let mut refs = Vec::with_capacity(num_blocks);
    let mut widths = Vec::with_capacity(num_blocks);
    let mut packed = Vec::with_capacity(n);
    let mut shifted = [0u64; 1024];
    for chunk in input.chunks(1024) {
        let mut min_v = u64::MAX;
        let mut max_v = 0u64;
        for &v in chunk {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let span = max_v.wrapping_sub(min_v);
        let w = (64 - span.leading_zeros()) as usize;
        refs.push(min_v);
        widths.push(w as u8);
        if w > 0 {
            for (dst, &v) in shifted.iter_mut().zip(chunk.iter()) {
                *dst = v.wrapping_sub(min_v);
            }
            shifted[chunk.len()..].fill(0);
            let out_len = 16 * w; // 1024 * w / 64
            let start = packed.len();
            packed.resize(start + out_len, 0);
            // SAFETY: `shifted.len() == 1024`, `packed[start..].len() == 1024 * w / 64`, `w <= 64`.
            unsafe {
                <u64 as BitPacking>::unchecked_pack(w, &shifted, &mut packed[start..]);
            }
        }
    }
    FlForU64 {
        len: n,
        refs,
        widths,
        packed,
    }
}

pub(super) fn fl_for_unpack_u64(p: &FlForU64, out: &mut [u64]) {
    let mut pos = 0usize;
    let mut block_out = [0u64; 1024];
    for (b, (&r, &w_u8)) in p.refs.iter().zip(p.widths.iter()).enumerate() {
        let w = usize::from(w_u8);
        let dst_start = b * 1024;
        let dst_end = (dst_start + 1024).min(p.len);
        let copy_len = dst_end - dst_start;
        if w == 0 {
            out[dst_start..dst_end].fill(r);
        } else {
            let in_len = 16 * w;
            // SAFETY: `packed[pos..pos + in_len].len() == 1024 * w / 64`, `block_out.len() == 1024`, `w <= 64`.
            unsafe {
                <u64 as FoR>::unchecked_unfor_pack(
                    w,
                    &p.packed[pos..pos + in_len],
                    r,
                    &mut block_out,
                );
            }
            out[dst_start..dst_end].copy_from_slice(&block_out[..copy_len]);
            pos += in_len;
        }
    }
}

impl FlForU64 {
    pub(super) fn total_bytes(&self) -> usize {
        self.refs.len() * 8 + self.widths.len() + self.packed.len() * 8 + 8
    }
}

fn binned_meta_and_raw_bytes(enc: &EncodedBinned) -> usize {
    let table_bytes = if enc.table == TableKind::Pow2 {
        0
    } else {
        enc.lowers.len() * 8 + enc.ebits.len()
    };
    // Exclude the 16B trailing decode slack from wire size (allocated on read).
    let raw_bits_wire = enc.raw_bits.len().saturating_sub(16);
    table_bytes + enc.raw_lane_offsets.len() + raw_bits_wire + 16
}

/// Decodes every block of `enc`, taking its bin IDs from `syms_all`.
fn decode_blocks<T>(
    enc: &EncodedBinned,
    syms_all: &[u8],
    block_size: usize,
    out: &mut [T],
    decode: impl Fn(&[u8], [usize; 4], &mut [T]),
) {
    for (b, (syms, dst)) in syms_all
        .chunks(block_size)
        .zip(out.chunks_mut(block_size))
        .enumerate()
    {
        let offs = if enc.max_ebits == 0 {
            [0; 4]
        } else {
            read_lane_offsets(&enc.raw_lane_offsets, b)
        };
        decode(syms, offs, dst);
    }
}

pub(super) fn decode_binned_u64(
    enc: &EncodedBinned,
    syms_all: &[u8],
    luts: &DecodeLuts,
    block_size: usize,
    out: &mut [u64],
) {
    decode_blocks(enc, syms_all, block_size, out, |syms, offs, dst| {
        // SAFETY: `encode_*` appends 16B trailing slack to `raw_bits`.
        unsafe { unpack_block_4way_u64(syms, offs, &enc.raw_bits, luts, enc.max_ebits, dst) }
    });
}

pub(super) fn decode_binned_i64(
    enc: &EncodedBinned,
    syms_all: &[u8],
    luts: &DecodeLuts,
    block_size: usize,
    out: &mut [i64],
) {
    decode_blocks(enc, syms_all, block_size, out, |syms, offs, dst| {
        // SAFETY: `encode_*` appends 16B trailing slack to `raw_bits`.
        unsafe { unpack_block_4way_i64(syms, offs, &enc.raw_bits, luts, enc.max_ebits, dst) }
    });
}

pub(super) fn decode_binned_f64(
    enc: &EncodedBinned,
    syms_all: &[u8],
    luts: &DecodeLuts,
    block_size: usize,
    out: &mut [f64],
) {
    decode_blocks(enc, syms_all, block_size, out, |syms, offs, dst| {
        // SAFETY: `encode_*` appends 16B trailing slack to `raw_bits`.
        unsafe {
            unpack_block_4way_f64(syms, offs, &enc.raw_bits, luts, enc.max_ebits, enc.tz, dst);
        }
    });
}

/// Measures `binned` with raw bin IDs and, unless `--binned-only` is set, with `FastLanes`
/// bitpacked bin IDs.
pub(super) fn bench_binned<T: Copy + Default>(
    name: &str,
    input: &[T],
    to_bytes: fn(T) -> [u8; 8],
    block_size: usize,
    encode: impl Fn(&[T], usize) -> EncodedBinned,
    decode: impl Fn(&EncodedBinned, &[u8], &DecodeLuts, usize, &mut [T]),
) -> Vec<Metrics> {
    let n = input.len();
    // Compare bytes, so that NaNs and signed zeros have to match exactly.
    let matches_input = |out: &[T]| {
        out.iter()
            .copied()
            .map(to_bytes)
            .eq(input.iter().copied().map(to_bytes))
    };

    // binned-raw
    let enc = encode(input, block_size);
    let luts = if enc.table == TableKind::Pow2 {
        DecodeLuts::from_slices(&POW2_LOWERS, &POW2_EBITS)
    } else {
        DecodeLuts::from_slices(&enc.lowers, &enc.ebits)
    };
    let mut out = vec![T::default(); n];
    decode(&enc, &enc.bin_ids, &luts, block_size, &mut out);
    assert!(matches_input(&out), "binned-raw roundtrip failed on {name}");
    let mut metrics = vec![Metrics::measure(
        n,
        binned_meta_and_raw_bytes(&enc) + enc.bin_ids.len(),
        || encode(black_box(input), block_size),
        || {
            decode(&enc, black_box(&enc.bin_ids), &luts, block_size, &mut out);
            out[0]
        },
    )];
    if *crate::BINNED_ONLY {
        return metrics;
    }

    // binned + fastlanes(bp u8)
    let syms_fl = fl_pack_u8(&enc.bin_ids);
    let mut syms_buf = vec![0u8; n];
    fl_unpack_u8(&syms_fl, &mut syms_buf);
    decode(&enc, &syms_buf, &luts, block_size, &mut out);
    assert!(matches_input(&out), "binned+fl roundtrip failed on {name}");
    metrics.push(Metrics::measure(
        n,
        binned_meta_and_raw_bytes(&enc) + syms_fl.total_bytes(),
        || {
            let enc = encode(black_box(input), block_size);
            let s = fl_pack_u8(&enc.bin_ids);
            (enc, s)
        },
        || {
            fl_unpack_u8(black_box(&syms_fl), &mut syms_buf);
            decode(&enc, &syms_buf, &luts, block_size, &mut out);
            out[0]
        },
    ));
    metrics
}

pub(super) fn bench_baselines<T: Number>(input: &[T], to_bytes: fn(T) -> [u8; 8]) -> [Metrics; 5] {
    let bytes: Vec<_> = input.iter().copied().flat_map(to_bytes).collect();
    let raw_bytes = bytes.len();
    let pcodec = |config: ChunkConfig| {
        let compressed = simple_compress(input, &config).expect("Pcodec failed to compress");
        let decoded = simple_decompress::<T>(&compressed).expect("Pcodec failed to decompress");
        assert!(
            decoded
                .into_iter()
                .flat_map(to_bytes)
                .eq(bytes.iter().copied()),
            "Pcodec roundtrip failed"
        );
        Metrics::measure(
            input.len(),
            compressed.len(),
            || simple_compress(black_box(input), &config).expect("Pcodec failed to compress"),
            || simple_decompress::<T>(black_box(&compressed)).expect("Pcodec failed to decompress"),
        )
    };
    let zstd = |level| {
        let compressed = zstd::bulk::compress(&bytes, level).expect("Zstd failed to compress");
        let decoded =
            zstd::bulk::decompress(&compressed, raw_bytes).expect("Zstd failed to decompress");
        assert_eq!(decoded, bytes, "Zstd level {level} roundtrip failed");
        Metrics::measure(
            input.len(),
            compressed.len(),
            || zstd::bulk::compress(black_box(&bytes), level).expect("Zstd failed to compress"),
            || {
                zstd::bulk::decompress(black_box(&compressed), raw_bytes)
                    .expect("Zstd failed to decompress")
            },
        )
    };
    [
        pcodec(ChunkConfig::default().with_delta_spec(DeltaSpec::NoOp)),
        pcodec(ChunkConfig::default()),
        pcodec(ChunkConfig::default().with_compression_level(12)),
        zstd(3),
        zstd(9),
    ]
}
