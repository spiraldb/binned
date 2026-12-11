// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Microbenchmark comparing `binned` (raw, `+pivco`, `+fastlanes`) against order-0 entropy,
//! bitpacking, `pco`, `zstd`, and `alp` baselines on synthetic and real numeric columns.
//!
//! Reports per-column **size (bits/val)**, **encode (GB/s)**, and **decode (GB/s)** along with
//! geometric means (synth, real, and overall).
//!
//! Run locally:
//! ```bash
//! cargo run --release --features std --example compare
//! ```
//!
//! To include real columns, place raw little-endian `*.u64`, `*.i64`, or `*.f64` files under
//! `.bench-data/ints/` and `.bench-data/floats/` (or point `BINNED_BENCH_DATA` at a directory).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::panic,
    clippy::similar_names,
    clippy::unwrap_used
)]

use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;
use std::time::Instant;

use alp::ALPFloat;
use binned::DEFAULT_BLOCK_SIZE;
use binned::DecodeLuts;
use binned::EncodedBinned;
use binned::POW2_EBITS;
use binned::POW2_LOWERS;
use binned::encode_f64_learned;
use binned::encode_i64_learned;
use binned::encode_u64_learned;
use binned::encode_u64_pow2;
use binned::read_lane_offsets;
use binned::unpack_block_4way_f64;
use binned::unpack_block_4way_i64;
use binned::unpack_block_4way_u64;
use fastlanes::BitPacking;
use fastlanes::FoR;
use pco::ChunkConfig;
use pco::DeltaSpec;
use pco::standalone::simple_compress;
use pco::standalone::simple_decompress;
use pivco::ByteOptions;
use pivco::compress_bytes;
use pivco::decompress_bytes;
use rand::Rng;
use rand::SeedableRng as _;
use rand::rngs::StdRng;

/// Default rows per synthetic column (262,144 × 8B = 2 MiB, matching `pivco/.bench-data`).
const SYNTH_ROWS: usize = 262_144;
/// Maximum rows loaded from each real column file (keeps runs fast and sizes comparable).
const MAX_REAL_ROWS: usize = 262_144;
/// Minimum timing window per codec measurement.
const MIN_BENCH_TIME: Duration = Duration::from_millis(80);
/// Minimum timed iterations per codec measurement.
const MIN_ITERS: usize = 5;

#[derive(Clone, Copy)]
struct Metrics {
    bpv: f64,
    enc_gbs: f64,
    dec_gbs: f64,
}

struct ColumnResult {
    name: String,
    is_real: bool,
    metrics: Vec<Metrics>,
}

fn time_median<T>(mut f: impl FnMut() -> T) -> Duration {
    // One warmup iteration.
    black_box(f());
    let mut times = Vec::with_capacity(16);
    let total_start = Instant::now();
    while times.len() < MIN_ITERS || total_start.elapsed() < MIN_BENCH_TIME {
        let t0 = Instant::now();
        black_box(f());
        times.push(t0.elapsed());
        if times.len() >= 200 {
            break;
        }
    }
    times.sort_unstable();
    times[times.len() / 2]
}

fn to_gbs(raw_bytes: usize, dur: Duration) -> f64 {
    let secs = dur.as_secs_f64();
    if secs <= 0.0 {
        0.0
    } else {
        (raw_bytes as f64) / (secs * 1e9)
    }
}

fn geomean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let sum_ln: f64 = vals.iter().map(|&v| v.max(1e-9).ln()).sum();
    (sum_ln / vals.len() as f64).exp()
}

// ---------------------------------------------------------------------------
// FastLanes helpers (1024-element blocks, FoR + BitPacking for u64 / u8)
// ---------------------------------------------------------------------------

struct FlU8Packed {
    len: usize,
    widths: Vec<u8>,
    packed: Vec<u8>,
}

fn fl_pack_u8(input: &[u8]) -> FlU8Packed {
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

fn fl_unpack_u8(p: &FlU8Packed, out: &mut [u8]) {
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
    fn total_bytes(&self) -> usize {
        self.widths.len() + self.packed.len() + 8
    }
}

struct FlForU64 {
    len: usize,
    refs: Vec<u64>,
    widths: Vec<u8>,
    packed: Vec<u64>,
}

fn fl_for_pack_u64(input: &[u64]) -> FlForU64 {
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

fn fl_for_unpack_u64(p: &FlForU64, out: &mut [u64]) {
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
    fn total_bytes(&self) -> usize {
        self.refs.len() * 8 + self.widths.len() + self.packed.len() * 8 + 8
    }
}

// ---------------------------------------------------------------------------
// Binned size & decode helpers
// ---------------------------------------------------------------------------

fn binned_meta_and_raw_bytes(enc: &EncodedBinned) -> usize {
    let table_bytes = if enc.pow2_table {
        0
    } else {
        enc.lowers.len() * 8 + enc.ebits.len()
    };
    // Exclude the 16B trailing decode slack from wire size (allocated on read).
    let raw_bits_wire = enc.raw_bits.len().saturating_sub(16);
    table_bytes + enc.raw_lane_offsets.len() + raw_bits_wire + 16
}

fn decode_binned_u64(enc: &EncodedBinned, syms_all: &[u8], luts: &DecodeLuts, out: &mut [u64]) {
    for (b, (syms, dst)) in syms_all
        .chunks(DEFAULT_BLOCK_SIZE)
        .zip(out.chunks_mut(DEFAULT_BLOCK_SIZE))
        .enumerate()
    {
        let offs = if enc.max_ebits == 0 {
            [0; 4]
        } else {
            read_lane_offsets(&enc.raw_lane_offsets, b)
        };
        // SAFETY: `encode_*` appends 16B trailing slack to `raw_bits`.
        unsafe {
            unpack_block_4way_u64(syms, offs, &enc.raw_bits, luts, enc.max_ebits, dst);
        }
    }
}

fn decode_binned_i64(enc: &EncodedBinned, syms_all: &[u8], luts: &DecodeLuts, out: &mut [i64]) {
    for (b, (syms, dst)) in syms_all
        .chunks(DEFAULT_BLOCK_SIZE)
        .zip(out.chunks_mut(DEFAULT_BLOCK_SIZE))
        .enumerate()
    {
        let offs = if enc.max_ebits == 0 {
            [0; 4]
        } else {
            read_lane_offsets(&enc.raw_lane_offsets, b)
        };
        // SAFETY: `encode_*` appends 16B trailing slack to `raw_bits`.
        unsafe {
            unpack_block_4way_i64(syms, offs, &enc.raw_bits, luts, enc.max_ebits, dst);
        }
    }
}

fn decode_binned_f64(enc: &EncodedBinned, syms_all: &[u8], luts: &DecodeLuts, out: &mut [f64]) {
    for (b, (syms, dst)) in syms_all
        .chunks(DEFAULT_BLOCK_SIZE)
        .zip(out.chunks_mut(DEFAULT_BLOCK_SIZE))
        .enumerate()
    {
        let offs = if enc.max_ebits == 0 {
            [0; 4]
        } else {
            read_lane_offsets(&enc.raw_lane_offsets, b)
        };
        // SAFETY: `encode_*` appends 16B trailing slack to `raw_bits`.
        unsafe {
            unpack_block_4way_f64(syms, offs, &enc.raw_bits, luts, enc.max_ebits, enc.tz, dst);
        }
    }
}

// ---------------------------------------------------------------------------
// Integer column benchmark (`u64`)
// ---------------------------------------------------------------------------

const INT_CODECS: &[&str] = &[
    "binned-raw",
    "binned+pivco",
    "binned+op",
    "binned+fl",
    "fl(for+bp)",
    "pco(o0)",
    "pco",
    "zstd(3)",
];

fn bench_u64_column(name: &str, is_real: bool, input: &[u64], use_pow2: bool) -> ColumnResult {
    let n = input.len();
    let raw_bytes = n * 8;
    let pha_opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    let op_opts = ByteOptions::op_pha().with_block_size(DEFAULT_BLOCK_SIZE);

    let encode_binned = |data: &[u64]| {
        if use_pow2 {
            encode_u64_pow2(data, DEFAULT_BLOCK_SIZE)
        } else {
            encode_u64_learned(data, DEFAULT_BLOCK_SIZE)
        }
    };

    // 1. binned-raw
    let enc0 = encode_binned(input);
    let luts0 = if enc0.pow2_table {
        DecodeLuts::from_slices(&POW2_LOWERS, &POW2_EBITS)
    } else {
        DecodeLuts::from_slices(&enc0.lowers, &enc0.ebits)
    };
    let mut out = vec![0u64; n];
    decode_binned_u64(&enc0, &enc0.bin_ids, &luts0, &mut out);
    assert_eq!(out, input, "binned-raw roundtrip failed on {name}");
    let m_raw = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + enc0.bin_ids.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(raw_bytes, time_median(|| encode_binned(black_box(input)))),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                decode_binned_u64(&enc0, black_box(&enc0.bin_ids), &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 2. binned + pivco(pha)
    let syms_pha = compress_bytes(&enc0.bin_ids, pha_opts).unwrap();
    let dec_syms = decompress_bytes(&syms_pha).unwrap();
    decode_binned_u64(&enc0, &dec_syms, &luts0, &mut out);
    assert_eq!(out, input, "binned+pivco(pha) roundtrip failed on {name}");
    let m_pha = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_pha.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_binned(black_box(input));
                let s = compress_bytes(&enc.bin_ids, pha_opts).unwrap();
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let syms = decompress_bytes(black_box(&syms_pha)).unwrap();
                decode_binned_u64(&enc0, &syms, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 3. binned + pivco(op_pha)
    let syms_op = compress_bytes(&enc0.bin_ids, op_opts).unwrap();
    let m_op = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_op.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_binned(black_box(input));
                let s = compress_bytes(&enc.bin_ids, op_opts).unwrap();
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let syms = decompress_bytes(black_box(&syms_op)).unwrap();
                decode_binned_u64(&enc0, &syms, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 4. binned + fastlanes(bp u8)
    let syms_fl = fl_pack_u8(&enc0.bin_ids);
    let mut syms_buf = vec![0u8; n];
    fl_unpack_u8(&syms_fl, &mut syms_buf);
    decode_binned_u64(&enc0, &syms_buf, &luts0, &mut out);
    assert_eq!(out, input, "binned+fl roundtrip failed on {name}");
    let m_bfl = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_fl.total_bytes()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_binned(black_box(input));
                let s = fl_pack_u8(&enc.bin_ids);
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                fl_unpack_u8(black_box(&syms_fl), &mut syms_buf);
                decode_binned_u64(&enc0, &syms_buf, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 5. fastlanes(for + bp)
    let fl = fl_for_pack_u64(input);
    fl_for_unpack_u64(&fl, &mut out);
    assert_eq!(out, input, "fl(for+bp) roundtrip failed on {name}");
    let m_fl = Metrics {
        bpv: fl.total_bytes() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(raw_bytes, time_median(|| fl_for_pack_u64(black_box(input)))),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                fl_for_unpack_u64(black_box(&fl), &mut out);
                out[0]
            }),
        ),
    };

    // 6. pco order-0 (DeltaSpec::NoOp)
    let pco_o0_cfg = ChunkConfig::default().with_delta_spec(DeltaSpec::NoOp);
    let pco_o0_bytes = simple_compress(input, &pco_o0_cfg).unwrap();
    let pco_o0_dec: Vec<u64> = simple_decompress(&pco_o0_bytes).unwrap();
    assert_eq!(pco_o0_dec, input, "pco(o0) roundtrip failed on {name}");
    let m_pco0 = Metrics {
        bpv: pco_o0_bytes.len() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| simple_compress(black_box(input), &pco_o0_cfg).unwrap()),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| simple_decompress::<u64>(black_box(&pco_o0_bytes)).unwrap()),
        ),
    };

    // 7. pco default
    let pco_cfg = ChunkConfig::default();
    let pco_bytes = simple_compress(input, &pco_cfg).unwrap();
    let pco_dec: Vec<u64> = simple_decompress(&pco_bytes).unwrap();
    assert_eq!(pco_dec, input, "pco roundtrip failed on {name}");
    let m_pco = Metrics {
        bpv: pco_bytes.len() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| simple_compress(black_box(input), &pco_cfg).unwrap()),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| simple_decompress::<u64>(black_box(&pco_bytes)).unwrap()),
        ),
    };

    // 8. zstd level 3
    let input_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let zstd_bytes = zstd::bulk::compress(&input_bytes, 3).unwrap();
    let zstd_dec = zstd::bulk::decompress(&zstd_bytes, raw_bytes).unwrap();
    assert_eq!(zstd_dec, input_bytes, "zstd(3) roundtrip failed on {name}");
    let m_zstd = Metrics {
        bpv: zstd_bytes.len() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| zstd::bulk::compress(black_box(&input_bytes), 3).unwrap()),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| zstd::bulk::decompress(black_box(&zstd_bytes), raw_bytes).unwrap()),
        ),
    };

    ColumnResult {
        name: name.to_owned(),
        is_real,
        metrics: vec![m_raw, m_pha, m_op, m_bfl, m_fl, m_pco0, m_pco, m_zstd],
    }
}

fn bench_i64_column(name: &str, is_real: bool, input: &[i64]) -> ColumnResult {
    let n = input.len();
    let raw_bytes = n * 8;
    let pha_opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    let op_opts = ByteOptions::op_pha().with_block_size(DEFAULT_BLOCK_SIZE);

    // 1. binned-raw
    let enc0 = encode_i64_learned(input, DEFAULT_BLOCK_SIZE);
    let luts0 = DecodeLuts::from_slices(&enc0.lowers, &enc0.ebits);
    let mut out = vec![0i64; n];
    decode_binned_i64(&enc0, &enc0.bin_ids, &luts0, &mut out);
    assert_eq!(out, input, "binned-raw i64 roundtrip failed on {name}");
    let m_raw = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + enc0.bin_ids.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| encode_i64_learned(black_box(input), DEFAULT_BLOCK_SIZE)),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                decode_binned_i64(&enc0, black_box(&enc0.bin_ids), &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 2. binned + pivco(pha)
    let syms_pha = compress_bytes(&enc0.bin_ids, pha_opts).unwrap();
    let m_pha = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_pha.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_i64_learned(black_box(input), DEFAULT_BLOCK_SIZE);
                let s = compress_bytes(&enc.bin_ids, pha_opts).unwrap();
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let syms = decompress_bytes(black_box(&syms_pha)).unwrap();
                decode_binned_i64(&enc0, &syms, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 3. binned + pivco(op_pha)
    let syms_op = compress_bytes(&enc0.bin_ids, op_opts).unwrap();
    let m_op = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_op.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_i64_learned(black_box(input), DEFAULT_BLOCK_SIZE);
                let s = compress_bytes(&enc.bin_ids, op_opts).unwrap();
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let syms = decompress_bytes(black_box(&syms_op)).unwrap();
                decode_binned_i64(&enc0, &syms, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 4. binned + fastlanes(bp u8)
    let syms_fl = fl_pack_u8(&enc0.bin_ids);
    let mut syms_buf = vec![0u8; n];
    let m_bfl = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_fl.total_bytes()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_i64_learned(black_box(input), DEFAULT_BLOCK_SIZE);
                let s = fl_pack_u8(&enc.bin_ids);
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                fl_unpack_u8(black_box(&syms_fl), &mut syms_buf);
                decode_binned_i64(&enc0, &syms_buf, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 5. fastlanes(for + bp) via order-preserving XOR-sign flip into u64
    let ordered: Vec<u64> = input
        .iter()
        .map(|&v| v.cast_unsigned() ^ (1u64 << 63))
        .collect();
    let fl = fl_for_pack_u64(&ordered);
    let mut out_u64 = vec![0u64; n];
    let m_fl = Metrics {
        bpv: fl.total_bytes() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let ord: Vec<u64> = black_box(input)
                    .iter()
                    .map(|&v| v.cast_unsigned() ^ (1u64 << 63))
                    .collect();
                fl_for_pack_u64(&ord)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                fl_for_unpack_u64(black_box(&fl), &mut out_u64);
                for (d, &u) in out.iter_mut().zip(out_u64.iter()) {
                    *d = (u ^ (1u64 << 63)).cast_signed();
                }
                out[0]
            }),
        ),
    };

    // 6. pco order-0
    let pco_o0_cfg = ChunkConfig::default().with_delta_spec(DeltaSpec::NoOp);
    let pco_o0_bytes = simple_compress(input, &pco_o0_cfg).unwrap();
    let m_pco0 = Metrics {
        bpv: pco_o0_bytes.len() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| simple_compress(black_box(input), &pco_o0_cfg).unwrap()),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| simple_decompress::<i64>(black_box(&pco_o0_bytes)).unwrap()),
        ),
    };

    // 7. pco default
    let pco_cfg = ChunkConfig::default();
    let pco_bytes = simple_compress(input, &pco_cfg).unwrap();
    let m_pco = Metrics {
        bpv: pco_bytes.len() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| simple_compress(black_box(input), &pco_cfg).unwrap()),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| simple_decompress::<i64>(black_box(&pco_bytes)).unwrap()),
        ),
    };

    // 8. zstd level 3
    let input_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let zstd_bytes = zstd::bulk::compress(&input_bytes, 3).unwrap();
    let m_zstd = Metrics {
        bpv: zstd_bytes.len() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| zstd::bulk::compress(black_box(&input_bytes), 3).unwrap()),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| zstd::bulk::decompress(black_box(&zstd_bytes), raw_bytes).unwrap()),
        ),
    };

    ColumnResult {
        name: name.to_owned(),
        is_real,
        metrics: vec![m_raw, m_pha, m_op, m_bfl, m_fl, m_pco0, m_pco, m_zstd],
    }
}

// ---------------------------------------------------------------------------
// Float column benchmark (`f64`, with ALP + FastLanes baseline)
// ---------------------------------------------------------------------------

const FLOAT_CODECS: &[&str] = &[
    "binned-raw",
    "binned+pivco",
    "binned+op",
    "binned+fl",
    "alp+fl",
    "alp+bin+piv",
    "pco(o0)",
    "pco",
    "zstd(3)",
];

struct AlpEncoded {
    exponents: alp::Exponents,
    packed_ints: FlForU64,
    exc_pos: Vec<u32>,
    exc_vals: Vec<f64>,
}

fn alp_fl_encode(input: &[f64]) -> AlpEncoded {
    let (exponents, encoded, exc_pos_u64, exc_vals, _chunk_offsets) = f64::encode(input, None);
    let ordered: Vec<u64> = encoded
        .iter()
        .map(|&v| v.cast_unsigned() ^ (1u64 << 63))
        .collect();
    let packed_ints = fl_for_pack_u64(&ordered);
    let exc_pos: Vec<u32> = exc_pos_u64.into_iter().map(|p| p as u32).collect();
    AlpEncoded {
        exponents,
        packed_ints,
        exc_pos,
        exc_vals,
    }
}

fn alp_fl_decode(enc: &AlpEncoded, tmp_u64: &mut [u64], out: &mut [f64]) {
    fl_for_unpack_u64(&enc.packed_ints, tmp_u64);
    for (dst, &u) in out.iter_mut().zip(tmp_u64.iter()) {
        let i = (u ^ (1u64 << 63)).cast_signed();
        *dst = f64::decode_single(i, enc.exponents);
    }
    for (&pos, &val) in enc.exc_pos.iter().zip(enc.exc_vals.iter()) {
        out[pos as usize] = val;
    }
}

impl AlpEncoded {
    fn total_bytes(&self) -> usize {
        2 + self.packed_ints.total_bytes() + self.exc_pos.len() * 4 + self.exc_vals.len() * 8
    }
}

struct AlpBinnedPivcoEncoded {
    exponents: alp::Exponents,
    binned: EncodedBinned,
    syms_pha: Vec<u8>,
    exc_pos: Vec<u32>,
    exc_vals: Vec<f64>,
}

fn alp_binned_pivco_encode(input: &[f64], pha_opts: ByteOptions) -> AlpBinnedPivcoEncoded {
    let (exponents, encoded, exc_pos_u64, exc_vals, _chunk_offsets) = f64::encode(input, None);
    let binned = encode_i64_learned(&encoded, DEFAULT_BLOCK_SIZE);
    let syms_pha = compress_bytes(&binned.bin_ids, pha_opts).unwrap();
    let exc_pos: Vec<u32> = exc_pos_u64.into_iter().map(|p| p as u32).collect();
    AlpBinnedPivcoEncoded {
        exponents,
        binned,
        syms_pha,
        exc_pos,
        exc_vals,
    }
}

fn alp_binned_pivco_decode(
    enc: &AlpBinnedPivcoEncoded,
    luts: &DecodeLuts,
    tmp_i64: &mut [i64],
    out: &mut [f64],
) {
    let syms = decompress_bytes(&enc.syms_pha).unwrap();
    decode_binned_i64(&enc.binned, &syms, luts, tmp_i64);
    for (dst, &i) in out.iter_mut().zip(tmp_i64.iter()) {
        *dst = f64::decode_single(i, enc.exponents);
    }
    for (&pos, &val) in enc.exc_pos.iter().zip(enc.exc_vals.iter()) {
        out[pos as usize] = val;
    }
}

impl AlpBinnedPivcoEncoded {
    fn total_bytes(&self) -> usize {
        2 + binned_meta_and_raw_bytes(&self.binned)
            + self.syms_pha.len()
            + self.exc_pos.len() * 4
            + self.exc_vals.len() * 8
    }
}

fn bench_f64_column(name: &str, is_real: bool, input: &[f64]) -> ColumnResult {
    let n = input.len();
    let raw_bytes = n * 8;
    let pha_opts = ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE);
    let op_opts = ByteOptions::op_pha().with_block_size(DEFAULT_BLOCK_SIZE);

    // 1. binned-raw
    let enc0 = encode_f64_learned(input, DEFAULT_BLOCK_SIZE);
    let luts0 = DecodeLuts::from_slices(&enc0.lowers, &enc0.ebits);
    let mut out = vec![0.0f64; n];
    decode_binned_f64(&enc0, &enc0.bin_ids, &luts0, &mut out);
    for (a, b) in out.iter().zip(input.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "binned-raw f64 failed on {name}");
    }
    let m_raw = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + enc0.bin_ids.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| encode_f64_learned(black_box(input), DEFAULT_BLOCK_SIZE)),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                decode_binned_f64(&enc0, black_box(&enc0.bin_ids), &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 2. binned + pivco(pha)
    let syms_pha = compress_bytes(&enc0.bin_ids, pha_opts).unwrap();
    let m_pha = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_pha.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_f64_learned(black_box(input), DEFAULT_BLOCK_SIZE);
                let s = compress_bytes(&enc.bin_ids, pha_opts).unwrap();
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let syms = decompress_bytes(black_box(&syms_pha)).unwrap();
                decode_binned_f64(&enc0, &syms, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 3. binned + pivco(op_pha)
    let syms_op = compress_bytes(&enc0.bin_ids, op_opts).unwrap();
    let m_op = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_op.len()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_f64_learned(black_box(input), DEFAULT_BLOCK_SIZE);
                let s = compress_bytes(&enc.bin_ids, op_opts).unwrap();
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let syms = decompress_bytes(black_box(&syms_op)).unwrap();
                decode_binned_f64(&enc0, &syms, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 4. binned + fastlanes(bp u8)
    let syms_fl = fl_pack_u8(&enc0.bin_ids);
    let mut syms_buf = vec![0u8; n];
    let m_bfl = Metrics {
        bpv: (binned_meta_and_raw_bytes(&enc0) + syms_fl.total_bytes()) as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                let enc = encode_f64_learned(black_box(input), DEFAULT_BLOCK_SIZE);
                let s = fl_pack_u8(&enc.bin_ids);
                (enc, s)
            }),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                fl_unpack_u8(black_box(&syms_fl), &mut syms_buf);
                decode_binned_f64(&enc0, &syms_buf, &luts0, &mut out);
                out[0]
            }),
        ),
    };

    // 5. ALP + FastLanes(FoR+BP)
    let alp_enc = alp_fl_encode(input);
    let mut tmp_u64 = vec![0u64; n];
    alp_fl_decode(&alp_enc, &mut tmp_u64, &mut out);
    for (a, b) in out.iter().zip(input.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "alp+fl f64 failed on {name}");
    }
    let m_alp = Metrics {
        bpv: alp_enc.total_bytes() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(raw_bytes, time_median(|| alp_fl_encode(black_box(input)))),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                alp_fl_decode(black_box(&alp_enc), &mut tmp_u64, &mut out);
                out[0]
            }),
        ),
    };

    // 5b. ALP + Binned + Pivco(PHA)
    let alp_bp = alp_binned_pivco_encode(input, pha_opts);
    let alp_bp_luts = DecodeLuts::from_slices(&alp_bp.binned.lowers, &alp_bp.binned.ebits);
    let mut tmp_i64 = vec![0i64; n];
    alp_binned_pivco_decode(&alp_bp, &alp_bp_luts, &mut tmp_i64, &mut out);
    for (a, b) in out.iter().zip(input.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "alp+bin+piv f64 failed on {name}");
    }
    let m_alp_bp = Metrics {
        bpv: alp_bp.total_bytes() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| alp_binned_pivco_encode(black_box(input), pha_opts)),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| {
                alp_binned_pivco_decode(black_box(&alp_bp), &alp_bp_luts, &mut tmp_i64, &mut out);
                out[0]
            }),
        ),
    };

    // 6. pco order-0
    let pco_o0_cfg = ChunkConfig::default().with_delta_spec(DeltaSpec::NoOp);
    let pco_o0_bytes = simple_compress(input, &pco_o0_cfg).unwrap();
    let m_pco0 = Metrics {
        bpv: pco_o0_bytes.len() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| simple_compress(black_box(input), &pco_o0_cfg).unwrap()),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| simple_decompress::<f64>(black_box(&pco_o0_bytes)).unwrap()),
        ),
    };

    // 7. pco default
    let pco_cfg = ChunkConfig::default();
    let pco_bytes = simple_compress(input, &pco_cfg).unwrap();
    let m_pco = Metrics {
        bpv: pco_bytes.len() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| simple_compress(black_box(input), &pco_cfg).unwrap()),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| simple_decompress::<f64>(black_box(&pco_bytes)).unwrap()),
        ),
    };

    // 8. zstd level 3
    let input_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let zstd_bytes = zstd::bulk::compress(&input_bytes, 3).unwrap();
    let m_zstd = Metrics {
        bpv: zstd_bytes.len() as f64 * 8.0 / n as f64,
        enc_gbs: to_gbs(
            raw_bytes,
            time_median(|| zstd::bulk::compress(black_box(&input_bytes), 3).unwrap()),
        ),
        dec_gbs: to_gbs(
            raw_bytes,
            time_median(|| zstd::bulk::decompress(black_box(&zstd_bytes), raw_bytes).unwrap()),
        ),
    };

    ColumnResult {
        name: name.to_owned(),
        is_real,
        metrics: vec![
            m_raw, m_pha, m_op, m_bfl, m_alp, m_alp_bp, m_pco0, m_pco, m_zstd,
        ],
    }
}

// ---------------------------------------------------------------------------
// Synthetic datasets & real column loader
// ---------------------------------------------------------------------------

fn gen_u64_skewed() -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(42);
    (0..SYNTH_ROWS)
        .map(|_| match rng.random_range(0..100u32) {
            0..60 => 0,
            60..85 => rng.random_range(1..16),
            85..95 => rng.random_range(16..4096),
            _ => rng.random_range(4096..1_000_000),
        })
        .collect()
}

fn gen_u64_zipf() -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(45);
    (0..SYNTH_ROWS)
        .map(|_| {
            let draw = rng.random_range(0..1000u32);
            if draw < 520 {
                0
            } else if draw < 720 {
                1
            } else if draw < 830 {
                2
            } else if draw < 900 {
                rng.random_range(3..8)
            } else if draw < 960 {
                rng.random_range(8..64)
            } else {
                rng.random_range(64..65_536)
            }
        })
        .collect()
}

fn gen_i64_clustered() -> Vec<i64> {
    let mut rng = StdRng::seed_from_u64(43);
    (0..SYNTH_ROWS)
        .map(|_| match rng.random_range(0..4u32) {
            0 => -1_000_000 + rng.random_range(0..1024),
            1 => 0,
            2 => 500_000 + rng.random_range(0..4096),
            _ => 10_000_000 + rng.random_range(0..256),
        })
        .collect()
}

fn gen_f64_decimal() -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(46);
    (0..SYNTH_ROWS)
        .map(|_| {
            if rng.random_range(0..100u32) == 0 {
                rng.random_range(-10_000.0..10_000.0)
            } else {
                f64::from(rng.random_range(0..50_000i32)) * 0.01
            }
        })
        .collect()
}

fn gen_f64_multimodal() -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(44);
    (0..SYNTH_ROWS)
        .map(|_| match rng.random_range(0..4u32) {
            0 => 0.0,
            1 => 100.0 + f64::from(rng.random_range(0..10_000u32)) * 0.01,
            2 => -50.0 + f64::from(rng.random_range(0..1000u32)) * 0.001,
            _ => 1_000_000.0 + f64::from(rng.random_range(0..500u32)),
        })
        .collect()
}

fn gen_f64_continuous() -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(47);
    (0..SYNTH_ROWS)
        .map(|_| {
            let u1: f64 = rng.random_range(1e-6..1.0);
            let u2: f64 = rng.random_range(0.0..1.0);
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            (z * 0.5).exp() * 100.0
        })
        .collect()
}

fn load_u64_file(path: &Path) -> Vec<u64> {
    let bytes = fs::read(path).unwrap();
    let count = (bytes.len() / 8).min(MAX_REAL_ROWS);
    bytes[..count * 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| u64::from_le_bytes(c))
        .collect()
}

fn load_f64_file(path: &Path) -> Vec<f64> {
    let bytes = fs::read(path).unwrap();
    let count = (bytes.len() / 8).min(MAX_REAL_ROWS);
    bytes[..count * 8]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect()
}

fn list_files_with_ext(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some(ext))
        .collect();
    paths.sort();
    paths
}

// ---------------------------------------------------------------------------
// Table rendering with geomean rows
// ---------------------------------------------------------------------------

type GroupFilter = (&'static str, fn(&ColumnResult) -> bool);

fn print_metric_table(
    title: &str,
    codecs: &[&str],
    results: &[ColumnResult],
    extract: impl Fn(&Metrics) -> f64,
    decimals: usize,
) {
    println!("\n### {title}\n");
    print!("| {:<30} |", "column");
    for &c in codecs {
        print!(" {c:>12} |");
    }
    println!();
    print!("| {:<30} |", "---");
    for _ in codecs {
        print!(" {:>12} |", "---:");
    }
    println!();

    for r in results {
        print!("| {:<30} |", r.name);
        for m in &r.metrics {
            let v = extract(m);
            print!(" {v:>12.decimals$} |");
        }
        println!();
    }

    let groups: &[GroupFilter] = &[
        ("geomean (synth)", |r| !r.is_real),
        ("geomean (real)", |r| r.is_real),
        ("geomean (all)", |_| true),
    ];
    for (label, pred) in groups {
        let subset: Vec<&ColumnResult> = results.iter().filter(|r| pred(r)).collect();
        if subset.is_empty() {
            continue;
        }
        // Skip duplicate "all" row if only one group exists.
        if *label == "geomean (all)"
            && (subset.iter().all(|r| !r.is_real) || subset.iter().all(|r| r.is_real))
        {
            continue;
        }
        print!("| **{label:<26}** |");
        for ci in 0..codecs.len() {
            let vals: Vec<f64> = subset.iter().map(|r| extract(&r.metrics[ci])).collect();
            let gm = geomean(&vals);
            print!(" **{gm:>8.decimals$}** |");
        }
        println!();
    }
}

fn main() {
    let data_root = std::env::var("BINNED_BENCH_DATA")
        .map_or_else(|_| PathBuf::from(".bench-data"), PathBuf::from);

    // ---- Integers ----
    let mut int_results = vec![
        bench_u64_column("synth/u64_skewed(pow2)", false, &gen_u64_skewed(), true),
        bench_u64_column("synth/u64_zipf(pow2)", false, &gen_u64_zipf(), true),
        bench_i64_column("synth/i64_clustered", false, &gen_i64_clustered()),
    ];

    for path in list_files_with_ext(&data_root.join("ints"), "u64") {
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let vals = load_u64_file(&path);
        if vals.len() >= 1024 {
            // Use learned bins for arbitrary real columns (handles shifted offsets like EventTime).
            int_results.push(bench_u64_column(
                &format!("real/{stem}"),
                true,
                &vals,
                false,
            ));
        }
    }

    println!("## Integer Columns (262,144 rows)");
    print_metric_table(
        "Size (bits/value, lower is better)",
        INT_CODECS,
        &int_results,
        |m| m.bpv,
        2,
    );
    print_metric_table(
        "Encode (GB/s, higher is better)",
        INT_CODECS,
        &int_results,
        |m| m.enc_gbs,
        2,
    );
    print_metric_table(
        "Decode (GB/s, higher is better)",
        INT_CODECS,
        &int_results,
        |m| m.dec_gbs,
        2,
    );

    // ---- Floats ----
    let mut float_results = vec![
        bench_f64_column("synth/f64_decimal", false, &gen_f64_decimal()),
        bench_f64_column("synth/f64_multimodal", false, &gen_f64_multimodal()),
        bench_f64_column("synth/f64_continuous", false, &gen_f64_continuous()),
    ];

    for path in list_files_with_ext(&data_root.join("floats"), "f64") {
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let vals = load_f64_file(&path);
        if vals.len() >= 1024 {
            float_results.push(bench_f64_column(&format!("real/{stem}"), true, &vals));
        }
    }

    println!("\n## Float Columns (262,144 rows)");
    print_metric_table(
        "Size (bits/value, lower is better)",
        FLOAT_CODECS,
        &float_results,
        |m| m.bpv,
        2,
    );
    print_metric_table(
        "Encode (GB/s, higher is better)",
        FLOAT_CODECS,
        &float_results,
        |m| m.enc_gbs,
        2,
    );
    print_metric_table(
        "Decode (GB/s, higher is better)",
        FLOAT_CODECS,
        &float_results,
        |m| m.dec_gbs,
        2,
    );
}
