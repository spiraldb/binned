// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Hegel property-based test suite for `binned`'s `Pow2` and DP-learned codecs.

mod common;

use binned::BinnedParts;
use binned::DecodeLuts;
use binned::EncodedBinned;
use binned::Layout;
use binned::POW2_EBITS;
use binned::POW2_LOWERS;
use binned::TableKind;
use binned::ValueType;
use binned::encode_f32_learned;
use binned::encode_f64_learned;
use binned::encode_i64_learned;
use binned::encode_u64_learned;
use binned::encode_u64_pow2;
use binned::ordered_quant_to_f32;
use binned::pack_4way_from_ordered;
use binned::read_lane_offsets;
use binned::unpack_block_4way_f64;
use binned::unpack_block_4way_i64;
use binned::unpack_block_4way_u64;
use common::reference_ordered;
use hegel::Settings;
use hegel::TestCase;
use hegel::generators as gs;

const DEFAULT_TEST_CASES: u64 = 30;

fn prop_settings() -> Settings {
    let cases = std::env::var("HEGEL_TEST_CASES")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_TEST_CASES);
    Settings::new().test_cases(cases)
}

/// Decodes every block of `enc` through the raw block API.
///
/// `decode` unpacks one block, given its bin IDs, lane offsets and output. It may rely on the 16
/// bytes of slack that the encoders append to `raw_bits`.
fn decode_blocks<T: Copy + Default>(
    enc: &EncodedBinned,
    block_size: usize,
    decode: impl Fn(&[u8], [usize; 4], &mut [T]),
) -> Vec<T> {
    let mut out = vec![T::default(); enc.bin_ids.len()];
    for (b, (syms, dst)) in enc
        .bin_ids
        .chunks(block_size)
        .zip(out.chunks_mut(block_size))
        .enumerate()
    {
        // Blocks without remainder bits have no lane offsets.
        let offs = if enc.max_ebits == 0 {
            [0; 4]
        } else {
            read_lane_offsets(&enc.raw_lane_offsets, b)
        };
        decode(syms, offs, dst);
    }
    out
}

fn decode_u64(enc: &EncodedBinned, luts: &DecodeLuts, block_size: usize) -> Vec<u64> {
    decode_blocks(enc, block_size, |syms, offs, dst| {
        // SAFETY: Every encoder appends 16B trailing slack.
        unsafe { unpack_block_4way_u64(syms, offs, &enc.raw_bits, luts, enc.max_ebits, dst) }
    })
}

#[hegel::test(prop_settings())]
#[expect(clippy::tests_outside_test_module, reason = "integration test crate")]
fn prop_u64_pow2_and_learned_roundtrip(tc: TestCase) {
    let block_size = tc.draw(gs::sampled_from(vec![1usize, 7, 64, 256, 8192]));
    let vals: Vec<u64> = tc.draw(gs::vecs(gs::integers::<u64>()).max_size(600));

    // 1. Implicit Pow2 roundtrip
    let pow2 = encode_u64_pow2(&vals, block_size);
    let luts = DecodeLuts::from_slices(&POW2_LOWERS, &POW2_EBITS);
    assert_eq!(decode_u64(&pow2, &luts, block_size), vals);

    // 2. DP-learned Explicit roundtrip
    let exp = encode_u64_learned(&vals, block_size);
    let luts_exp = DecodeLuts::from_slices(&exp.lowers, &exp.ebits);
    assert_eq!(decode_u64(&exp, &luts_exp, block_size), vals);
}

#[hegel::test(prop_settings())]
#[expect(clippy::tests_outside_test_module, reason = "integration test crate")]
fn prop_i64_and_floats_roundtrip(tc: TestCase) {
    let block_size = tc.draw(gs::sampled_from(vec![3usize, 32, 128, 8192]));
    let i64_vals: Vec<i64> = tc.draw(gs::vecs(gs::integers::<i64>()).max_size(400));
    let enc_i = encode_i64_learned(&i64_vals, block_size);
    let luts_i = DecodeLuts::from_slices(&enc_i.lowers, &enc_i.ebits);
    let out_i = decode_blocks(&enc_i, block_size, |syms, offs, dst| {
        // SAFETY: `encode_i64_learned` appends 16B trailing slack.
        unsafe {
            unpack_block_4way_i64(syms, offs, &enc_i.raw_bits, &luts_i, enc_i.max_ebits, dst);
        }
    });
    assert_eq!(out_i, i64_vals);

    let f64_bits: Vec<u64> = tc.draw(gs::vecs(gs::integers::<u64>()).max_size(400));
    let f64_vals: Vec<f64> = f64_bits.iter().map(|&b| f64::from_bits(b)).collect();
    let enc_f = encode_f64_learned(&f64_vals, block_size);
    let luts_f = DecodeLuts::from_slices(&enc_f.lowers, &enc_f.ebits);
    let out_f = decode_blocks(&enc_f, block_size, |syms, offs, dst| {
        // SAFETY: `encode_f64_learned` appends 16B trailing slack.
        unsafe {
            unpack_block_4way_f64(
                syms,
                offs,
                &enc_f.raw_bits,
                &luts_f,
                enc_f.max_ebits,
                enc_f.tz,
                dst,
            );
        }
    });
    let out_f_bits: Vec<u64> = out_f.into_iter().map(f64::to_bits).collect();
    assert_eq!(out_f_bits, f64_bits);

    let f32_bits: Vec<u32> = tc.draw(gs::vecs(gs::integers::<u32>()).max_size(400));
    let f32_vals: Vec<f32> = f32_bits.iter().map(|&b| f32::from_bits(b)).collect();
    let enc_f32 = encode_f32_learned(&f32_vals, block_size);
    let luts_f32 = DecodeLuts::from_slices(&enc_f32.lowers, &enc_f32.ebits);
    let wm = u32::MAX >> enc_f32.tz;
    let tb = 1u32 << (31 - enc_f32.tz);
    let out_f32_bits: Vec<u32> = decode_u64(&enc_f32, &luts_f32, block_size)
        .into_iter()
        .map(|q| ordered_quant_to_f32(q, enc_f32.tz, wm, tb).to_bits())
        .collect();
    assert_eq!(out_f32_bits, f32_bits);
}

/// Packs random tables and values, optionally corrupts one stream, and checks that anything
/// `validate` accepts decodes like the reference reader without touching memory out of bounds.
#[hegel::test(prop_settings())]
#[expect(clippy::tests_outside_test_module, reason = "integration test crate")]
fn prop_validated_columns_decode_like_the_reference(tc: TestCase) {
    let small = |tc: &TestCase, n: usize| tc.draw(gs::integers::<usize>()) % n;
    let value_type = ValueType::ALL[small(&tc, ValueType::ALL.len())];
    // Mostly valid metadata, so that corrupted streams are what `validate` has to catch.
    let table = if !value_type.is_float() && tc.draw(gs::booleans()) {
        TableKind::Pow2
    } else {
        TableKind::Explicit
    };
    let block_size = tc.draw(gs::sampled_from(vec![4u32, 8, 12, 64]));
    let tz = match table {
        TableKind::Pow2 => 0,
        TableKind::Explicit => small(&tc, usize::from(value_type.max_tz()) + 1) as u8,
    };
    let bits = value_type.ordered_bits(tz);
    let max = match table {
        TableKind::Pow2 if value_type.is_signed_int() => value_type.max_ordered(0) >> 1,
        _ => value_type.max_ordered(tz),
    };
    let ordered: Vec<u64> = tc
        .draw(gs::vecs(gs::integers::<u64>()).max_size(200))
        .into_iter()
        .map(|q| q & max)
        .collect();
    let mut lowers: Vec<u64> = tc
        .draw(gs::vecs(gs::integers::<u64>()).max_size(8))
        .into_iter()
        .map(|q| q & max)
        .chain([0])
        .collect();
    lowers.sort_unstable();
    lowers.dedup();
    let ebits: Vec<u8> = lowers
        .iter()
        .map(|_| small(&tc, usize::from(bits) + 1) as u8)
        .collect();
    let (pack_lowers, pack_ebits) = match table {
        TableKind::Pow2 => (POW2_LOWERS.to_vec(), POW2_EBITS.to_vec()),
        TableKind::Explicit => (lowers.clone(), ebits.clone()),
    };
    let (mut ids, mut offsets, mut raw) =
        pack_4way_from_ordered(&ordered, &pack_lowers, &pack_ebits, block_size as usize);

    let flip = |tc: &TestCase, bytes: &mut Vec<u8>| {
        if !bytes.is_empty() {
            let i = small(tc, bytes.len());
            bytes[i] ^= 1 << small(tc, 8);
        }
    };
    match small(&tc, 8) {
        1 => flip(&tc, &mut ids),
        2 => flip(&tc, &mut offsets),
        3 => flip(&tc, &mut raw),
        4 => {
            let keep = small(&tc, raw.len() + 1);
            raw.truncate(keep);
        }
        _ => {}
    }

    let (table_lowers, table_ebits): (&[u64], &[u8]) = match table {
        TableKind::Pow2 => (&[], &[]),
        TableKind::Explicit => (&lowers, &ebits),
    };
    let parts = BinnedParts {
        value_type,
        table,
        layout: Layout::Interleaved4,
        block_size,
        tz,
        features: 0,
        lowers: table_lowers,
        ebits: table_ebits,
        bin_ids: &ids,
        raw_lane_offsets: &offsets,
        raw_bits: &raw,
    };
    if let Ok(col) = parts.validate() {
        assert_eq!(col.decode_ordered(), reference_ordered(&parts));
        let _ = col.check_values();
        let typed = match value_type {
            ValueType::U8 | ValueType::U16 | ValueType::U32 | ValueType::U64 => {
                col.decode_u64().map(|v| v.len())
            }
            ValueType::I8 | ValueType::I16 | ValueType::I32 | ValueType::I64 => {
                col.decode_i64().map(|v| v.len())
            }
            ValueType::F16 => col.decode_f16_bits().map(|v| v.len()),
            ValueType::F32 => col.decode_f32().map(|v| v.len()),
            ValueType::F64 => col.decode_f64().map(|v| v.len()),
        };
        assert_eq!(typed, Ok(ids.len()));
    }
}
