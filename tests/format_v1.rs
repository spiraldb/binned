// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Golden test vectors for format v1.
//!
//! Each file in `tests/fixtures/v1` holds the metadata, streams and decoded values of one column.
//! Add or change a case in [`cases`] and run `cargo test --test format_v1 -- --ignored bless` to
//! rewrite every file, so a format change shows up as a diff of the vectors.

mod common;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::path::PathBuf;

use binned::BinnedParts;
use binned::Layout;
use binned::TableKind;
use binned::ValueType;
use binned::detect_f16_bits_tz;
use binned::encode_f32_learned;
use binned::encode_f64_learned;
use binned::encode_i64_learned;
use binned::encode_u64_learned;
use binned::encode_u64_pow2;
use binned::learn_bins_dp;
use binned::pack_4way_from_ordered;
use common::reference_ordered;

/// One stored column.
struct Vector {
    value_type: ValueType,
    table: TableKind,
    block_size: u32,
    tz: u8,
    lowers: Vec<u64>,
    ebits: Vec<u8>,
    bin_ids: Vec<u8>,
    raw_lane_offsets: Vec<u8>,
    raw_bits: Vec<u8>,
    /// Raw bits of each value, zero-extended to `u64`.
    values: Vec<u64>,
}

impl Vector {
    fn parts(&self) -> BinnedParts<'_> {
        BinnedParts {
            value_type: self.value_type,
            table: self.table,
            layout: Layout::Interleaved4,
            block_size: self.block_size,
            tz: self.tz,
            features: 0,
            lowers: &self.lowers,
            ebits: &self.ebits,
            bin_ids: &self.bin_ids,
            raw_lane_offsets: &self.raw_lane_offsets,
            raw_bits: &self.raw_bits,
        }
    }

    fn to_text(&self) -> String {
        let hex = |bytes: &[u8]| {
            bytes.iter().fold(String::new(), |mut s, b| {
                let _ = write!(s, "{b:02x}");
                s
            })
        };
        let list = |items: Vec<String>| items.join(",");
        let mut s = String::from(
            "# binned format v1 test vector. Generated: run `cargo test --test format_v1 -- --ignored bless`.\n",
        );
        let _ = writeln!(s, "value_type {}", self.value_type as u8);
        let _ = writeln!(s, "table {}", self.table as u8);
        let _ = writeln!(s, "layout {}", Layout::Interleaved4 as u8);
        let _ = writeln!(s, "block_size {}", self.block_size);
        let _ = writeln!(s, "tz {}", self.tz);
        let _ = writeln!(s, "features 0");
        let _ = writeln!(
            s,
            "lowers {}",
            list(self.lowers.iter().map(|x| format!("{x:x}")).collect())
        );
        let _ = writeln!(
            s,
            "ebits {}",
            list(self.ebits.iter().map(u8::to_string).collect())
        );
        let _ = writeln!(s, "bin_ids {}", hex(&self.bin_ids));
        let _ = writeln!(s, "raw_lane_offsets {}", hex(&self.raw_lane_offsets));
        let _ = writeln!(s, "raw_bits {}", hex(&self.raw_bits));
        let _ = writeln!(
            s,
            "values {}",
            list(self.values.iter().map(|x| format!("{x:x}")).collect())
        );
        s
    }

    fn parse(text: &str) -> Self {
        let fields: BTreeMap<&str, &str> = text
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
            .map(|line| line.split_once(' ').unwrap_or((line, "")))
            .collect();
        let field = |name: &str| {
            *fields
                .get(name)
                .unwrap_or_else(|| unreachable!("missing {name}"))
        };
        let hex = |name: &str| -> Vec<u8> {
            let s = field(name);
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
                .collect()
        };
        let list_hex = |name: &str| -> Vec<u64> {
            let s = field(name);
            s.split(',')
                .filter(|x| !x.is_empty())
                .map(|x| u64::from_str_radix(x, 16).unwrap())
                .collect()
        };
        let byte = |name: &str| field(name).parse::<u8>().unwrap();
        assert_eq!(field("layout"), "0");
        assert_eq!(field("features"), "0");
        Self {
            value_type: ValueType::try_from(byte("value_type")).unwrap(),
            table: TableKind::try_from(byte("table")).unwrap(),
            block_size: field("block_size").parse().unwrap(),
            tz: byte("tz"),
            lowers: list_hex("lowers"),
            ebits: field("ebits")
                .split(',')
                .filter(|x| !x.is_empty())
                .map(|x| x.parse().unwrap())
                .collect(),
            bin_ids: hex("bin_ids"),
            raw_lane_offsets: hex("raw_lane_offsets"),
            raw_bits: hex("raw_bits"),
            values: list_hex("values"),
        }
    }
}

/// The forward bijection from a value's raw bits (zero-extended) to its ordered value `q`.
fn to_ordered(value_type: ValueType, table: TableKind, tz: u8, bits: u64) -> u64 {
    let width = u32::from(value_type.bit_width());
    let ones = u64::MAX >> (64 - width);
    if value_type.is_float() {
        let negative = (bits >> (width - 1)) & 1 == 1;
        let width_mask = ones >> tz;
        let top_bit = 1u64 << (width - 1 - u32::from(tz));
        (bits >> tz) ^ if negative { width_mask } else { top_bit }
    } else if value_type.is_signed_int() && table == TableKind::Explicit {
        bits ^ (1u64 << (width - 1))
    } else {
        bits
    }
}

fn all_to_ordered(value_type: ValueType, table: TableKind, tz: u8, values: &[u64]) -> Vec<u64> {
    values
        .iter()
        .map(|&v| to_ordered(value_type, table, tz, v))
        .collect()
}

fn from_encoded(
    value_type: ValueType,
    block_size: u32,
    enc: binned::EncodedBinned,
    values: Vec<u64>,
) -> Vector {
    Vector {
        value_type,
        table: enc.table,
        block_size,
        tz: enc.tz,
        lowers: enc.lowers,
        ebits: enc.ebits,
        bin_ids: enc.bin_ids,
        raw_lane_offsets: enc.raw_lane_offsets,
        raw_bits: enc.raw_bits,
        values,
    }
}

fn pow2(value_type: ValueType, block_size: u32, values: Vec<u64>) -> Vector {
    let enc = encode_u64_pow2(&values, block_size as usize);
    from_encoded(value_type, block_size, enc, values)
}

/// Explicit bins learned on every value, for types without a typed encoder.
fn learned(value_type: ValueType, block_size: u32, tz: u8, values: Vec<u64>) -> Vector {
    let ordered = all_to_ordered(value_type, TableKind::Explicit, tz, &values);
    let (min, max) = ordered
        .iter()
        .fold((u64::MAX, 0), |(lo, hi), &q| (lo.min(q), hi.max(q)));
    let (lowers, ebits) = learn_bins_dp(&mut ordered.clone(), ordered.len(), min, max);
    explicit(value_type, block_size, tz, lowers, ebits, values)
}

fn explicit(
    value_type: ValueType,
    block_size: u32,
    tz: u8,
    lowers: Vec<u64>,
    ebits: Vec<u8>,
    values: Vec<u64>,
) -> Vector {
    let ordered = all_to_ordered(value_type, TableKind::Explicit, tz, &values);
    let (bin_ids, raw_lane_offsets, raw_bits) =
        pack_4way_from_ordered(&ordered, &lowers, &ebits, block_size as usize);
    Vector {
        value_type,
        table: TableKind::Explicit,
        block_size,
        tz,
        lowers,
        ebits,
        bin_ids,
        raw_lane_offsets,
        raw_bits,
        values,
    }
}

fn f64_bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

/// Every vector, by file name.
#[expect(clippy::too_many_lines, reason = "a flat list of test vectors")]
fn cases() -> Vec<(&'static str, Vector)> {
    let wide: Vec<u64> = vec![
        0,
        1,
        2,
        3,
        4,
        7,
        8,
        255,
        256,
        65_535,
        1 << 20,
        (1 << 29) - 1,
        1 << 29,
        (1 << 57) - 1,
        1 << 57,
        (1 << 58) + 3,
        1 << 63,
        u64::MAX - 1,
        u64::MAX,
        12_345,
        6_789_012,
        42,
        9,
    ];
    let clustered: Vec<u64> = (0..50u64)
        .map(|i| match i % 3 {
            0 => 100 + i,
            1 => 1_000_000 + i * 13,
            _ => 7,
        })
        .collect();
    let signed: Vec<i64> = (0..40i64)
        .map(|i| match i % 5 {
            0 => i64::MIN + i,
            1 => -1_000 + i * 17,
            2 => 0,
            3 => i * 1_000_003,
            _ => i64::MAX - i,
        })
        .collect();
    let f64_specials = [
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
        1.5,
        -2.25,
        f64::MIN_POSITIVE,
        5e-324,
        f64::MAX,
        f64::MIN,
        std::f64::consts::PI,
    ];
    let f64_halves: Vec<f64> = (0..37).map(|i| f64::from(i - 18) * 0.5).collect();
    let f32_values: Vec<f32> = (0..29)
        .map(|i| match i % 4 {
            0 => i as f32 * 0.125,
            1 => -(i as f32) * 1024.0,
            2 => f32::INFINITY,
            _ => 1.0e-3,
        })
        .collect();
    let f16_bits: Vec<u64> = vec![
        0x0000, 0x8000, 0x3c00, 0xbc00, 0x7c00, 0xfc00, 0x4200, 0xc600, 0x3800, 0x5640,
    ];
    let f16_tz = detect_f16_bits_tz(&f16_bits.iter().map(|&b| b as u16).collect::<Vec<_>>());
    let i16_values: Vec<u64> = (-300i16..300)
        .step_by(37)
        .chain([i16::MIN, i16::MAX, -1])
        .map(|v| u64::from(v as u16))
        .collect();
    let i8_values: Vec<u64> = [-128i8, -1, 0, 1, 127, 5, 6, 7, -100, -99]
        .into_iter()
        .map(|v| u64::from(v as u8))
        .collect();
    let i32_non_negative: Vec<u64> = [0u32, 1, i32::MAX as u32, 1000, 65_536, 3, 2, 77]
        .into_iter()
        .map(u64::from)
        .collect();
    let u16_blocks: Vec<u64> = (0..8_200u64)
        .map(|i| {
            if i % 7 == 0 {
                60_000 + i % 5_000
            } else {
                (i * 31) % 4_000
            }
        })
        .collect();

    vec![
        ("u64_pow2_empty", pow2(ValueType::U64, 8192, vec![])),
        (
            "u64_pow2_no_remainders",
            pow2(ValueType::U64, 8, vec![0, 1, 1, 0, 1]),
        ),
        ("u64_pow2_all_widths", pow2(ValueType::U64, 8, wide.clone())),
        (
            "u64_pow2_blocks_with_tail",
            pow2(
                ValueType::U64,
                32,
                (0..103u64).map(|i| i * i * 977).collect(),
            ),
        ),
        (
            "u8_pow2",
            pow2(ValueType::U8, 16, (0..=255u64).step_by(7).collect()),
        ),
        (
            "i32_pow2_non_negative",
            pow2(ValueType::I32, 4, i32_non_negative),
        ),
        (
            "u64_explicit_learned",
            from_encoded(
                ValueType::U64,
                16,
                encode_u64_learned(&clustered, 16),
                clustered,
            ),
        ),
        (
            "u64_explicit_width_64",
            explicit(ValueType::U64, 4, 0, vec![0], vec![64], wide),
        ),
        (
            // The middle bin has remainder bits but no rows, so every lane is empty.
            "u32_explicit_empty_lanes",
            explicit(
                ValueType::U32,
                8,
                0,
                vec![0, 1, 5],
                vec![0, 2, 0],
                vec![0, 5, 5, 0, 5, 0],
            ),
        ),
        (
            "u16_explicit_blocks",
            from_encoded(
                ValueType::U16,
                8192,
                encode_u64_learned(&u16_blocks, 8192),
                u16_blocks,
            ),
        ),
        (
            "i64_explicit_learned",
            from_encoded(
                ValueType::I64,
                8,
                encode_i64_learned(&signed, 8),
                signed.iter().map(|&v| v as u64).collect(),
            ),
        ),
        ("i16_explicit", learned(ValueType::I16, 12, 0, i16_values)),
        ("i8_explicit", learned(ValueType::I8, 4, 0, i8_values)),
        (
            "f64_explicit_specials",
            from_encoded(
                ValueType::F64,
                4,
                encode_f64_learned(&f64_specials, 4),
                f64_bits(&f64_specials),
            ),
        ),
        (
            "f64_explicit_tz",
            from_encoded(
                ValueType::F64,
                8,
                encode_f64_learned(&f64_halves, 8),
                f64_bits(&f64_halves),
            ),
        ),
        (
            "f32_explicit",
            from_encoded(
                ValueType::F32,
                8,
                encode_f32_learned(&f32_values, 8),
                f32_values.iter().map(|x| u64::from(x.to_bits())).collect(),
            ),
        ),
        (
            "f16_explicit_tz",
            learned(ValueType::F16, 4, f16_tz, f16_bits),
        ),
    ]
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1")
}

fn fixture_path(name: &str) -> PathBuf {
    fixture_dir().join(format!("{name}.txt"))
}

/// Raw bits of each decoded value, zero-extended like `Vector::values`.
fn decoded_bits(vector: &Vector) -> Vec<u64> {
    let col = vector.parts().validate().unwrap();
    let width = vector.value_type.bit_width();
    let ones = u64::MAX >> (64 - u32::from(width));
    match vector.value_type {
        ValueType::U8 | ValueType::U16 | ValueType::U32 | ValueType::U64 => {
            col.decode_u64().unwrap()
        }
        ValueType::I8 | ValueType::I16 | ValueType::I32 | ValueType::I64 => col
            .decode_i64()
            .unwrap()
            .into_iter()
            .map(|v| v as u64 & ones)
            .collect(),
        ValueType::F16 => col
            .decode_f16_bits()
            .unwrap()
            .into_iter()
            .map(u64::from)
            .collect(),
        ValueType::F32 => col
            .decode_f32()
            .unwrap()
            .into_iter()
            .map(|x| u64::from(x.to_bits()))
            .collect(),
        ValueType::F64 => col
            .decode_f64()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect(),
    }
}

fn check_vector(name: &str, vector: &Vector) {
    let parts = vector.parts();
    let col = parts
        .validate()
        .unwrap_or_else(|e| unreachable!("{name}: {e}"));
    col.check_values()
        .unwrap_or_else(|e| unreachable!("{name}: {e}"));

    // The values, through the typed decoders.
    assert_eq!(decoded_bits(vector), vector.values, "{name}: typed decode");

    // The ordered values, through the crate and through the reference reader.
    let ordered = col.decode_ordered();
    assert_eq!(
        reference_ordered(&parts),
        ordered,
        "{name}: reference reader"
    );
    let forward = all_to_ordered(vector.value_type, vector.table, vector.tz, &vector.values);
    assert_eq!(forward, ordered, "{name}: bijection");

    // The writer, given the stored table, reproduces the stored bytes.
    let block = vector.block_size as usize;
    let repacked = match vector.table {
        TableKind::Pow2 => {
            let enc = encode_u64_pow2(&ordered, block);
            (enc.bin_ids, enc.raw_lane_offsets, enc.raw_bits)
        }
        TableKind::Explicit => {
            pack_4way_from_ordered(&ordered, &vector.lowers, &vector.ebits, block)
        }
    };
    assert_eq!(repacked.0, vector.bin_ids, "{name}: bin_ids");
    assert_eq!(
        repacked.1, vector.raw_lane_offsets,
        "{name}: raw_lane_offsets"
    );
    assert_eq!(repacked.2, vector.raw_bits, "{name}: raw_bits");
}

#[test]
#[expect(clippy::tests_outside_test_module, reason = "integration test crate")]
fn every_case_has_a_vector() {
    for (name, _) in cases() {
        assert!(
            fixture_path(name).exists(),
            "{name} has no vector: run `cargo test --test format_v1 -- --ignored bless`"
        );
    }
}

#[test]
#[expect(clippy::tests_outside_test_module, reason = "integration test crate")]
fn vectors_decode_and_repack() {
    let mut count = 0;
    for entry in std::fs::read_dir(fixture_dir()).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let vector = Vector::parse(&std::fs::read_to_string(&path).unwrap());
        check_vector(&name, &vector);
        count += 1;
    }
    assert!(count >= cases().len());
}

#[test]
#[expect(clippy::tests_outside_test_module, reason = "integration test crate")]
fn cases_match_their_vectors() {
    // A changed case would no longer describe its vector. Learned bins may change between
    // releases, so this compares only cases whose bytes follow from the format alone.
    for (name, case) in cases() {
        let Ok(text) = std::fs::read_to_string(fixture_path(name)) else {
            continue;
        };
        let stored = Vector::parse(&text);
        assert_eq!(stored.values, case.values, "{name}: values");
        if case.table == TableKind::Pow2 {
            assert_eq!(stored.to_text(), case.to_text(), "{name}");
        }
    }
}

#[test]
#[expect(clippy::tests_outside_test_module, reason = "integration test crate")]
#[ignore = "rewrites every vector; run with --ignored bless"]
fn bless() {
    std::fs::create_dir_all(fixture_dir()).unwrap();
    for (name, case) in cases() {
        check_vector(name, &case);
        std::fs::write(fixture_path(name), case.to_text()).unwrap();
    }
}
