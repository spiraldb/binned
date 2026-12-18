// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Reproducible layout sweep, compression checks and calibration data. See `COST_MODEL.md`.
#![allow(clippy::unwrap_used)]

mod counters;
mod grid;
#[path = "../compare/input.rs"]
mod input;
mod layouts;

use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use binned::cost::{DecodeModel, LayoutMetrics, Output, TERMS};
use binned::search::{Input, Search};
use binned::{
    DEFAULT_BLOCK_SIZE, DecodeLuts, POW2_EBITS, POW2_LOWERS, encode_f64_learned,
    encode_i64_learned, encode_u64_learned, encode_u64_pow2, f64_to_ordered_quant,
    ordered_quant_to_f64, read_lane_offsets, unpack_block_4way_f64, unpack_block_4way_i64,
    unpack_block_4way_u64,
};
use grid::Case;
use pivco::{ByteOptions, compress_bytes, decompress_bytes};

struct Timing {
    ns: f64,
    cycles: Option<f64>,
    instructions: Option<f64>,
}

fn measure<T: Copy + Default>(
    case: &Case,
    convert: impl Fn(u64) -> T,
    bits: impl Fn(T) -> u64,
    decode: impl Fn(&[u8], [usize; 4], &DecodeLuts, &mut [T]),
) -> Timing {
    let enc = &case.encoded;
    let lut = if enc.pow2_table {
        DecodeLuts::from_slices(&POW2_LOWERS, &POW2_EBITS)
    } else {
        DecodeLuts::from_slices(&enc.lowers, &enc.ebits)
    };
    let mut out = vec![T::default(); case.ordered.len()];
    let run = |out: &mut [T]| {
        for (b, (ids, dst)) in black_box(&enc.bin_ids)
            .chunks(case.block)
            .zip(out.chunks_mut(case.block))
            .enumerate()
        {
            let offsets = if enc.max_ebits == 0 {
                [0; 4]
            } else {
                read_lane_offsets(&enc.raw_lane_offsets, b)
            };
            decode(ids, offsets, &lut, dst);
        }
        black_box(out);
    };
    run(&mut out);
    for (&q, &v) in case.ordered.iter().zip(&out) {
        assert_eq!(bits(convert(q)), bits(v));
    }
    let reps = 32_768_usize.div_ceil(out.len());
    let mut times = [0.; 9];
    // Amortize process-counter reads across all nine batches. They are
    // outside the timed regions and never include compression or validation.
    let before = counters::counters();
    for t in &mut times {
        let start = Instant::now();
        for _ in 0..reps {
            run(&mut out);
        }
        *t = start.elapsed().as_secs_f64() * 1e9 / reps as f64;
    }
    let after = counters::counters();
    let per_pass = |i: usize| {
        let delta = after?[i].checked_sub(before?[i])?;
        (delta > 0).then_some(delta as f64 / (times.len() * reps) as f64)
    };
    let cycles = per_pass(0);
    let instructions = per_pass(1);
    times.sort_unstable_by(f64::total_cmp);
    Timing {
        ns: times[4],
        cycles,
        instructions,
    }
}

fn time(case: &Case) -> Timing {
    let enc = &case.encoded;
    let raw = &enc.raw_bits;
    let max = enc.max_ebits;
    let tz = enc.tz;
    // SAFETY: cases come from the packer with matching block size, widths, offsets,
    // padding and float shift. measure supplies one destination per symbol.
    unsafe {
        match case.output {
            Output::U64 => measure(
                case,
                |u| u,
                |u| u,
                |s, o, l, d| unpack_block_4way_u64(s, o, raw, l, max, d),
            ),
            Output::I64 => measure(
                case,
                |u| (u ^ (1 << 63)) as i64,
                |v| v as u64,
                |s, o, l, d| unpack_block_4way_i64(s, o, raw, l, max, d),
            ),
            Output::F64 => measure(
                case,
                |u| ordered_quant_to_f64(u, tz, u64::MAX >> tz, 1 << (63 - tz)),
                f64::to_bits,
                |s, o, l, d| unpack_block_4way_f64(s, o, raw, l, max, tz, d),
            ),
        }
    }
}

struct Runner {
    profile: String,
    model: DecodeModel,
    search: Option<f64>,
    experiment: Option<layouts::Experiment>,
    tables: bool,
}

impl Runner {
    fn report(&mut self, name: &str, case: &Case, encode_ns: u128) {
        if self.tables {
            layouts::tables::report(self.experiment.as_mut().unwrap(), name, case);
            return;
        }
        let model = &self.model;
        let enc = &case.encoded;
        let m = LayoutMetrics::from_encoded(enc, case.block, case.output);
        let n = m.rows as f64;
        let raw = 16
            + 9 * enc.lowers.len()
            + enc.raw_lane_offsets.len()
            + enc.raw_bits.len().saturating_sub(16);
        assert_eq!(m.raw_bytes, enc.raw_bits.len().saturating_sub(16));
        assert_eq!(m.offset_bytes, enc.raw_lane_offsets.len());
        assert_eq!(m.bytes_without_ids(), raw);
        let coded = compress_bytes(
            &enc.bin_ids,
            ByteOptions::pha().with_block_size(DEFAULT_BLOCK_SIZE),
        )
        .unwrap();
        assert_eq!(decompress_bytes(&coded).unwrap(), enc.bin_ids);
        if let Some(exp) = &mut self.experiment {
            exp.report(name, case, coded.len());
            return;
        }
        let timing = time(case);
        let actual = timing.ns;
        let pred = model.predict_ns(&m);
        let output = match case.output {
            Output::U64 => "u64",
            Output::I64 => "i64",
            Output::F64 => "f64",
        };
        print!(
            "{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            output,
            m.rows,
            case.block,
            enc.tz,
            enc.max_ebits,
            m.active_bins,
            enc.pow2_table,
            m.bits(false) / n,
            m.bits(true) / n,
            8. * (raw + coded.len()) as f64 / n,
            pred,
            actual,
            (pred / actual - 1.).abs()
        );
        let [l1, l2, llc] = model.cache_bytes;
        print!(
            "\t{}\t{}\t{l1},{l2},{llc}\t{encode_ns}",
            self.profile,
            backend()
        );
        print!("\t{}\t{}", m.table_bytes, m.offset_bytes);
        for count in [timing.cycles, timing.instructions] {
            if let Some(value) = count {
                print!("\t{value}");
            } else {
                print!("\tNA");
            }
        }
        for x in model.features(&m) {
            print!("\t{x}");
        }
        println!();
    }

    fn compare(&mut self, name: &str, input: Input<'_>, pow2: bool) {
        let block = DEFAULT_BLOCK_SIZE;
        let start = Instant::now();
        let encoded = match input {
            Input::U64(v) if pow2 => encode_u64_pow2(v, block),
            Input::U64(v) => encode_u64_learned(v, block),
            Input::I64(v) => encode_i64_learned(v, block),
            Input::F64(v) => encode_f64_learned(v, block),
            Input::F32(_) => unreachable!(),
        };
        let elapsed = start.elapsed().as_nanos();
        let t = encoded.tz;
        let (ordered, output) = match input {
            Input::U64(v) => (v.to_vec(), Output::U64),
            Input::I64(v) => (
                v.iter().map(|&x| (x as u64) ^ (1 << 63)).collect(),
                Output::I64,
            ),
            Input::F64(v) => (
                v.iter()
                    .map(|&x| f64_to_ordered_quant(x, t, u64::MAX >> t, 1 << (63 - t)))
                    .collect(),
                Output::F64,
            ),
            Input::F32(_) => unreachable!(),
        };
        let mut case = Case {
            ordered,
            encoded,
            block,
            output,
        };
        self.report(name, &case, elapsed);
        if let Some(ns_per_byte) = self.search {
            let search = Search {
                model: self.model,
                decodes: 1.,
                ns_per_byte,
            };
            let start = Instant::now();
            case.encoded = search.encode(input, block);
            let elapsed = start.elapsed().as_nanos();
            assert_eq!(case.encoded.tz, t);
            self.report(&format!("search/{name}"), &case, elapsed);
        }
    }

    fn suite(&mut self, root: &std::path::Path) {
        if self.tables {
            layouts::tables::locality_pair(|name, vals| {
                self.compare(name, Input::U64(vals), false);
            });
        }
        self.compare(
            if self.tables {
                "synth/u64_skewed"
            } else {
                "synth/u64_skewed(pow2)"
            },
            Input::U64(&input::gen_u64_skewed()),
            !self.tables,
        );
        self.compare(
            if self.tables {
                "synth/u64_zipf"
            } else {
                "synth/u64_zipf(pow2)"
            },
            Input::U64(&input::gen_u64_zipf()),
            !self.tables,
        );
        self.compare(
            "synth/i64_clustered",
            Input::I64(&input::gen_i64_clustered()),
            false,
        );
        self.compare(
            "synth/f64_multimodal",
            Input::F64(&input::gen_f64_multimodal()),
            false,
        );
        self.compare(
            "synth/f64_decimal",
            Input::F64(&input::gen_f64_decimal()),
            false,
        );
        self.compare(
            "synth/f64_continuous",
            Input::F64(&input::gen_f64_continuous()),
            false,
        );
        for path in input::list_files_with_ext(&root.join("ints"), "u64") {
            let vals = input::load_u64_file(&path);
            if !vals.is_empty() {
                self.compare(
                    &format!("real/{}", path.file_stem().unwrap().to_string_lossy()),
                    Input::U64(&vals),
                    false,
                );
            }
        }
        for path in input::list_files_with_ext(&root.join("floats"), "f64") {
            let vals = input::load_f64_file(&path);
            if !vals.is_empty() {
                self.compare(
                    &format!("real/{}", path.file_stem().unwrap().to_string_lossy()),
                    Input::F64(&vals),
                    false,
                );
            }
        }
    }
}

// Match binned's compile-time and optional std dispatch. Selecting a model
// must never silently relabel native timings as measurements on that target.
fn backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        let runtime = cfg!(feature = "std");
        if cfg!(target_feature = "avx512f") || runtime && std::is_x86_feature_detected!("avx512f") {
            return "x86_v4";
        }
        if cfg!(all(target_feature = "avx2", target_feature = "bmi2"))
            || runtime
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("bmi2")
        {
            return "x86_v3";
        }
    }
    if cfg!(all(target_arch = "aarch64", target_feature = "neon")) {
        "neon"
    } else {
        "scalar"
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut seed = 42;
    let mut skip = 0;
    let mut count = 64;
    let mut data = None;
    let mut case_id = None;
    let mut single_bin = false;
    let mut kernels = false;
    let mut range = false;
    let mut search = None;
    let mut layouts = false;
    let mut tables = false;
    let mut exceptions = false;
    let mut rounds = None;
    let mut evict = None;
    let mut rates = None;
    let mut cache = None;
    let mut profile = match backend() {
        "neon" if cfg!(target_vendor = "apple") => "m3",
        "scalar" => "x86_v3",
        other => other,
    }
    .to_owned();
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        range |= matches!(flag.as_str(), "--seed" | "--skip" | "--count");
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--case" => case_id = Some(value()?.parse::<u64>()?),
            "--single-bin" => single_bin = true,
            "--kernels" => kernels = true,
            "--layouts" => layouts = true,
            "--tables" => tables = true,
            "--exceptions" => exceptions = true,
            "--rounds" => rounds = Some(value()?.parse::<usize>()?),
            "--evict-mib" => evict = Some(value()?.parse::<usize>()?),
            "--seed" => seed = value()?.parse()?,
            "--skip" => skip = value()?.parse()?,
            "--count" => count = value()?.parse()?,
            "--data" => data = Some(PathBuf::from(value()?)),
            "--profile" => profile = value()?,
            "--rates" => rates = Some(value()?),
            "--cache" => cache = Some(value()?),
            "--search" => search = Some(value()?.parse::<f64>()?),
            "--help" => {
                println!(
                    "cost [--seed N --skip N --count N | --case ID | --single-bin | --kernels | --data DIR [--search NS_PER_BYTE]]\n  [--layouts [--exceptions] | --tables --data DIR] [--rounds N] [--evict-mib N]\n  [--profile neon|m3|x86_v3|x86_v4] [--cache L1,L2,LLC] [--rates FILE]\n{} indexed cases, cache sizes in bytes",
                    grid::SPACE
                );
                return Ok(());
            }
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let sources = [
        range,
        single_bin,
        kernels,
        exceptions,
        data.is_some(),
        case_id.is_some(),
    ];
    if sources.into_iter().filter(|&selected| selected).count() > 1 {
        return Err(
            "choose a grid range, --single-bin, --kernels, --exceptions, --case or --data".into(),
        );
    }
    if tables && (layouts || data.is_none()) {
        return Err("--tables requires --data and cannot be combined with --layouts".into());
    }
    if !layouts && !tables && (exceptions || rounds.is_some() || evict.is_some()) {
        return Err(
            "use --layouts for --exceptions, or --layouts or --tables for timing options".into(),
        );
    }
    if (layouts || tables) && (search.is_some() || rates.is_some() || cache.is_some()) {
        return Err("layout and table experiments cannot use --search, --rates or --cache".into());
    }
    let mut model = match profile.as_str() {
        "neon" => DecodeModel::NEON,
        "m3" => DecodeModel::M3_MAX,
        "x86_v3" => DecodeModel::X86_V3,
        "x86_v4" => DecodeModel::X86_V4,
        _ => return Err("unknown profile".into()),
    };
    if let Some(path) = rates {
        model.ns = std::fs::read_to_string(path)?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<Vec<f64>, _>>()?
            .try_into()
            .map_err(|_| "wrong coefficient count")?;
        if model.ns.iter().any(|x| !x.is_finite() || *x < 0.) {
            return Err("invalid rates".into());
        }
    }
    if let Some(s) = cache {
        model.cache_bytes = s
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?
            .try_into()
            .map_err(|_| "expected L1,L2,LLC bytes")?;
        if !model.cache_bytes.is_sorted() {
            return Err("expected increasing cache sizes".into());
        }
    }
    if search.is_some_and(|x| data.is_none() || !x.is_finite() || x < 0.) {
        return Err("--search requires --data and a nonnegative finite byte price".into());
    }
    if backend() != profile && !(backend() == "neon" && profile == "m3") {
        eprintln!(
            "Using {profile} for prediction only. Timings use {}.",
            backend()
        );
    }
    let experiment = if layouts || tables {
        let rounds = rounds.unwrap_or(5);
        if rounds == 0 {
            return Err("--rounds must be positive".into());
        }
        let bytes = evict
            .unwrap_or_default()
            .checked_mul(1 << 20)
            .ok_or("eviction buffer too large")?;
        let mut eviction = Vec::new();
        eviction.try_reserve_exact(bytes)?;
        eviction.resize(bytes, 0);
        Some(layouts::Experiment { rounds, eviction })
    } else {
        None
    };
    let mut runner = Runner {
        profile,
        model,
        search,
        experiment,
        tables,
    };
    if tables {
        println!("{}", layouts::tables::HEADER);
    } else if layouts {
        println!("{}", layouts::HEADER);
    } else {
        println!(
            "input\toutput\trows\tblock\ttz\tmax_ebits\tactive_bins\tpow2\traw_bpv\tentropy_bpv\tpivco_bpv\tpredicted_ns\tactual_ns\tape\tprofile\tbackend\tcache\tencode_ns\ttable_bytes\toffset_bytes\tbinned_decode_cycles\tbinned_decode_instructions\t{}",
            TERMS.join("\t")
        );
    }
    if let Some(root) = data {
        if !root.is_dir() {
            return Err("missing data directory".into());
        }
        runner.suite(&root);
    } else if exceptions {
        layouts::exceptions(|name, case| runner.report(name, case, 0));
    } else if kernels {
        grid::kernels(|name, case| runner.report(name, case, 0));
    } else if single_bin {
        for id in grid::single_bin_cases() {
            runner.report(&format!("grid/{id}"), &grid::sample(id), 0);
        }
    } else if let Some(id) = case_id {
        if id >= grid::SPACE {
            return Err("case exceeds grid".into());
        }
        runner.report(&format!("grid/{id}"), &grid::sample(id), 0);
    } else {
        if skip > grid::SPACE || count > grid::SPACE - skip {
            return Err("range exceeds grid".into());
        }
        for p in skip..skip + count {
            let id = grid::index(seed, p);
            runner.report(&format!("grid/{id}"), &grid::sample(id), 0);
        }
    }
    Ok(())
}
