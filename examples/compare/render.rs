// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

use crate::ColumnResult;
use crate::Metrics;

fn geomean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let sum_ln: f64 = vals.iter().map(|&v| v.max(1e-9).ln()).sum();
    (sum_ln / vals.len() as f64).exp()
}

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

pub(super) fn print_suite(title: &str, codecs: &[&str], results: &[ColumnResult], tsv: bool) {
    assert!(results.iter().all(|row| row.metrics.len() == codecs.len()));
    if tsv {
        for row in results {
            for (codec, m) in codecs.iter().zip(&row.metrics) {
                println!(
                    "{title}\t{}\t{codec}\t{}\t{}\t{}",
                    row.name, m.bpv, m.enc_gbs, m.dec_gbs
                );
            }
        }
        return;
    }

    println!("## {title} Columns (262,144 rows)");
    print_metric_table(
        "Size (bits/value, lower is better)",
        codecs,
        results,
        |m| m.bpv,
        2,
    );
    print_metric_table(
        "Encode (GB/s, higher is better)",
        codecs,
        results,
        |m| m.enc_gbs,
        2,
    );
    print_metric_table(
        "Decode (GB/s, higher is better)",
        codecs,
        results,
        |m| m.dec_gbs,
        2,
    );
}
