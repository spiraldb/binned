//! cargo run --release --bin bench -- [filter-substring] [--quick]
//! Exits non-zero if any kernel decodes a wrong value.
//! Verifies every kernel on every dataset of its type, then times it (min of N, ns/row).
use simd_lanes::kernels::{self, Kernel, Out};
use simd_lanes::*;
use std::hint::black_box;
use std::time::Instant;

fn run<T: Out>(
    c: &Column,
    packed: &[Packed],
    ks: &[Kernel<T>],
    filter: &str,
    reps: usize,
) -> usize {
    let mut bad = 0;
    let mut dst = vec![T::default(); c.ids.len()];
    let expect: Vec<T> = c.q.iter().map(|&v| T::from_u64(v)).collect();
    for k in ks {
        if !filter.is_empty() && !k.name.contains(filter) && !c.name.contains(filter) {
            continue;
        }
        if !(k.available)() || !(k.supports)(&c.t) {
            continue;
        }
        let p = packed.iter().find(|p| p.lanes == k.lanes).unwrap();
        let go = |dst: &mut [T]| {
            for b in 0..p.nblocks(c) {
                let blk = p.block(c, b);
                let n = blk.ids.len();
                unsafe { (k.f)(&blk, &mut dst[b * BS..b * BS + n]) };
            }
        };
        dst.fill(T::default());
        go(&mut dst);
        if let Some(i) = (0..dst.len()).find(|&i| dst[i] != expect[i]) {
            println!(
                "| {} | {} | {} lanes | MISMATCH at row {i}: got {:?} want {:?} |",
                c.name, k.name, k.lanes, dst[i], expect[i]
            );
            bad += 1;
            continue;
        }
        for _ in 0..3 {
            go(black_box(&mut dst));
        }
        let mut best = f64::MAX;
        for _ in 0..reps {
            let t = Instant::now();
            go(black_box(&mut dst));
            best = best.min(t.elapsed().as_secs_f64());
        }
        let ns = best * 1e9 / c.ids.len() as f64;
        let gbs = (c.ids.len() * size_of::<T>()) as f64 / best / 1e9;
        println!(
            "| {} | {} | {} | {:.3} | {:.1} |",
            c.name, k.name, k.lanes, ns, gbs
        );
    }
    bad
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let quick = args.iter().any(|a| a == "--quick");
    let filter = args
        .iter()
        .find(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_default();
    let reps = if quick { 7 } else { 31 };
    let cols = datasets();
    println!("| column | kernel | lanes | ns/row | GB/s out |");
    println!("|---|---|---|---|---|");
    let mut bad = 0;
    for c in &cols {
        let packed = [pack(c, 4), pack(c, 8)];
        eprintln!(
            "{}: bins {} max_ebits {} | 4-lane {} B, 8-lane {} B",
            c.name,
            c.t.nbins,
            c.t.max_ebits,
            packed[0].bytes(),
            packed[1].bytes()
        );
        match c.ty {
            Ty::U16 => bad += run::<u16>(c, &packed, &kernels::u16_kernels(), &filter, reps),
            Ty::U32 => bad += run::<u32>(c, &packed, &kernels::u32_kernels(), &filter, reps),
            Ty::U64 => bad += run::<u64>(c, &packed, &kernels::u64_kernels(), &filter, reps),
        }
    }
    if bad > 0 {
        eprintln!("{bad} kernel/dataset pairs decoded wrong values");
        std::process::exit(1);
    }
}
