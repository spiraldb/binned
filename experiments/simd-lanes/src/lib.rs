//! Harness for L-lane binned remainder decoders (L = 4 or 8).
//!
//! Layout (same rules as binned format v1, generalised to L lanes): per block of `bs` rows,
//! complete groups of L rows go round lanes 0..L (row i -> lane i % L), the remaining
//! `blen % L` tail rows go to lane 0. Each lane is LSB-first, byte rounded, lanes are
//! contiguous; `offs` holds L byte offsets per block plus one end offset. 16 zero bytes of
//! slack follow the last lane (readers may NOT read more than 16 bytes past a row's byte).
#![allow(clippy::missing_safety_doc)]
pub mod kernels;

use binned::{POW2_EBITS, POW2_LOWERS, TableKind, encode_u64_learned, encode_u64_pow2};
use rand::{Rng, SeedableRng, rngs::StdRng};

pub const ROWS: usize = 1 << 20;
pub const BS: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    U16,
    U32,
    U64,
}

/// Bin table as decoders see it. Entries past `nbins` are zero.
#[repr(C, align(64))]
pub struct Tables {
    pub lo: [u64; 256],
    pub eb: [u8; 256],
    pub nbins: usize,
    pub max_ebits: u8,
    /// Implicit Pow2 table: lo[0]=0, lo[k]=1<<(k-1), eb[k]=max(k-1,0).
    pub pow2: bool,
}

pub struct Column {
    pub name: String,
    pub ty: Ty,
    pub q: Vec<u64>,
    pub ids: Vec<u8>,
    pub t: Box<Tables>,
}

pub struct Packed {
    pub lanes: usize,
    pub bs: usize,
    pub offs: Vec<u32>,
    pub bits: Vec<u8>,
}

/// One block handed to a kernel. `lane_offs` has `lanes + 1` entries (byte offsets into `bits`).
pub struct Block<'a> {
    pub ids: &'a [u8],
    pub lane_offs: &'a [u32],
    pub bits: &'a [u8],
    pub t: &'a Tables,
}

impl Packed {
    pub fn block<'a>(&'a self, c: &'a Column, b: usize) -> Block<'a> {
        let end = ((b + 1) * self.bs).min(c.ids.len());
        Block {
            ids: &c.ids[b * self.bs..end],
            lane_offs: &self.offs[b * self.lanes..b * self.lanes + self.lanes + 1],
            bits: &self.bits,
            t: &c.t,
        }
    }
    pub fn nblocks(&self, c: &Column) -> usize {
        c.ids.len().div_ceil(self.bs)
    }
    pub fn bytes(&self) -> usize {
        self.offs.len() * 4 + self.bits.len()
    }
}

pub fn column(name: &str, ty: Ty, q: Vec<u64>, pow2: bool) -> Column {
    let e = if pow2 {
        encode_u64_pow2(&q, BS)
    } else {
        encode_u64_learned(&q, BS)
    };
    let (lo, eb): (Vec<u64>, Vec<u8>) = match e.table {
        TableKind::Pow2 => (POW2_LOWERS.to_vec(), POW2_EBITS.to_vec()),
        TableKind::Explicit => (e.lowers.clone(), e.ebits.clone()),
    };
    let mut t = Box::new(Tables {
        lo: [0; 256],
        eb: [0; 256],
        nbins: lo.len(),
        max_ebits: e.max_ebits,
        pow2,
    });
    t.lo[..lo.len()].copy_from_slice(&lo);
    t.eb[..eb.len()].copy_from_slice(&eb);
    if pow2 {
        t.nbins = e.max_ebits as usize + 2;
    }
    Column {
        name: name.into(),
        ty,
        q,
        ids: e.bin_ids,
        t,
    }
}

pub fn pack(c: &Column, lanes: usize) -> Packed {
    let (lo, eb, bs) = (&c.t.lo, &c.t.eb, BS);
    let mut offs = Vec::new();
    let mut out: Vec<u8> = Vec::new();
    for (b, ids) in c.ids.chunks(bs).enumerate() {
        let q = &c.q[b * bs..b * bs + ids.len()];
        let full = ids.len() / lanes * lanes;
        let lane_of = |i: usize| if i < full { i % lanes } else { 0 };
        let mut bits = vec![0usize; lanes];
        for (i, &id) in ids.iter().enumerate() {
            bits[lane_of(i)] += eb[id as usize] as usize;
        }
        let mut cur = vec![0usize; lanes];
        let mut base = out.len();
        for l in 0..lanes {
            offs.push(base as u32);
            cur[l] = base * 8;
            base += bits[l].div_ceil(8);
        }
        out.resize(base + 16, 0);
        for (i, (&id, &v)) in ids.iter().zip(q).enumerate() {
            let l = lane_of(i);
            let rem = (v - lo[id as usize]) as u128;
            let at = cur[l] >> 3;
            let mut w = u128::from_le_bytes(out[at..at + 16].try_into().unwrap());
            w |= rem << (cur[l] & 7);
            out[at..at + 16].copy_from_slice(&w.to_le_bytes());
            cur[l] += eb[id as usize] as usize;
        }
        out.truncate(base);
    }
    offs.push(out.len() as u32);
    out.extend_from_slice(&[0; 16]);
    Packed {
        lanes,
        bs,
        offs,
        bits: out,
    }
}

pub fn datasets() -> Vec<Column> {
    let mut r = StdRng::seed_from_u64(7);
    let n = ROWS;
    let mut v = Vec::new();
    // Cluster helper: k centres, values centre + uniform(0..spread).
    let clusters = |r: &mut StdRng, max: u64, k: usize, spread: u64| -> Vec<u64> {
        let centres: Vec<u64> = (0..k).map(|_| r.random_range(0..max - spread)).collect();
        (0..n)
            .map(|_| centres[r.random_range(0..k)] + r.random_range(0..spread))
            .collect()
    };
    let skew = |r: &mut StdRng, max: u64| -> Vec<u64> {
        (0..n)
            .map(|_| {
                let e = r.random_range(0..64 - max.leading_zeros());
                r.random_range(0..(1u64 << e).max(1)).min(max)
            })
            .collect()
    };
    for (ty, max, tn) in [
        (Ty::U16, u16::MAX as u64, "u16"),
        (Ty::U32, u32::MAX as u64, "u32"),
        (Ty::U64, u64::MAX >> 8, "u64"),
    ] {
        v.push(column(
            &format!("{tn} pow2 skewed"),
            ty,
            skew(&mut r, max),
            true,
        ));
        v.push(column(
            &format!("{tn} explicit 4 clusters"),
            ty,
            clusters(&mut r, max, 4, 1 << (max.ilog2() / 3)),
            false,
        ));
        v.push(column(
            &format!("{tn} explicit 40 clusters"),
            ty,
            clusters(&mut r, max, 40, 1 << (max.ilog2() / 4)),
            false,
        ));
        let full: Vec<u64> = (0..n).map(|_| r.random_range(0..=max)).collect();
        v.push(column(&format!("{tn} explicit uniform"), ty, full, false));
    }
    // Widths above 57 bits exercise the 16-byte load path.
    let wide: Vec<u64> = (0..n).map(|_| r.random::<u64>()).collect();
    v.push(column("u64 explicit uniform 64-bit", Ty::U64, wide, false));
    v
}
