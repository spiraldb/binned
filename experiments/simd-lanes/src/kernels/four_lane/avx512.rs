#![allow(unsafe_op_in_unsafe_fn)]
//! AVX-512 (F/BW/VBMI/VBMI2) 4-lane decoders.
use super::common::tail;
use crate::Block;
use core::arch::x86_64::*;

/// Byte table of up to 256 entries, looked up 64 rows at a time.
#[derive(Clone, Copy)]
pub struct BTab([__m512i; 4]);

impl BTab {
    #[inline(always)]
    pub unsafe fn new(p: *const u8) -> Self {
        BTab([
            _mm512_loadu_si512(p.cast()),
            _mm512_loadu_si512(p.add(64).cast()),
            _mm512_loadu_si512(p.add(128).cast()),
            _mm512_loadu_si512(p.add(192).cast()),
        ])
    }
    /// `TC`: 0 = <= 64 entries, 1 = <= 128, 2 = <= 256, 3 = pow2 (computed).
    #[inline(always)]
    pub unsafe fn get<const TC: u8>(&self, idx: __m512i) -> __m512i {
        match TC {
            0 => _mm512_permutexvar_epi8(idx, self.0[0]),
            1 => _mm512_permutex2var_epi8(self.0[0], idx, self.0[1]),
            // pow2 tables: eb[k] = k - 1 (eb[0] = 0)
            3 => _mm512_subs_epu8(idx, _mm512_set1_epi8(1)),
            _ => {
                let a = _mm512_permutex2var_epi8(self.0[0], idx, self.0[1]);
                let b = _mm512_permutex2var_epi8(self.0[2], idx, self.0[3]);
                _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), a, b)
            }
        }
    }
}

/// Opaque identity: stops LLVM from fusing shuffles across this point (e.g. vpermt2q + vpermb
/// into a slower vpermt2b).
#[inline]
#[target_feature(enable = "avx512f")]
pub fn opaque(mut x: __m512i) -> __m512i {
    unsafe {
        core::arch::asm!("/* {0} */", inout(zmm_reg) x, options(pure, nomem, nostack, preserves_flags))
    };
    x
}

#[inline(always)]
pub fn tclass(nbins: usize) -> u8 {
    if nbins <= 64 {
        0
    } else if nbins <= 128 {
        1
    } else {
        2
    }
}

#[repr(C, align(64))]
struct A64<const N: usize>([u8; N]);

/// Byte permutation as a vector constant.
macro_rules! bperm {
    (|$k:ident: usize| $f:expr) => {{
        let mut a = [0u8; 64];
        let mut $k = 0;
        while $k < 64 {
            a[$k] = $f as u8;
            $k += 1;
        }
        A64(a)
    }};
}
macro_rules! wperm {
    (|$k:ident: usize| $f:expr) => {{
        let mut a = [0u8; 64];
        let mut $k = 0;
        while $k < 32 {
            let v = $f as u16;
            a[2 * $k] = v as u8;
            a[2 * $k + 1] = (v >> 8) as u8;
            $k += 1;
        }
        A64(a)
    }};
}

#[inline(always)]
unsafe fn ld(a: &A64<64>) -> __m512i {
    _mm512_load_si512(a.0.as_ptr().cast())
}

// ids -> lane-major: byte 16l + j = row 4j + l.
static P_T: A64<64> = bperm!(|k: usize| 4 * (k % 16) + k / 16);
// ids -> order such that unpacklo/hi_epi8 of two looked-up planes gives row-ordered words.
static P_LO16: A64<64> = bperm!(|k: usize| {
    let q = k / 16;
    let i = k % 16;
    if i < 8 { 8 * q + i } else { 32 + 8 * q + i - 8 }
});
// in-lane: zero qword 0, broadcast word 3 into qword 1 (prefix carry).
static BC3: A64<64> = bperm!(|k: usize| {
    let i = k % 16;
    if i < 8 { 0x80 } else { 6 + (i & 1) }
});
// in-lane: broadcast word 7.
static BC7: A64<64> = bperm!(|k: usize| 14 + (k & 1));
// words: lane-major (lane l = words 8l..8l+7) -> row order.
static P_RO16: A64<64> = wperm!(|k: usize| 8 * (k % 4) + k / 4);
// byte index offset of lane l's 32-byte window inside the (A, B) table pair, per row word.
static LANEOFF16: A64<64> = wperm!(|k: usize| 0x0100 + 0x0101 * 32 * (k % 4));
// multishift control: both bytes of word p <- bits 16p+3.. of the qword (= r >> 3).
static MS_B16: A64<64> = bperm!(|k: usize| 16 * ((k % 8) / 2) + 3);

#[repr(C, align(64))]
struct Scratch([u16; 64]);

/// u16 output, widths <= 16. 64 rows per iteration (2 x 32-row word groups).
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
pub unsafe fn decode_u16(b: &Block<'_>, dst: &mut [u16]) {
    match tclass(b.t.nbins) {
        0 => decode_u16_t::<0>(b, dst),
        1 => decode_u16_t::<1>(b, dst),
        _ => decode_u16_t::<2>(b, dst),
    }
}

#[inline(always)]
unsafe fn pfx8w(g: __m512i, bc3: __m512i) -> __m512i {
    // Inclusive prefix of 8 words inside each 128-bit lane.
    let x = _mm512_add_epi16(g, _mm512_slli_epi64::<16>(g));
    let x = _mm512_add_epi16(x, _mm512_slli_epi64::<32>(x));
    _mm512_add_epi16(x, _mm512_shuffle_epi8(x, bc3))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
unsafe fn decode_u16_t<const TC: u8>(b: &Block<'_>, dst: &mut [u16]) {
    let t = b.t;
    let n = b.ids.len();
    let ids = b.ids.as_ptr();
    let bits = b.bits.as_ptr();
    let blen = b.bits.len();
    let out = dst.as_mut_ptr();
    let mut cur: [usize; 4] = core::array::from_fn(|l| b.lane_offs[l] as usize * 8);

    let ebt = BTab::new(t.eb.as_ptr());
    let mut lo0 = A64::<256>([0; 256]);
    let mut lo1 = A64::<256>([0; 256]);
    for k in 0..t.nbins.min(256) {
        let v = t.lo[k];
        lo0.0[k] = v as u8;
        lo1.0[k] = (v >> 8) as u8;
    }
    let lt0 = BTab::new(lo0.0.as_ptr());
    let lt1 = BTab::new(lo1.0.as_ptr());

    let p_t = ld(&P_T);
    let p_lo = ld(&P_LO16);
    let bc3 = ld(&BC3);
    let bc7 = ld(&BC7);
    let p_ro = ld(&P_RO16);
    let laneoff = ld(&LANEOFF16);
    let zero = _mm512_setzero_si512();
    let seven = _mm512_set1_epi16(7);
    let ones = _mm512_set1_epi16(-1);
    let c0202 = _mm512_set1_epi16(0x0202);
    let ms_b = ld(&MS_B16);
    let mut cv = _mm512_set_epi64(
        (cur[3] & 7) as i64 * 0x0001_0001_0001_0001,
        (cur[3] & 7) as i64 * 0x0001_0001_0001_0001,
        (cur[2] & 7) as i64 * 0x0001_0001_0001_0001,
        (cur[2] & 7) as i64 * 0x0001_0001_0001_0001,
        (cur[1] & 7) as i64 * 0x0001_0001_0001_0001,
        (cur[1] & 7) as i64 * 0x0001_0001_0001_0001,
        (cur[0] & 7) as i64 * 0x0001_0001_0001_0001,
        (cur[0] & 7) as i64 * 0x0001_0001_0001_0001,
    );
    let mut sc = Scratch([0; 64]);
    let scp = sc.0.as_mut_ptr();

    let mut i = 0;
    while i + 64 <= n && (cur[3] >> 3) + 64 <= blen {
        let id = _mm512_loadu_si512(ids.add(i).cast());
        let it = _mm512_permutexvar_epi8(p_t, id);
        let wt = ebt.get::<TC>(it);
        let g0 = _mm512_unpacklo_epi8(wt, zero);
        let g1 = _mm512_unpackhi_epi8(wt, zero);
        let i0 = pfx8w(g0, bc3);
        let i1 = pfx8w(g1, bc3);
        _mm512_store_si512(scp.cast(), i0);
        _mm512_store_si512(scp.add(32).cast(), i1);
        let e0 = _mm512_sub_epi16(i0, g0);
        let e1 = _mm512_sub_epi16(i1, g1);
        let r0 = _mm512_add_epi16(cv, e0);
        let cva = _mm512_and_si512(_mm512_add_epi16(cv, _mm512_shuffle_epi8(i0, bc7)), seven);
        let r1 = _mm512_add_epi16(cva, e1);
        cv = _mm512_and_si512(_mm512_add_epi16(cva, _mm512_shuffle_epi8(i1, bc7)), seven);
        let x0 = _mm512_add_epi16(r0, _mm512_slli_epi16::<11>(g0));
        let x1 = _mm512_add_epi16(r1, _mm512_slli_epi16::<11>(g1));

        // lower bounds, row order
        let il = _mm512_permutexvar_epi8(p_lo, id);
        let ll = lt0.get::<TC>(il);
        let lh = lt1.get::<TC>(il);
        let lo_a = _mm512_unpacklo_epi8(ll, lh);
        let lo_b = _mm512_unpackhi_epi8(ll, lh);

        // scalar cursors
        let mut a = [0usize; 4];
        let mut bb = [0usize; 4];
        for l in 0..4 {
            a[l] = cur[l] >> 3;
            cur[l] += *scp.add(8 * l + 7) as usize;
            bb[l] = cur[l] >> 3;
            cur[l] += *scp.add(32 + 8 * l + 7) as usize;
        }
        for (g, (x, lo, base)) in [(x0, lo_a, a), (x1, lo_b, bb)].into_iter().enumerate() {
            let ta = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(bits.add(base[0]).cast())),
                _mm256_loadu_si256(bits.add(base[1]).cast()),
            );
            let tb = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(bits.add(base[2]).cast())),
                _mm256_loadu_si256(bits.add(base[3]).cast()),
            );
            let y = _mm512_permutexvar_epi16(p_ro, x);
            let ilo = _mm512_add_epi16(_mm512_multishift_epi64_epi8(ms_b, y), laneoff);
            let ihi = _mm512_add_epi16(ilo, c0202);
            let wlo = _mm512_permutex2var_epi8(ta, ilo, tb);
            let whi = _mm512_permutex2var_epi8(ta, ihi, tb);
            let f = _mm512_shrdv_epi16(wlo, whi, _mm512_and_si512(y, seven));
            let m = _mm512_sllv_epi16(ones, _mm512_srli_epi16::<11>(y));
            let v = _mm512_add_epi16(_mm512_andnot_si512(m, f), lo);
            _mm512_storeu_si512(out.add(i + 32 * g).cast(), v);
        }
        i += 64;
    }
    tail::<u16>(b.ids, i, &mut cur, bits, t, out);
}

// ---------------------------------------------------------------------------------------------
// v2: byte-domain prefix sums, one vpermi2b builds (r, w) words in row order, cursor vector.

// y words for group g: low byte = R[16l + j], high byte = W8[16l + j] (table 2 => +64),
// row k of the group: l = k % 4, j = k / 4 + 8g.
static IDX_Y0: A64<64> = wperm!(|k: usize| {
    let v = 16 * (k % 4) + k / 4;
    v | ((v + 64) << 8)
});
static IDX_Y1: A64<64> = wperm!(|k: usize| {
    let v = 16 * (k % 4) + k / 4 + 8;
    v | ((v + 64) << 8)
});
// broadcast byte 0 of each qword to its 8 bytes (in-lane pshufb control).
static BCQ0: A64<64> = bperm!(|k: usize| (k % 16) / 8 * 8);

#[repr(C, align(64))]
struct Q8([u64; 8]);

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
pub unsafe fn decode_u16_v2(b: &Block<'_>, dst: &mut [u16]) {
    match tclass(b.t.nbins) {
        0 => decode_u16_v2_t::<0>(b, dst),
        1 => decode_u16_v2_t::<1>(b, dst),
        _ => decode_u16_v2_t::<2>(b, dst),
    }
}

/// Splits the low two bytes of up to 256 lowers into two byte tables.
#[inline(always)]
unsafe fn lo_planes16(t: &crate::Tables) -> (BTab, BTab) {
    let mut lo0 = A64::<256>([0; 256]);
    let mut lo1 = A64::<256>([0; 256]);
    for k in 0..t.nbins.min(256) {
        let v = t.lo[k];
        lo0.0[k] = v as u8;
        lo1.0[k] = (v >> 8) as u8;
    }
    (BTab::new(lo0.0.as_ptr()), BTab::new(lo1.0.as_ptr()))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
unsafe fn decode_u16_v2_t<const TC: u8>(b: &Block<'_>, dst: &mut [u16]) {
    let t = b.t;
    let n = b.ids.len();
    let ids = b.ids.as_ptr();
    let bits = b.bits.as_ptr();
    let blen = b.bits.len();
    let out = dst.as_mut_ptr();
    let mut cur: [usize; 4] = core::array::from_fn(|l| b.lane_offs[l] as usize * 8);

    let ebt = BTab::new(t.eb.as_ptr());
    let (lt0, lt1) = lo_planes16(t);

    let p_t = ld(&P_T);
    let p_lo = ld(&P_LO16);
    let idx_y0 = ld(&IDX_Y0);
    let idx_y1 = ld(&IDX_Y1);
    let bcq0 = ld(&BCQ0);
    let laneoff = ld(&LANEOFF16);
    let ms_b = ld(&MS_B16);
    let zero = _mm512_setzero_si512();
    let seven_b = _mm512_set1_epi8(7);
    let seven = _mm512_set1_epi16(7);
    let ones = _mm512_set1_epi16(-1);
    let c0202 = _mm512_set1_epi16(0x0202);
    let mut v = _mm512_set_epi64(
        cur[3] as i64,
        cur[3] as i64,
        cur[2] as i64,
        cur[2] as i64,
        cur[1] as i64,
        cur[1] as i64,
        cur[0] as i64,
        cur[0] as i64,
    );
    let mut st = Q8([0; 8]);
    let stp = st.0.as_mut_ptr();

    let mut i = 0;
    let mut lim3 = cur[3] >> 3;
    while i + 64 <= n && lim3 + 48 <= blen {
        let id = _mm512_loadu_si512(ids.add(i).cast());
        let it = _mm512_permutexvar_epi8(p_t, id);
        let w = ebt.get::<TC>(it);
        // inclusive prefix inside each qword (8 rows of a lane), relative to the group start
        let x = _mm512_add_epi8(w, _mm512_slli_epi64::<8>(w));
        let x = _mm512_add_epi8(x, _mm512_slli_epi64::<16>(x));
        let x = _mm512_add_epi8(x, _mm512_slli_epi64::<32>(x));
        let tq = _mm512_srli_epi64::<56>(x); // [T0_l, T1_l] per lane
        let cz = _mm512_add_epi64(v, _mm512_unpacklo_epi64(zero, tq)); // group starts
        v = _mm512_add_epi64(v, _mm512_add_epi64(tq, _mm512_shuffle_epi32::<0x4E>(tq)));
        let az = _mm512_srli_epi64::<3>(cz);
        // two ymm stores: a zmm store does not forward to loads from its upper half
        _mm256_store_si256(stp.cast(), _mm512_castsi512_si256(az));
        _mm256_store_si256(stp.add(4).cast(), _mm512_extracti64x4_epi64::<1>(az));
        let cvb = _mm512_and_si512(_mm512_shuffle_epi8(cz, bcq0), seven_b);
        let r = _mm512_add_epi8(cvb, _mm512_sub_epi8(x, w));
        let w8 = _mm512_slli_epi16::<3>(w);

        let il = _mm512_permutexvar_epi8(p_lo, id);
        let ll = lt0.get::<TC>(il);
        let lh = lt1.get::<TC>(il);
        let lo_a = _mm512_unpacklo_epi8(ll, lh);
        let lo_b = _mm512_unpackhi_epi8(ll, lh);

        let a: [usize; 8] = core::array::from_fn(|k| core::ptr::read_volatile(stp.add(k)) as usize);
        lim3 = a[7] + 16;
        for (g, (idx, lo)) in [(idx_y0, lo_a), (idx_y1, lo_b)].into_iter().enumerate() {
            let ta = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(bits.add(a[g]).cast())),
                _mm256_loadu_si256(bits.add(a[2 + g]).cast()),
            );
            let tb = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(bits.add(a[4 + g]).cast())),
                _mm256_loadu_si256(bits.add(a[6 + g]).cast()),
            );
            let y = _mm512_permutex2var_epi8(r, idx, w8);
            let ilo = _mm512_add_epi16(_mm512_multishift_epi64_epi8(ms_b, y), laneoff);
            let ihi = _mm512_add_epi16(ilo, c0202);
            let wlo = _mm512_permutex2var_epi8(ta, ilo, tb);
            let whi = _mm512_permutex2var_epi8(ta, ihi, tb);
            let f = _mm512_shrdv_epi16(wlo, whi, _mm512_and_si512(y, seven));
            let m = _mm512_sllv_epi16(ones, _mm512_srli_epi16::<11>(y));
            let o = _mm512_add_epi16(_mm512_andnot_si512(m, f), lo);
            _mm512_storeu_si512(out.add(i + 32 * g).cast(), o);
        }
        i += 64;
    }
    _mm512_store_si512(stp.cast(), v);
    for l in 0..4 {
        cur[l] = st.0[2 * l] as usize;
    }
    tail::<u16>(b.ids, i, &mut cur, bits, t, out);
}

// ---------------------------------------------------------------------------------------------
// u64: 64-row chunks = 4 steps of 16 rows (4 rows per lane share one 32-byte window per lane).
// Per output zmm (8 rows): y = [r, lane, w, flag/id..] qwords, two vpermt2q fetch the qwords
// around bit r of the lane window, vpshrdvq aligns, mask by w, add the lower bound.

macro_rules! dperm {
    (|$k:ident: usize| $f:expr) => {{
        let mut a = [0u8; 64];
        let mut $k = 0;
        while $k < 16 {
            let v = $f as u32;
            let b = v.to_le_bytes();
            a[4 * $k] = b[0];
            a[4 * $k + 1] = b[1];
            a[4 * $k + 2] = b[2];
            a[4 * $k + 3] = b[3];
            $k += 1;
        }
        A64(a)
    }};
}
macro_rules! qperm {
    (|$k:ident: usize| $f:expr) => {{
        let mut a = [0u8; 64];
        let mut $k = 0;
        while $k < 8 {
            let v = $f as u64;
            let b = v.to_le_bytes();
            let mut i = 0;
            while i < 8 {
                a[8 * $k + i] = b[i];
                i += 1;
            }
            $k += 1;
        }
        A64(a)
    }};
}

// dword (l, s) <- low dword of CzA qword (2l + s) for s < 2, else CzB qword (2l + s - 2).
static P_CB: A64<64> = dperm!(|k: usize| {
    let l = k / 4;
    let s = k % 4;
    if s < 2 {
        4 * l + 2 * s
    } else {
        16 + 4 * l + 2 * (s - 2)
    }
});
// broadcast byte 0 of each dword.
static BCD0: A64<64> = bperm!(|k: usize| k / 4 * 4 % 16);
// RW_t: qwords [R(l, t) for l in 0..4, W(l, t) for l in 0..4]; R(l,t) = qword 2l + t.
static P_RW0: A64<64> = qperm!(|k: usize| if k < 4 { 2 * k } else { 8 + 2 * (k - 4) });
static P_RW1: A64<64> = qperm!(|k: usize| if k < 4 {
    2 * k + 1
} else {
    8 + 2 * (k - 4) + 1
});
// y for output (u, h) inside RW_t: qword k (lane l = k % 4, row j' = 4u + 2h + k / 4):
// byte 0 <- R byte 8l + j', byte 2 <- W byte 32 + 8l + j', byte 3 <- id byte (from RW? no: zero).
macro_rules! yperm {
    ($u:expr, $h:expr) => {
        qperm!(|k: usize| {
            let l = k % 4;
            let j = 4 * $u + 2 * $h + k / 4;
            (8 * l + j) as u64 | ((32 + 8 * l + j) as u64) << 16
        })
    };
}
static P_Y00: A64<64> = yperm!(0, 0);
static P_Y01: A64<64> = yperm!(0, 1);
static P_Y10: A64<64> = yperm!(1, 0);
static P_Y11: A64<64> = yperm!(1, 1);
static LANEQ: A64<64> = qperm!(|k: usize| ((k % 4) as u64) << 8);

#[inline(always)]
pub fn lomode64(t: &crate::Tables) -> u8 {
    if t.pow2 {
        2
    } else if t.nbins <= 16 {
        0
    } else if t.nbins <= 32 {
        3
    } else {
        1
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
pub unsafe fn decode_u64(b: &Block<'_>, dst: &mut [u64]) {
    decode_u64_pf::<0>(b, dst)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
pub unsafe fn decode_u64_pf<const PF: usize>(b: &Block<'_>, dst: &mut [u64]) {
    if b.t.max_ebits > 57 {
        return super::common::scalar4::<u64, true>(
            b.ids,
            b.lane_offs,
            b.bits.as_ptr(),
            b.t,
            dst.as_mut_ptr(),
        );
    }
    match (tclass(b.t.nbins), lomode64(b.t)) {
        (0, 0) => decode_u64_t::<0, 0, PF>(b, dst),
        (_, 2) => decode_u64_t::<3, 2, PF>(b, dst),
        (0, _) => decode_u64_t::<0, 3, PF>(b, dst),
        (1, 3) => decode_u64_t::<1, 3, PF>(b, dst),
        (1, _) => decode_u64_t::<1, 1, PF>(b, dst),
        _ => decode_u64_t::<2, 1, PF>(b, dst),
    }
}

/// `LM`: lower-bound mode, 0 = vpermt2q (<= 16 bins), 1 = gather.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
unsafe fn decode_u64_t<const TC: u8, const LM: u8, const PF: usize>(
    b: &Block<'_>,
    dst: &mut [u64],
) {
    let t = b.t;
    let n = b.ids.len();
    let ids = b.ids.as_ptr();
    let bits = b.bits.as_ptr();
    let blen = b.bits.len();
    let out = dst.as_mut_ptr();
    let mut cur: [usize; 4] = core::array::from_fn(|l| b.lane_offs[l] as usize * 8);

    let ebt = BTab::new(t.eb.as_ptr());
    let lot0 = _mm512_loadu_si512(t.lo.as_ptr().cast());
    let lot1 = _mm512_loadu_si512(t.lo.as_ptr().add(8).cast());
    let lot2 = _mm512_loadu_si512(t.lo.as_ptr().add(16).cast());
    let lot3 = _mm512_loadu_si512(t.lo.as_ptr().add(24).cast());
    let c16 = _mm512_set1_epi64(16);
    let lop = t.lo.as_ptr();

    let pro = Pro4::new();
    let p_rw = [ld(&P_RW0), ld(&P_RW1)];
    let p_y = [[ld(&P_Y00), ld(&P_Y01)], [ld(&P_Y10), ld(&P_Y11)]];
    let laneq = ld(&LANEQ);
    let m0505 = _mm512_set1_epi64(0x00ff_00ff);
    let ones = _mm512_set1_epi64(-1);
    let one = _mm512_set1_epi64(1);
    let mut v = _mm512_set_epi64(
        cur[3] as i64,
        cur[3] as i64,
        cur[2] as i64,
        cur[2] as i64,
        cur[1] as i64,
        cur[1] as i64,
        cur[0] as i64,
        cur[0] as i64,
    );
    let mut sb = [Q8([0; 8]), Q8([0; 8]), Q8([0; 8]), Q8([0; 8])];
    let sbp = sb.as_mut_ptr();
    let bufs = |k: usize| -> (*mut u64, *mut u64) {
        unsafe {
            (
                (*sbp.add(2 * (k & 1))).0.as_mut_ptr(),
                (*sbp.add(2 * (k & 1) + 1)).0.as_mut_ptr(),
            )
        }
    };

    let mut i = 0;
    let mut vdone = v;
    let (mut w, mut r) = (_mm512_setzero_si512(), _mm512_setzero_si512());
    if n >= 64 {
        let (stp, stp2) = bufs(0);
        (_, w, r) = pro.run::<TC>(_mm512_loadu_si512(ids.cast()), &ebt, &mut v, stp, stp2);
    }
    while i + 64 <= n {
        let (stp, stp2) = bufs(i / 64);
        if addr4(stp, stp2, 3, 3) + 32 > blen {
            break;
        }
        let (cw, cr) = (w, r);
        let vnext = v;
        if i + 128 <= n {
            let (np, np2) = bufs(i / 64 + 1);
            (_, w, r) = pro.run::<TC>(
                _mm512_loadu_si512(ids.add(i + 64).cast()),
                &ebt,
                &mut v,
                np,
                np2,
            );
        }
        let (w, r) = (cw, cr);
        if PF > 0 {
            for l in 0..4 {
                _mm_prefetch::<_MM_HINT_T0>(bits.add(addr4(stp, stp2, l, 0) + PF).cast());
            }
        }
        for tt in 0..2 {
            let rw = opaque(_mm512_permutex2var_epi64(r, p_rw[tt], w));
            for u in 0..2 {
                let s = 2 * tt + u;
                let (ta, tb) = tables4(bits, stp, stp2, s);
                for h in 0..2 {
                    // (A & B) | C: keep bytes 0 (r) and 2 (w), add the lane bits
                    let y = _mm512_ternarylogic_epi64::<0xEA>(
                        opaque(_mm512_permutexvar_epi8(p_y[u][h], rw)),
                        m0505,
                        laneq,
                    );
                    let ilo = _mm512_srli_epi64::<6>(y);
                    let ihi = _mm512_add_epi64(ilo, one);
                    let qlo = _mm512_permutex2var_epi64(ta, ilo, tb);
                    let qhi = _mm512_permutex2var_epi64(ta, ihi, tb);
                    let f = _mm512_shrdv_epi64(qlo, qhi, y);
                    let m = _mm512_sllv_epi64(ones, _mm512_srli_epi64::<16>(y));
                    let idv = _mm512_cvtepu8_epi64(_mm_loadu_si64(ids.add(i + 16 * s + 8 * h)));
                    let lo = match LM {
                        0 => _mm512_permutex2var_epi64(lot0, idv, lot1),
                        2 => _mm512_sllv_epi64(one, _mm512_sub_epi64(idv, one)),
                        3 => {
                            let l0 = _mm512_permutex2var_epi64(lot0, idv, lot1);
                            let l1 = _mm512_permutex2var_epi64(lot2, idv, lot3);
                            _mm512_mask_blend_epi64(_mm512_test_epi64_mask(idv, c16), l0, l1)
                        }
                        _ => _mm512_i64gather_epi64::<8>(idv, lop.cast()),
                    };
                    let o = _mm512_add_epi64(_mm512_andnot_si512(m, f), lo);
                    _mm512_storeu_si512(out.add(i + 16 * s + 8 * h).cast(), o);
                }
            }
        }
        vdone = vnext;
        i += 64;
    }
    let mut fin = Q8([0; 8]);
    _mm512_store_si512(fin.0.as_mut_ptr().cast(), vdone);
    for l in 0..4 {
        cur[l] = fin.0[2 * l] as usize;
    }
    tail::<u64>(b.ids, i, &mut cur, bits, t, out);
}

// ---------------------------------------------------------------------------------------------
// Shared prologue for 64-row chunks split into 4 steps of 16 rows (4 rows per lane per step).
// Returns (lane-major ids, widths, r) and stores the 16 window byte addresses: step s, lane l
// at st[2l + s] (s < 2) / st2[2l + s - 2]. Widths must be <= 57 (group sums fit a byte).
struct Pro4 {
    p_t: __m512i,
    p_cb: __m512i,
    bcd0: __m512i,
    zero: __m512i,
    seven_b: __m512i,
}

impl Pro4 {
    #[inline(always)]
    unsafe fn new() -> Self {
        Pro4 {
            p_t: ld(&P_T),
            p_cb: ld(&P_CB),
            bcd0: ld(&BCD0),
            zero: _mm512_setzero_si512(),
            seven_b: _mm512_set1_epi8(7),
        }
    }
    #[inline(always)]
    unsafe fn run<const TC: u8>(
        &self,
        id: __m512i,
        ebt: &BTab,
        v: &mut __m512i,
        stp: *mut u64,
        stp2: *mut u64,
    ) -> (__m512i, __m512i, __m512i) {
        let it = _mm512_permutexvar_epi8(self.p_t, id);
        let w = ebt.get::<TC>(it);
        let x = _mm512_add_epi8(w, _mm512_slli_epi32::<8>(w));
        let x = _mm512_add_epi8(x, _mm512_slli_epi32::<16>(x));
        let e = _mm512_sub_epi8(x, w);
        let gd = _mm512_srli_epi32::<24>(x);
        let p = _mm512_add_epi32(gd, _mm512_slli_epi64::<32>(gd));
        let incl = _mm512_add_epi32(p, _mm512_maskz_shuffle_epi32(0xCCCC, p, _MM_PERM_BBBB));
        let excl = _mm512_sub_epi32(incl, gd);
        let cza = _mm512_add_epi64(*v, _mm512_unpacklo_epi32(excl, self.zero));
        let czb = _mm512_add_epi64(*v, _mm512_unpackhi_epi32(excl, self.zero));
        *v = _mm512_add_epi64(*v, _mm512_maskz_shuffle_epi32(0x5555, incl, _MM_PERM_DDDD));
        let aa = _mm512_srli_epi64::<3>(cza);
        let ab = _mm512_srli_epi64::<3>(czb);
        _mm256_store_si256(stp.cast(), _mm512_castsi512_si256(aa));
        _mm256_store_si256(stp.add(4).cast(), _mm512_extracti64x4_epi64::<1>(aa));
        _mm256_store_si256(stp2.cast(), _mm512_castsi512_si256(ab));
        _mm256_store_si256(stp2.add(4).cast(), _mm512_extracti64x4_epi64::<1>(ab));
        let cb = _mm512_shuffle_epi8(
            _mm512_and_si512(_mm512_permutex2var_epi32(cza, self.p_cb, czb), self.seven_b),
            self.bcd0,
        );
        (it, w, _mm512_add_epi8(cb, e))
    }
}

#[inline(always)]
unsafe fn addr4(stp: *const u64, stp2: *const u64, l: usize, s: usize) -> usize {
    (if s < 2 {
        core::ptr::read_volatile(stp.add(2 * l + s))
    } else {
        core::ptr::read_volatile(stp2.add(2 * l + s - 2))
    }) as usize
}

/// Two 32-byte lane windows per table: (lanes 0, 1) and (lanes 2, 3).
#[inline(always)]
unsafe fn tables4(
    bits: *const u8,
    stp: *const u64,
    stp2: *const u64,
    s: usize,
) -> (__m512i, __m512i) {
    let ta = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_loadu_si256(bits.add(addr4(stp, stp2, 0, s)).cast())),
        _mm256_loadu_si256(bits.add(addr4(stp, stp2, 1, s)).cast()),
    );
    let tb = _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_loadu_si256(bits.add(addr4(stp, stp2, 2, s)).cast())),
        _mm256_loadu_si256(bits.add(addr4(stp, stp2, 3, s)).cast()),
    );
    (ta, tb)
}

// u32: y dword k of step (t, u): lane l = k % 4, j' = 4u + k / 4; byte 0 <- R, byte 2 <- W.
macro_rules! ydperm {
    ($u:expr) => {
        dperm!(|k: usize| {
            let l = k % 4;
            let j = 4 * $u + k / 4;
            (8 * l + j) as u32 | ((32 + 8 * l + j) as u32) << 16
        })
    };
}
static P_YD0: A64<64> = ydperm!(0);
static P_YD1: A64<64> = ydperm!(1);
static LANED: A64<64> = dperm!(|k: usize| ((k % 4) as u32) << 8);

/// Lower-bound mode for 32-bit outputs: 0 = one vpermt2d (<= 32 bins), 1 = pow2 computed,
/// 2 = four vpermt2d + blends (<= 128 bins), 3 = gather.
#[inline(always)]
pub fn lomode32(t: &crate::Tables) -> u8 {
    if t.pow2 {
        1
    } else if t.nbins <= 32 {
        0
    } else if t.nbins <= 128 {
        2
    } else {
        3
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
pub unsafe fn decode_u32(b: &Block<'_>, dst: &mut [u32]) {
    match (tclass(b.t.nbins), lomode32(b.t)) {
        (0, 0) => decode_u32_t::<0, 0>(b, dst),
        (0, 1) => decode_u32_t::<0, 1>(b, dst),
        (0, _) => decode_u32_t::<0, 2>(b, dst),
        (1, _) => decode_u32_t::<1, 2>(b, dst),
        _ => decode_u32_t::<2, 3>(b, dst),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
unsafe fn decode_u32_t<const TC: u8, const LM: u8>(b: &Block<'_>, dst: &mut [u32]) {
    let t = b.t;
    let n = b.ids.len();
    let ids = b.ids.as_ptr();
    let bits = b.bits.as_ptr();
    let blen = b.bits.len();
    let out = dst.as_mut_ptr();
    let mut cur: [usize; 4] = core::array::from_fn(|l| b.lane_offs[l] as usize * 8);

    let ebt = BTab::new(t.eb.as_ptr());
    let mut lo32 = [0u32; 128];
    if LM == 0 || LM == 2 {
        for k in 0..t.nbins.min(128) {
            lo32[k] = t.lo[k] as u32;
        }
    }
    let lot: [__m512i; 8] =
        core::array::from_fn(|k| _mm512_loadu_si512(lo32.as_ptr().add(16 * k).cast()));
    let lop = t.lo.as_ptr();

    let pro = Pro4::new();
    let p_rw = [ld(&P_RW0), ld(&P_RW1)];
    let p_y = [ld(&P_YD0), ld(&P_YD1)];
    let laned = ld(&LANED);
    let m0505 = _mm512_set1_epi32(0x00ff_00ff);
    let ones = _mm512_set1_epi32(-1);
    let one = _mm512_set1_epi32(1);
    let c32 = _mm512_set1_epi32(32);
    let c64 = _mm512_set1_epi32(64);
    let mut v = _mm512_set_epi64(
        cur[3] as i64,
        cur[3] as i64,
        cur[2] as i64,
        cur[2] as i64,
        cur[1] as i64,
        cur[1] as i64,
        cur[0] as i64,
        cur[0] as i64,
    );
    // double-buffered window addresses: the prologue of chunk k+1 runs before chunk k is
    // extracted, so address loads never wait on the current chunk's prefix chain.
    let mut sb = [Q8([0; 8]), Q8([0; 8]), Q8([0; 8]), Q8([0; 8])];
    let sbp = sb.as_mut_ptr();
    let bufs = |k: usize| -> (*mut u64, *mut u64) {
        unsafe {
            (
                (*sbp.add(2 * (k & 1))).0.as_mut_ptr(),
                (*sbp.add(2 * (k & 1) + 1)).0.as_mut_ptr(),
            )
        }
    };

    let mut i = 0;
    let mut vdone = v;
    let (mut w, mut r) = (_mm512_setzero_si512(), _mm512_setzero_si512());
    if n >= 64 {
        let (stp, stp2) = bufs(0);
        (_, w, r) = pro.run::<TC>(_mm512_loadu_si512(ids.cast()), &ebt, &mut v, stp, stp2);
    }
    while i + 64 <= n {
        let (stp, stp2) = bufs(i / 64);
        if addr4(stp, stp2, 3, 3) + 32 > blen {
            break;
        }
        let (cw, cr) = (w, r);
        let vnext = v;
        if i + 128 <= n {
            let (np, np2) = bufs(i / 64 + 1);
            (_, w, r) = pro.run::<TC>(
                _mm512_loadu_si512(ids.add(i + 64).cast()),
                &ebt,
                &mut v,
                np,
                np2,
            );
        }
        let (w, r) = (cw, cr);
        for tt in 0..2 {
            let rw = opaque(_mm512_permutex2var_epi64(r, p_rw[tt], w));
            for u in 0..2 {
                let s = 2 * tt + u;
                let (ta, tb) = tables4(bits, stp, stp2, s);
                let y = _mm512_ternarylogic_epi32::<0xEA>(
                    opaque(_mm512_permutexvar_epi8(p_y[u], rw)),
                    m0505,
                    laned,
                );
                let ilo = _mm512_srli_epi32::<5>(y);
                let ihi = _mm512_add_epi32(ilo, one);
                let dlo = _mm512_permutex2var_epi32(ta, ilo, tb);
                let dhi = _mm512_permutex2var_epi32(ta, ihi, tb);
                let f = _mm512_shrdv_epi32(dlo, dhi, y);
                let m = _mm512_sllv_epi32(ones, _mm512_srli_epi32::<16>(y));
                let idv = _mm512_cvtepu8_epi32(_mm_loadu_si128(ids.add(i + 16 * s).cast()));
                let lo = match LM {
                    0 => _mm512_permutex2var_epi32(lot[0], idv, lot[1]),
                    1 => _mm512_sllv_epi32(one, _mm512_sub_epi32(idv, one)),
                    2 => {
                        let a = _mm512_permutex2var_epi32(lot[0], idv, lot[1]);
                        let bb = _mm512_permutex2var_epi32(lot[2], idv, lot[3]);
                        let c = _mm512_permutex2var_epi32(lot[4], idv, lot[5]);
                        let d = _mm512_permutex2var_epi32(lot[6], idv, lot[7]);
                        let m5 = _mm512_test_epi32_mask(idv, c32);
                        let m6 = _mm512_test_epi32_mask(idv, c64);
                        _mm512_mask_blend_epi32(
                            m6,
                            _mm512_mask_blend_epi32(m5, a, bb),
                            _mm512_mask_blend_epi32(m5, c, d),
                        )
                    }
                    _ => _mm512_cvtepi64_epi32(_mm512_i64gather_epi64::<8>(
                        _mm512_cvtepu8_epi64(_mm_loadu_si64(ids.add(i + 16 * s))),
                        lop.cast(),
                    ))
                    .pipe_wide(_mm512_cvtepi64_epi32(
                        _mm512_i64gather_epi64::<8>(
                            _mm512_cvtepu8_epi64(_mm_loadu_si64(ids.add(i + 16 * s + 8))),
                            lop.cast(),
                        ),
                    )),
                };
                let o = _mm512_add_epi32(_mm512_andnot_si512(m, f), lo);
                _mm512_storeu_si512(out.add(i + 16 * s).cast(), o);
            }
        }
        vdone = vnext;
        i += 64;
    }
    let mut fin = Q8([0; 8]);
    _mm512_store_si512(fin.0.as_mut_ptr().cast(), vdone);
    for l in 0..4 {
        cur[l] = fin.0[2 * l] as usize;
    }
    tail::<u32>(b.ids, i, &mut cur, bits, t, out);
}

trait PipeWide {
    unsafe fn pipe_wide(self, hi: __m256i) -> __m512i;
}
impl PipeWide for __m256i {
    #[inline(always)]
    unsafe fn pipe_wide(self, hi: __m256i) -> __m512i {
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(self), hi)
    }
}

// ---------------------------------------------------------------------------------------------
// u16 v3: v2 + software pipelining (prologue of chunk k+1 before extraction of chunk k).
// `WW`: windows fetched with vpermi2w at word granularity (count = r & 15 straight from y)
// instead of vpermi2b + multishift index.

// y high byte = (w << 3) | lane: (y >> 4) = (r >> 4) + 16 * lane = word index in (A, B).
static LANE_B: A64<64> = bperm!(|k: usize| (k % 64) / 16);

struct Pro16<const TC: u8> {
    p_t: __m512i,
    p_lo: __m512i,
    bcq0: __m512i,
    zero: __m512i,
    seven_b: __m512i,
    lane_b: __m512i,
}

impl<const TC: u8> Pro16<TC> {
    #[inline(always)]
    unsafe fn new() -> Self {
        Pro16 {
            p_t: ld(&P_T),
            p_lo: ld(&P_LO16),
            bcq0: ld(&BCQ0),
            zero: _mm512_setzero_si512(),
            seven_b: _mm512_set1_epi8(7),
            lane_b: ld(&LANE_B),
        }
    }
    /// Returns (r, w8 | lane, lo words rows 0..32, lo words rows 32..64); stores 8 addresses
    /// (lane l, group g at st[2l + g]).
    #[inline(always)]
    unsafe fn run(
        &self,
        id: __m512i,
        ebt: &BTab,
        lt0: &BTab,
        lt1: &BTab,
        v: &mut __m512i,
        stp: *mut u64,
    ) -> [__m512i; 4] {
        let it = _mm512_permutexvar_epi8(self.p_t, id);
        let w = ebt.get::<TC>(it);
        let x = _mm512_add_epi8(w, _mm512_slli_epi64::<8>(w));
        let x = _mm512_add_epi8(x, _mm512_slli_epi64::<16>(x));
        let x = _mm512_add_epi8(x, _mm512_slli_epi64::<32>(x));
        let tq = _mm512_srli_epi64::<56>(x);
        let cz = _mm512_add_epi64(*v, _mm512_unpacklo_epi64(self.zero, tq));
        *v = _mm512_add_epi64(*v, _mm512_add_epi64(tq, _mm512_shuffle_epi32::<0x4E>(tq)));
        let az = _mm512_srli_epi64::<3>(cz);
        _mm256_store_si256(stp.cast(), _mm512_castsi512_si256(az));
        _mm256_store_si256(stp.add(4).cast(), _mm512_extracti64x4_epi64::<1>(az));
        let cvb = _mm512_and_si512(_mm512_shuffle_epi8(cz, self.bcq0), self.seven_b);
        let r = _mm512_add_epi8(cvb, _mm512_sub_epi8(x, w));
        let w8 = _mm512_or_si512(_mm512_slli_epi16::<3>(w), self.lane_b);
        let il = _mm512_permutexvar_epi8(self.p_lo, id);
        let ll = lt0.get::<TC>(il);
        let lh = lt1.get::<TC>(il);
        [
            r,
            w8,
            _mm512_unpacklo_epi8(ll, lh),
            _mm512_unpackhi_epi8(ll, lh),
        ]
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
pub unsafe fn decode_u16_v3(b: &Block<'_>, dst: &mut [u16]) {
    match tclass(b.t.nbins) {
        0 => decode_u16_v3_t::<0, false>(b, dst),
        1 => decode_u16_v3_t::<1, false>(b, dst),
        _ => decode_u16_v3_t::<2, false>(b, dst),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
pub unsafe fn decode_u16_v3w(b: &Block<'_>, dst: &mut [u16]) {
    match tclass(b.t.nbins) {
        0 => decode_u16_v3_t::<0, true>(b, dst),
        1 => decode_u16_v3_t::<1, true>(b, dst),
        _ => decode_u16_v3_t::<2, true>(b, dst),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,bmi2")]
unsafe fn decode_u16_v3_t<const TC: u8, const WW: bool>(b: &Block<'_>, dst: &mut [u16]) {
    let t = b.t;
    let n = b.ids.len();
    let ids = b.ids.as_ptr();
    let bits = b.bits.as_ptr();
    let blen = b.bits.len();
    let out = dst.as_mut_ptr();
    let mut cur: [usize; 4] = core::array::from_fn(|l| b.lane_offs[l] as usize * 8);

    let ebt = BTab::new(t.eb.as_ptr());
    let (lt0, lt1) = lo_planes16(t);
    let pro = Pro16::<TC>::new();
    let idx_y = [ld(&IDX_Y0), ld(&IDX_Y1)];
    let c0100 = _mm512_set1_epi16(0x0100);
    let ms_b = ld(&MS_B16);
    let seven = _mm512_set1_epi16(7);
    let ones = _mm512_set1_epi16(-1);
    let one = _mm512_set1_epi16(1);
    let c0202 = _mm512_set1_epi16(0x0202);
    let mut v = _mm512_set_epi64(
        cur[3] as i64,
        cur[3] as i64,
        cur[2] as i64,
        cur[2] as i64,
        cur[1] as i64,
        cur[1] as i64,
        cur[0] as i64,
        cur[0] as i64,
    );
    let mut sb = [Q8([0; 8]), Q8([0; 8])];
    let sbp = sb.as_mut_ptr();
    let buf = |k: usize| -> *mut u64 { unsafe { (*sbp.add(k & 1)).0.as_mut_ptr() } };

    let mut i = 0;
    let mut vdone = v;
    let mut st = [_mm512_setzero_si512(); 4];
    if n >= 64 {
        st = pro.run(
            _mm512_loadu_si512(ids.cast()),
            &ebt,
            &lt0,
            &lt1,
            &mut v,
            buf(0),
        );
    }
    while i + 64 <= n {
        let stp = buf(i / 64);
        // group 1 window of lane 3 is the furthest read
        if core::ptr::read_volatile(stp.add(7)) as usize + 32 > blen {
            break;
        }
        let [r, w8, lo_a, lo_b] = st;
        let vnext = v;
        if i + 128 <= n {
            st = pro.run(
                _mm512_loadu_si512(ids.add(i + 64).cast()),
                &ebt,
                &lt0,
                &lt1,
                &mut v,
                buf(i / 64 + 1),
            );
        }
        for (g, lo) in [lo_a, lo_b].into_iter().enumerate() {
            let a = |l: usize| core::ptr::read_volatile(stp.add(2 * l + g)) as usize;
            let ta = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(bits.add(a(0)).cast())),
                _mm256_loadu_si256(bits.add(a(1)).cast()),
            );
            let tb = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_loadu_si256(bits.add(a(2)).cast())),
                _mm256_loadu_si256(bits.add(a(3)).cast()),
            );
            let y = _mm512_permutex2var_epi8(r, idx_y[g], w8);
            let f = if WW {
                let ilo = _mm512_srli_epi16::<4>(y);
                let ihi = _mm512_add_epi16(ilo, one);
                let wlo = _mm512_permutex2var_epi16(ta, ilo, tb);
                let whi = _mm512_permutex2var_epi16(ta, ihi, tb);
                _mm512_shrdv_epi16(wlo, whi, y)
            } else {
                // the lane bits in y's high byte already give the +32 * lane byte offset
                let ilo = _mm512_add_epi16(_mm512_multishift_epi64_epi8(ms_b, y), c0100);
                let ihi = _mm512_add_epi16(ilo, c0202);
                let wlo = _mm512_permutex2var_epi8(ta, ilo, tb);
                let whi = _mm512_permutex2var_epi8(ta, ihi, tb);
                _mm512_shrdv_epi16(wlo, whi, _mm512_and_si512(y, seven))
            };
            let m = _mm512_sllv_epi16(ones, _mm512_srli_epi16::<11>(y));
            let o = _mm512_add_epi16(_mm512_andnot_si512(m, f), lo);
            _mm512_storeu_si512(out.add(i + 32 * g).cast(), o);
        }
        vdone = vnext;
        i += 64;
    }
    let mut fin = Q8([0; 8]);
    _mm512_store_si512(fin.0.as_mut_ptr().cast(), vdone);
    for l in 0..4 {
        cur[l] = fin.0[2 * l] as usize;
    }
    tail::<u16>(b.ids, i, &mut cur, bits, t, out);
}
