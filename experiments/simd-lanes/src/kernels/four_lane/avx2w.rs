#![allow(unsafe_op_in_unsafe_fn)]
//! AVX2 (+BMI2) 4-lane decoders for u32 and u64 outputs.
//!
//! Step = 16 rows = 4 rows per lane. Widths are handled in the byte domain exactly like the u16
//! kernel (ids lane-major, byte 4l + j = row 4j + l, broadcast to both 128-bit halves), but rows
//! are extracted as qwords: one 16-byte window covers 2 consecutive rows of a lane (<= 2 * 57 + 7
//! bits), so each lane needs 2 windows per step ("pair" p = rows j = 2p, 2p + 1 of the lane).
//! The ymm A[p][g] holds lane g (low 128) and lane g + 2 (high 128), 2 rows each, which makes the
//! final row-order fix a single vunpck{l,h}qdq (u64) or vshufps + vpermd (u32).
use super::common::tail;
use crate::{Block, Tables};
use core::arch::x86_64::*;

#[repr(C, align(32))]
struct A32([u8; 32]);

macro_rules! b32 {
    (|$k:ident: usize| $f:expr) => {{
        let mut a = [0u8; 32];
        let mut $k = 0;
        while $k < 32 {
            a[$k] = $f as u8;
            $k += 1;
        }
        A32(a)
    }};
}

#[inline(always)]
unsafe fn ld(a: &A32) -> __m256i {
    _mm256_load_si256(a.0.as_ptr().cast())
}

/// Opaque identity (stops LLVM from fusing AVX2 shuffles into AVX-512 ones under target-cpu=native).
#[inline(always)]
fn op(mut x: __m256i) -> __m256i {
    unsafe {
        core::arch::asm!("/* {0} */", inout(ymm_reg) x, options(pure, nomem, nostack, preserves_flags))
    };
    x
}

static PT4: A32 = b32!(|k: usize| {
    let i = k % 16;
    4 * (i % 4) + i / 4
});
static BCD0: A32 = b32!(|k: usize| (k % 16) / 4 * 4);
// qword k of half h in A[p][g]: lane g + 2h, row j = 2p + k -> byte 4(g + 2h) + 2p + k
macro_rules! cq {
    ($p:expr, $g:expr, $zx:expr) => {
        b32!(|b: usize| {
            let h = b / 16;
            let k = (b % 16) / 8;
            let src = 4 * ($g + 2 * h) + 2 * $p + k;
            if $zx && b % 8 != 0 { 0x80 } else { src }
        })
    };
}
static CQ00: A32 = cq!(0, 0, false);
static CQ01: A32 = cq!(0, 1, false);
static CQ10: A32 = cq!(1, 0, false);
static CQ11: A32 = cq!(1, 1, false);
static ZQ00: A32 = cq!(0, 0, true);
static ZQ01: A32 = cq!(0, 1, true);
static ZQ10: A32 = cq!(1, 0, true);
static ZQ11: A32 = cq!(1, 1, true);
// row-order dwords of rows 8p + d (zero-extended lane-major bytes)
macro_rules! zd {
    ($p:expr) => {
        b32!(|b: usize| {
            let d = b / 4;
            let row = 8 * $p + d;
            if b % 4 == 0 {
                4 * (row % 4) + row / 4
            } else {
                0x80
            }
        })
    };
}
static ZD0: A32 = zd!(0);
static ZD1: A32 = zd!(1);
// WM 4: the width byte (at byte `$o` of each qword) of row 4q + k goes to lane-major byte 4k + q;
// the low half holds k = 0, 1, the high half k = 2, 3.
macro_rules! gw {
    ($q:expr, $o:expr) => {
        b32!(|b: usize| {
            let h = b / 16;
            let i = b % 16;
            let (k, q) = (i / 4, i % 4);
            if q == $q && k / 2 == h {
                8 * (k % 2) + $o
            } else {
                0x80
            }
        })
    };
}
static GW00: A32 = gw!(0, 0);
static GW01: A32 = gw!(1, 0);
static GW02: A32 = gw!(2, 0);
static GW03: A32 = gw!(3, 0);
static GW40: A32 = gw!(0, 4);
static GW41: A32 = gw!(1, 4);
static GW42: A32 = gw!(2, 4);
static GW43: A32 = gw!(3, 4);
// u64 lo index: both dwords of qword k = id of row 4c + k (row-major broadcast ids)
macro_rules! zl {
    ($c:expr) => {
        b32!(|b: usize| if b % 4 == 0 { 4 * $c + b / 8 } else { 0x80 })
    };
}
static ZL0: A32 = zl!(0);
static ZL1: A32 = zl!(1);
static ZL2: A32 = zl!(2);
static ZL3: A32 = zl!(3);
static C07: A32 = b32!(|b: usize| b % 8);

/// Tables for which the scalar BMI2 loop beats these kernels on this machine (measured): u32
/// with > 32 bins (two gathers per 8 rows), u64 with > 8 bins (lo gather) or > 57-bit fields.
pub fn prefer_scalar(t: &Tables, o64: bool) -> bool {
    if o64 {
        t.max_ebits > 57 || lmode(t, true) == 3
    } else {
        wmode(t) == 3
    }
}

/// Per-dword blend on the sign bit of `m`.
#[inline(always)]
unsafe fn bl(a: __m256i, b: __m256i, m: __m256i) -> __m256i {
    _mm256_castps_si256(_mm256_blendv_ps(
        _mm256_castsi256_ps(a),
        _mm256_castsi256_ps(b),
        _mm256_castsi256_ps(m),
    ))
}

/// Width modes: 0 = <= 16 bins (vpshufb), 1 = pow2 (computed), 2 = <= 32 bins, 3 = gather.
#[inline(always)]
fn wmode(t: &Tables) -> u8 {
    if t.pow2 {
        1
    } else if t.nbins <= 16 {
        0
    } else if t.nbins <= 32 {
        2
    } else {
        3
    }
}

/// lo modes: 0 = one vpermd table, 1 = pow2 computed, 2 = two vpermd + blend, 3 = gather.
#[inline(always)]
fn lmode(t: &Tables, o64: bool) -> u8 {
    let small = if o64 { 4 } else { 8 };
    if t.pow2 {
        1
    } else if t.nbins <= small {
        0
    } else if t.nbins <= 2 * small {
        2
    } else {
        3
    }
}

#[derive(Clone, Copy)]
struct T32(__m256i, __m256i);
impl T32 {
    #[inline(always)]
    unsafe fn new(p: &[u8; 32]) -> Self {
        T32(
            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.as_ptr().cast())),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.as_ptr().add(16).cast())),
        )
    }
    #[inline(always)]
    unsafe fn get<const M: u8>(&self, idx: __m256i) -> __m256i {
        if M == 2 {
            let sel = _mm256_slli_epi16::<3>(idx);
            _mm256_blendv_epi8(
                op(_mm256_shuffle_epi8(self.0, idx)),
                op(_mm256_shuffle_epi8(self.1, idx)),
                sel,
            )
        } else {
            op(_mm256_shuffle_epi8(self.0, idx))
        }
    }
}

macro_rules! dispatch {
    ($f:ident, $o64:expr, $b:expr, $dst:expr) => {{
        let t = $b.t;
        match (wmode(t), lmode(t, $o64)) {
            (1, _) => $f::<1, 1>($b, $dst),
            (0, 0) => $f::<0, 0>($b, $dst),
            (0, 2) => $f::<0, 2>($b, $dst),
            (0, _) => $f::<0, 3>($b, $dst),
            (2, 2) => $f::<2, 2>($b, $dst),
            (2, _) => $f::<2, 3>($b, $dst),
            _ if !$o64 || t.lo[..t.nbins].iter().all(|&v| v < 1 << 56) => $f::<4, 3>($b, $dst),
            _ => $f::<3, 3>($b, $dst),
        }
    }};
}

#[target_feature(enable = "avx2,bmi2")]
pub unsafe fn decode_u32(b: &Block<'_>, dst: &mut [u32]) {
    dispatch!(dec32, false, b, dst.as_mut_ptr())
}

#[target_feature(enable = "avx2,bmi2")]
pub unsafe fn decode_u64(b: &Block<'_>, dst: &mut [u64]) {
    if b.t.max_ebits > 57 {
        return super::common::scalar4::<u64, true>(
            b.ids,
            b.lane_offs,
            b.bits.as_ptr(),
            b.t,
            dst.as_mut_ptr(),
        );
    }
    dispatch!(dec64, true, b, dst.as_mut_ptr())
}

#[target_feature(enable = "avx2,bmi2")]
unsafe fn dec32<const WM: u8, const LM: u8>(b: &Block<'_>, dst: *mut u32) {
    dec::<false, WM, LM>(b, dst.cast())
}
#[target_feature(enable = "avx2,bmi2")]
unsafe fn dec64<const WM: u8, const LM: u8>(b: &Block<'_>, dst: *mut u64) {
    dec::<true, WM, LM>(b, dst.cast())
}

#[inline(always)]
unsafe fn dec<const O64: bool, const WM: u8, const LM: u8>(b: &Block<'_>, out: *mut u8) {
    let t = b.t;
    let n = b.ids.len();
    let ids = b.ids.as_ptr();
    let bits = b.bits.as_ptr();
    let blen = b.bits.len();
    let mut cur: [usize; 4] = core::array::from_fn(|l| b.lane_offs[l] as usize * 8);

    // width tables
    let mut eb32 = [0u8; 32];
    for k in 0..t.nbins.min(32) {
        eb32[k] = t.eb[k];
    }
    let ebt = T32::new(&eb32);
    let mut ebd = [0u32; 256];
    if WM == 3 {
        for k in 0..t.nbins {
            ebd[k] = t.eb[k] as u32;
        }
    }
    // WM 4: one qword gather per row gives lo and the width (u32: lo | eb << 32, u64: lo << 8 | eb)
    let mut comb = [0u64; 256];
    if WM == 4 {
        for k in 0..t.nbins {
            comb[k] = if O64 {
                t.lo[k] << 8 | t.eb[k] as u64
            } else {
                (t.lo[k] & 0xffff_ffff) | (t.eb[k] as u64) << 32
            };
        }
    }
    // lo tables: u32 -> 16 dwords; u64 -> 8 qwords split as [lo dwords of 4 | hi dwords of 4] x 2
    let mut lt = [0u32; 16];
    let mut lo32 = [0u32; 256];
    if O64 {
        for k in 0..t.nbins.min(8) {
            if LM == 2 {
                lt[k] = t.lo[k] as u32;
                lt[8 + k] = (t.lo[k] >> 32) as u32;
            } else if k < 4 {
                lt[k] = t.lo[k] as u32;
                lt[4 + k] = (t.lo[k] >> 32) as u32;
            }
        }
    } else {
        for k in 0..t.nbins.min(16) {
            lt[k] = t.lo[k] as u32;
        }
        if LM == 3 {
            for k in 0..t.nbins {
                lo32[k] = t.lo[k] as u32;
            }
        }
    }
    let lt0 = _mm256_loadu_si256(lt.as_ptr().cast());
    let lt1 = _mm256_loadu_si256(lt.as_ptr().add(8).cast());
    let lo64 = t.lo.as_ptr();

    let pt4 = ld(&PT4);
    let bcd0 = ld(&BCD0);
    let c07 = ld(&C07);
    let cq = [[ld(&CQ00), ld(&CQ01)], [ld(&CQ10), ld(&CQ11)]];
    let zq = [[ld(&ZQ00), ld(&ZQ01)], [ld(&ZQ10), ld(&ZQ11)]];
    let zd = [ld(&ZD0), ld(&ZD1)];
    let zl = [ld(&ZL0), ld(&ZL1), ld(&ZL2), ld(&ZL3)];
    let c04 = _mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4);
    let gw = if O64 {
        [ld(&GW00), ld(&GW01), ld(&GW02), ld(&GW03)]
    } else {
        [ld(&GW40), ld(&GW41), ld(&GW42), ld(&GW43)]
    };
    let ones = _mm256_set1_epi32(-1);
    let one_b = _mm256_set1_epi8(1);
    let seven = _mm256_set1_epi8(7);
    let c64 = _mm256_set1_epi8(64);
    let bit63 = _mm256_set1_epi64x(i64::MIN);
    let seven_d = _mm256_set1_epi32(7);
    let c1f = _mm256_set1_epi8(0x1f);
    let cf8 = _mm256_set1_epi32(0x00f8_0000);
    let himask = _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1);
    let perm_w = _mm256_setr_epi32(0, 4, 1, 5, 0, 4, 1, 5);
    let perm_r = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);

    let mut ca = _mm256_setr_epi32(
        (cur[0] >> 3) as i32,
        (cur[1] >> 3) as i32,
        (cur[2] >> 3) as i32,
        (cur[3] >> 3) as i32,
        (cur[0] >> 3) as i32,
        (cur[1] >> 3) as i32,
        (cur[2] >> 3) as i32,
        (cur[3] >> 3) as i32,
    );
    let mut cb = _mm256_setr_epi32(
        (cur[0] & 7) as i32,
        (cur[1] & 7) as i32,
        (cur[2] & 7) as i32,
        (cur[3] & 7) as i32,
        (cur[0] & 7) as i32,
        (cur[1] & 7) as i32,
        (cur[2] & 7) as i32,
        (cur[3] & 7) as i32,
    );
    #[repr(C, align(32))]
    struct S([u32; 16]);
    let mut st = S([0; 16]);
    let stp = st.0.as_mut_ptr();

    #[derive(Clone, Copy)]
    struct Fr {
        idr: __m256i,
        w: __m256i,
        ob: __m256i,
        c1: __m256i,
        c2: __m256i,
        idd: [__m256i; 2],
        wg: [__m256i; 2],
        gq: [__m256i; 4],
    }
    // front of the step at row i: widths, offsets, window addresses (slot (i / 16) & 1), cursor advance
    let front = |i: usize, ca: &mut __m256i, cb: &mut __m256i| -> Fr {
        let idr = op(_mm256_broadcastsi128_si256(_mm_loadu_si128(
            ids.add(i).cast(),
        )));
        let it = op(_mm256_shuffle_epi8(idr, pt4));
        let mut idd = [_mm256_setzero_si256(); 2];
        if WM >= 3 || (!O64 && LM != 1) {
            for p in 0..2 {
                idd[p] = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ids.add(i + 8 * p).cast()));
            }
        }
        let mut wg = [_mm256_setzero_si256(); 2];
        let mut gq = [_mm256_setzero_si256(); 4];
        let w = match WM {
            1 => _mm256_subs_epu8(it, one_b),
            3 => {
                for p in 0..2 {
                    wg[p] = _mm256_i32gather_epi32::<4>(ebd.as_ptr().cast(), idd[p]);
                }
                let q = _mm256_packus_epi32(wg[0], wg[1]);
                let q = _mm256_packus_epi16(q, q);
                op(_mm256_shuffle_epi8(
                    _mm256_permutevar8x32_epi32(q, perm_w),
                    pt4,
                ))
            }
            4 => {
                // gq[q] = rows 4q..4q+3; move each width byte to its lane-major position
                for q in 0..4 {
                    let ix = if q % 2 == 0 {
                        _mm256_castsi256_si128(idd[q / 2])
                    } else {
                        _mm256_extracti128_si256::<1>(idd[q / 2])
                    };
                    gq[q] = _mm256_i32gather_epi64::<8>(comb.as_ptr().cast(), ix);
                }
                let x = _mm256_or_si256(
                    _mm256_or_si256(
                        op(_mm256_shuffle_epi8(gq[0], gw[0])),
                        op(_mm256_shuffle_epi8(gq[1], gw[1])),
                    ),
                    _mm256_or_si256(
                        op(_mm256_shuffle_epi8(gq[2], gw[2])),
                        op(_mm256_shuffle_epi8(gq[3], gw[3])),
                    ),
                );
                _mm256_or_si256(x, op(_mm256_permute2x128_si256::<0x01>(x, x)))
            }
            _ => ebt.get::<WM>(it),
        };
        let x = _mm256_add_epi8(w, _mm256_slli_epi32::<8>(w));
        let x = _mm256_add_epi8(x, _mm256_slli_epi32::<16>(x));
        let e = _mm256_sub_epi8(x, w);
        let tt = _mm256_srli_epi32::<24>(x);
        let r = _mm256_add_epi8(op(_mm256_shuffle_epi8(*cb, bcd0)), e);
        let t8 = _mm256_and_si256(r, cf8);
        let addr = _mm256_add_epi32(*ca, _mm256_and_si256(_mm256_srli_epi32::<19>(t8), himask));
        _mm256_store_si256(stp.add(8 * ((i / 16) & 1)).cast(), addr);
        let o = _mm256_sub_epi8(r, _mm256_or_si256(t8, _mm256_slli_epi32::<8>(t8)));
        let ob = _mm256_and_si256(_mm256_srli_epi16::<3>(o), c1f);
        let os = _mm256_and_si256(o, seven);
        // u64: c2 = 64 - w (pow2: 64 - id = 63 - w, 64 for id 0), c1 = c2 - bit offset
        let (c1, c2) = if O64 {
            let c2 = _mm256_sub_epi8(c64, if LM == 1 { it } else { w });
            (_mm256_sub_epi8(c2, os), c2)
        } else {
            (os, os)
        };
        let tb = _mm256_add_epi32(*cb, tt);
        *ca = _mm256_add_epi32(*ca, _mm256_srli_epi32::<3>(tb));
        *cb = _mm256_and_si256(tb, seven_d);
        Fr {
            idr,
            w,
            ob,
            c1,
            c2,
            idd,
            wg,
            gq,
        }
    };
    let mut i = 0;
    let (mut ca_done, mut cb_done) = (ca, cb);
    let mut fr = if n >= 16 {
        front(0, &mut ca, &mut cb)
    } else {
        core::mem::zeroed()
    };
    while i + 16 <= n {
        let sp = stp.add(8 * ((i / 16) & 1));
        let a = |k: usize| core::ptr::read_volatile(sp.add(k)) as usize;
        if a(7) + 16 > blen {
            break;
        }
        let Fr {
            idr,
            w,
            ob,
            c1,
            c2,
            idd,
            wg,
            gq,
        } = fr;
        let os = c1;
        let (ca_n, cb_n) = (ca, cb);
        if i + 32 <= n {
            fr = front(i + 16, &mut ca, &mut cb);
        }
        for p in 0..2 {
            let mut av = [_mm256_setzero_si256(); 2];
            for g in 0..2 {
                let win = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_loadu_si128(bits.add(a(4 * p + g)).cast())),
                    _mm_loadu_si128(bits.add(a(4 * p + g + 2)).cast()),
                );
                let ctrl = _mm256_add_epi8(op(_mm256_shuffle_epi8(ob, cq[p][g])), c07);
                let d = _mm256_shuffle_epi8(win, ctrl);
                av[g] = if O64 {
                    // left-justify the field, then shift it down: (d << c1) >> c2; for pow2 the
                    // implicit leading 1 (lo = 2^w) is or-ed in just above the field.
                    let u = _mm256_sllv_epi64(d, op(_mm256_shuffle_epi8(c1, zq[p][g])));
                    let u = if LM == 1 {
                        _mm256_or_si256(u, bit63)
                    } else {
                        u
                    };
                    _mm256_srlv_epi64(u, op(_mm256_shuffle_epi8(c2, zq[p][g])))
                } else {
                    _mm256_srlv_epi64(d, op(_mm256_shuffle_epi8(os, zq[p][g])))
                };
            }
            if O64 {
                let v = [
                    op(_mm256_unpacklo_epi64(av[0], av[1])),
                    op(_mm256_unpackhi_epi64(av[0], av[1])),
                ];
                for hh in 0..2 {
                    let row = i + 8 * p + 4 * hh;
                    if LM == 1 {
                        _mm256_storeu_si256(out.add(8 * row).cast(), v[hh]);
                        continue;
                    }
                    if WM == 4 {
                        let lo = _mm256_srli_epi64::<8>(gq[2 * p + hh]);
                        _mm256_storeu_si256(out.add(8 * row).cast(), _mm256_add_epi64(v[hh], lo));
                        continue;
                    }
                    let lo = match LM {
                        3 => {
                            let q = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                                (ids.add(row) as *const i32).read_unaligned(),
                            ));
                            _mm256_i32gather_epi64::<8>(lo64.cast(), q)
                        }
                        _ => {
                            // both dwords of qword k hold the id of row `row + k`
                            let q = op(_mm256_shuffle_epi8(idr, zl[2 * p + hh]));
                            if LM == 2 {
                                // tables: low dwords of lo[0..8], high dwords of lo[0..8]
                                _mm256_blend_epi32::<0xaa>(
                                    _mm256_permutevar8x32_epi32(lt0, q),
                                    _mm256_permutevar8x32_epi32(lt1, q),
                                )
                            } else {
                                _mm256_permutevar8x32_epi32(lt0, _mm256_add_epi32(q, c04))
                            }
                        }
                    };
                    _mm256_storeu_si256(out.add(8 * row).cast(), _mm256_add_epi64(v[hh], lo));
                }
            } else {
                let s = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(
                    _mm256_castsi256_ps(av[0]),
                    _mm256_castsi256_ps(av[1]),
                ));
                let s = op(_mm256_permutevar8x32_epi32(s, perm_r));
                let wd = if WM == 3 {
                    wg[p]
                } else {
                    op(_mm256_shuffle_epi8(w, zd[p]))
                };
                let v = _mm256_andnot_si256(_mm256_sllv_epi32(ones, wd), s);
                let q = idd[p];
                let lo = match LM {
                    _ if WM == 4 => {
                        let x = _mm256_shuffle_ps::<0x88>(
                            _mm256_castsi256_ps(gq[2 * p]),
                            _mm256_castsi256_ps(gq[2 * p + 1]),
                        );
                        _mm256_permute4x64_epi64::<0xd8>(op(_mm256_castps_si256(x)))
                    }
                    1 => {
                        let q = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ids.add(i + 8 * p).cast()));
                        _mm256_sllv_epi32(
                            _mm256_set1_epi32(1),
                            _mm256_sub_epi32(q, _mm256_set1_epi32(1)),
                        )
                    }
                    3 => _mm256_i32gather_epi32::<4>(lo32.as_ptr().cast(), q),
                    _ => {
                        let l0 = _mm256_permutevar8x32_epi32(lt0, q);
                        if LM == 2 {
                            let l1 = _mm256_permutevar8x32_epi32(lt1, q);
                            bl(l0, l1, _mm256_slli_epi32::<28>(q))
                        } else {
                            l0
                        }
                    }
                };
                _mm256_storeu_si256(out.add(4 * (i + 8 * p)).cast(), _mm256_add_epi32(v, lo));
            }
        }
        (ca_done, cb_done) = (ca_n, cb_n);
        i += 16;
    }
    #[repr(C, align(32))]
    struct F([u32; 8]);
    let mut fa = F([0; 8]);
    let mut fb = F([0; 8]);
    _mm256_store_si256(fa.0.as_mut_ptr().cast(), ca_done);
    _mm256_store_si256(fb.0.as_mut_ptr().cast(), cb_done);
    for l in 0..4 {
        cur[l] = fa.0[l] as usize * 8 + fb.0[l] as usize;
    }
    if O64 {
        tail::<u64>(b.ids, i, &mut cur, bits, t, out.cast());
    } else {
        tail::<u32>(b.ids, i, &mut cur, bits, t, out.cast());
    }
}
