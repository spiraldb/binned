#![allow(unsafe_op_in_unsafe_fn)]
//! AVX2 (+BMI2) 4-lane decoders.
//!
//! Layout inside a step of 16 rows (4 rows per lane): the 16 ids are shuffled lane-major
//! (byte 4l + j = row 4j + l) and broadcast to both 128-bit halves, so per-row quantities can be
//! expanded with in-lane vpshufb into two ymm: A = (lane 0 | lane 1), B = (lane 2 | lane 3).
//! Each 128-bit half then reads its own lane's 16-byte window with vpshufb.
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

// lane-major ids in each half: byte 4l + j = row 4j + l
static PT4: A32 = b32!(|k: usize| {
    let i = k % 16;
    4 * (i % 4) + i / 4
});
// zero-extend lane bytes to dwords: half h of A takes lane h (bytes 4h..4h+3); B lanes 2 + h.
static ZX_A: A32 = b32!(|k: usize| {
    let h = k / 16;
    let i = k % 16;
    if i % 4 == 0 { 4 * h + i / 4 } else { 0x80 }
});
static ZX_B: A32 = b32!(|k: usize| {
    let h = k / 16;
    let i = k % 16;
    if i % 4 == 0 { 8 + 4 * h + i / 4 } else { 0x80 }
});
// replicate the lane byte into all 4 bytes of the row dword
static RP_A: A32 = b32!(|k: usize| {
    let h = k / 16;
    let i = k % 16;
    4 * h + i / 4
});
static RP_B: A32 = b32!(|k: usize| {
    let h = k / 16;
    let i = k % 16;
    8 + 4 * h + i / 4
});
// broadcast byte 0 of each dword
static BCD0: A32 = b32!(|k: usize| (k % 16) / 4 * 4);
// after packus(A, B) + vpermd [0,4,2,6,1,5,3,7]: half 0 words = (a0 a1 b0 b1 c0 c1 d0 d1)
// -> row order (a0 b0 c0 d0 a1 b1 c1 d1)
static WORD_RO: A32 = b32!(|k: usize| {
    let i = k % 16;
    let w = i / 2;
    let src = (w % 4) * 2 + w / 4;
    2 * src + (i & 1)
});

/// Table class for AVX2 byte lookups: 0 = <= 16 bins (vpshufb), 1 = pow2 computed,
/// 2 = <= 32 bins (2 x vpshufb + blend), 3 = gather (dword table).
#[inline(always)]
pub fn mode(t: &Tables) -> u8 {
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

/// 32-entry byte table, both halves duplicated for vpshufb.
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
    /// `sel` = ids << 3 (bit 4 of the id in each byte's MSB); only needed for M == 2.
    #[inline(always)]
    unsafe fn get<const M: u8>(&self, idx: __m256i, sel: __m256i) -> __m256i {
        if M == 2 {
            _mm256_blendv_epi8(
                _mm256_shuffle_epi8(self.0, idx),
                _mm256_shuffle_epi8(self.1, idx),
                sel,
            )
        } else {
            _mm256_shuffle_epi8(self.0, idx)
        }
    }
}

/// Opaque identity for ymm values: keeps LLVM from fusing AVX2 shuffles into AVX-512 ones
/// (e.g. broadcast + vpshufb -> vpermb) when the crate is built with target-cpu=native.
#[inline(always)]
pub fn op(mut x: __m256i) -> __m256i {
    unsafe {
        core::arch::asm!("/* {0} */", inout(ymm_reg) x, options(pure, nomem, nostack, preserves_flags))
    };
    x
}

/// Per-step (16 rows) values produced one step ahead of their use.
#[derive(Clone, Copy)]
struct Step16 {
    it: __m256i,
    w: __m256i,
    rb: __m256i,
    sb: __m256i,
    idr: __m256i,
    g0: __m256i,
    g1: __m256i,
}

#[target_feature(enable = "avx2,bmi2")]
pub unsafe fn decode_u16_v2(b: &Block<'_>, dst: &mut [u16]) {
    match mode(b.t) {
        0 => decode_u16_v2_t::<0>(b, dst),
        1 => decode_u16_v2_t::<1>(b, dst),
        2 => decode_u16_v2_t::<2>(b, dst),
        _ => decode_u16_v2_t::<3>(b, dst),
    }
}

#[target_feature(enable = "avx2,bmi2")]
unsafe fn decode_u16_v2_t<const M: u8>(b: &Block<'_>, dst: &mut [u16]) {
    let t = b.t;
    let n = b.ids.len();
    let ids = b.ids.as_ptr();
    let bits = b.bits.as_ptr();
    let blen = b.bits.len();
    let out = dst.as_mut_ptr();
    let mut cur: [usize; 4] = core::array::from_fn(|l| b.lane_offs[l] as usize * 8);

    let mut eb32 = [0u8; 32];
    let mut l0 = [0u8; 32];
    let mut l1 = [0u8; 32];
    let mut comb = [0u32; 256];
    if M == 0 || M == 2 {
        for k in 0..t.nbins.min(32) {
            eb32[k] = t.eb[k];
            l0[k] = t.lo[k] as u8;
            l1[k] = (t.lo[k] >> 8) as u8;
        }
    }
    if M == 3 {
        for k in 0..t.nbins {
            comb[k] = (t.lo[k] as u32 & 0xffff) | (t.eb[k] as u32) << 16;
        }
    }
    let ebt = T32::new(&eb32);
    let lt0 = T32::new(&l0);
    let lt1 = T32::new(&l1);

    let pt4 = ld(&PT4);
    let zx = [ld(&ZX_A), ld(&ZX_B)];
    let rp = [ld(&RP_A), ld(&RP_B)];
    let bcd0 = ld(&BCD0);
    let word_ro = ld(&WORD_RO);
    let perm_d = _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7);
    let perm_w = _mm256_setr_epi32(0, 4, 1, 5, 0, 4, 1, 5);
    let c0123 = _mm256_set1_epi32(0x0302_0100);
    let ones = _mm256_set1_epi32(-1);
    let one_b = _mm256_set1_epi8(1);
    let one = _mm256_set1_epi32(1);
    let seven = _mm256_set1_epi8(7);
    let seven_d = _mm256_set1_epi32(7);
    let c1f = _mm256_set1_epi8(0x1f);
    let ffff = _mm256_set1_epi32(0xffff);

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

    // prologue for the step at row `i`: stores the 4 window addresses into slot (i / 16) & 1
    let pro = |i: usize, ca: &mut __m256i, cb: &mut __m256i| -> Step16 {
        let idr = op(_mm256_broadcastsi128_si256(_mm_loadu_si128(
            ids.add(i).cast(),
        )));
        let it = op(_mm256_shuffle_epi8(idr, pt4));
        let mut g = [_mm256_setzero_si256(); 2];
        let w = match M {
            1 => _mm256_subs_epu8(it, one_b),
            3 => {
                for h in 0..2 {
                    g[h] = _mm256_i32gather_epi32::<4>(
                        comb.as_ptr().cast(),
                        _mm256_shuffle_epi8(it, zx[h]),
                    );
                }
                let p = _mm256_packus_epi32(
                    _mm256_srli_epi32::<16>(g[0]),
                    _mm256_srli_epi32::<16>(g[1]),
                );
                let p = _mm256_packus_epi16(p, p);
                _mm256_permutevar8x32_epi32(p, perm_w)
            }
            _ => ebt.get::<M>(it, _mm256_slli_epi16::<3>(it)),
        };
        let x = _mm256_add_epi8(w, _mm256_slli_epi32::<8>(w));
        let x = _mm256_add_epi8(x, _mm256_slli_epi32::<16>(x));
        let e = _mm256_sub_epi8(x, w);
        let tt = _mm256_srli_epi32::<24>(x);
        _mm_store_si128(
            stp.add(4 * ((i / 16) & 1)).cast(),
            _mm256_castsi256_si128(*ca),
        );
        let r = _mm256_add_epi8(op(_mm256_shuffle_epi8(*cb, bcd0)), e);
        let tb = _mm256_add_epi32(*cb, tt);
        *ca = _mm256_add_epi32(*ca, _mm256_srli_epi32::<3>(tb));
        *cb = _mm256_and_si256(tb, seven_d);
        Step16 {
            it,
            w,
            rb: _mm256_and_si256(_mm256_srli_epi16::<3>(r), c1f),
            sb: _mm256_and_si256(r, seven),
            idr,
            g0: g[0],
            g1: g[1],
        }
    };

    let mut i = 0;
    let (mut ca_done, mut cb_done) = (ca, cb);
    let mut s = if n >= 16 {
        pro(0, &mut ca, &mut cb)
    } else {
        core::mem::zeroed()
    };
    while i + 16 <= n {
        let sp = stp.add(4 * ((i / 16) & 1));
        let a = |l: usize| core::ptr::read_volatile(sp.add(l)) as usize;
        if a(3) + 16 > blen {
            break;
        }
        let c = s;
        let (ca_next, cb_next) = (ca, cb);
        if i + 32 <= n {
            s = pro(i + 16, &mut ca, &mut cb);
        }
        let gath = [c.g0, c.g1];
        let mut res = [_mm256_setzero_si256(); 2];
        for h in 0..2 {
            let win = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_loadu_si128(bits.add(a(2 * h)).cast())),
                _mm_loadu_si128(bits.add(a(2 * h + 1)).cast()),
            );
            let ctrl = _mm256_add_epi8(op(_mm256_shuffle_epi8(c.rb, rp[h])), c0123);
            let d = _mm256_shuffle_epi8(win, ctrl);
            let f = _mm256_srlv_epi32(d, op(_mm256_shuffle_epi8(c.sb, zx[h])));
            let wd = if M == 3 {
                _mm256_srli_epi32::<16>(gath[h])
            } else {
                op(_mm256_shuffle_epi8(c.w, zx[h]))
            };
            let m = _mm256_sllv_epi32(ones, wd);
            let mut v = _mm256_andnot_si256(m, f);
            if M == 1 {
                let idd = op(_mm256_shuffle_epi8(c.it, zx[h]));
                v = _mm256_add_epi32(v, _mm256_sllv_epi32(one, _mm256_sub_epi32(idd, one)));
            } else if M == 3 {
                v = _mm256_add_epi32(v, _mm256_and_si256(gath[h], ffff));
            }
            res[h] = v;
        }
        let p = _mm256_packus_epi32(res[0], res[1]);
        let p = _mm256_shuffle_epi8(op(_mm256_permutevar8x32_epi32(p, perm_d)), word_ro);
        let p = if M == 0 || M == 2 {
            let sel_r = _mm256_slli_epi16::<3>(c.idr);
            let lo0 = lt0.get::<M>(c.idr, sel_r);
            let lo1 = lt1.get::<M>(c.idr, sel_r);
            let lw = _mm256_permute2x128_si256::<0x20>(
                op(_mm256_unpacklo_epi8(lo0, lo1)),
                op(_mm256_unpackhi_epi8(lo0, lo1)),
            );
            _mm256_add_epi16(p, lw)
        } else {
            p
        };
        _mm256_storeu_si256(out.add(i).cast(), p);
        (ca_done, cb_done) = (ca_next, cb_next);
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
    tail::<u16>(b.ids, i, &mut cur, bits, t, out);
}
