#![allow(unsafe_op_in_unsafe_fn)]
//! Shared scalar helpers: tail decoding with explicit lane cursors.
use crate::Tables;
use crate::kernels::Out;

/// Decodes rows `start..ids.len()` with scalar code. `cur` holds absolute bit cursors per lane.
/// Rows `< full` (= len / 4 * 4) go to lane `i % 4`, the rest to lane 0. `start` must be a
/// multiple of 4. Handles every width up to 64 (uses a 16-byte window).
#[inline(never)]
pub unsafe fn tail<T: Out>(
    ids: &[u8],
    start: usize,
    cur: &mut [usize; 4],
    bits: *const u8,
    t: &Tables,
    dst: *mut T,
) {
    let n = ids.len();
    let full = n / 4 * 4;
    for i in start..n {
        let l = if i < full { i & 3 } else { 0 };
        let id = *ids.get_unchecked(i) as usize;
        let w = *t.eb.get_unchecked(id) as u32;
        let c = cur[l];
        let win = (bits.add(c >> 3).cast::<u128>().read_unaligned() >> (c & 7)) as u64;
        let m = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
        *dst.add(i) = T::from_u64(t.lo.get_unchecked(id).wrapping_add(win & m));
        cur[l] = c + w as usize;
    }
}

/// Scalar BMI2 decoder for a whole block (used as the fallback for wide fields / big tables).
/// `WIDE`: widths may exceed 57 bits (two loads per row instead of one).
#[target_feature(enable = "bmi2")]
pub unsafe fn scalar4<T: Out, const WIDE: bool>(
    ids: &[u8],
    lane_offs: &[u32],
    bits: *const u8,
    t: &Tables,
    dst: *mut T,
) {
    let n = ids.len();
    let full = n / 4 * 4;
    let mut c: [usize; 4] = core::array::from_fn(|l| lane_offs[l] as usize * 8);
    let idp = ids.as_ptr();
    let eb = t.eb.as_ptr();
    let lo = t.lo.as_ptr();
    let mut i = 0;
    while i < full {
        // the four lanes are independent chains: interleave them
        for l in 0..4 {
            let id = *idp.add(i + l) as usize;
            let w = *eb.add(id) as u32;
            let p = bits.add(c[l] >> 3);
            let s = (c[l] & 7) as u32;
            let v = if WIDE {
                let a = p.cast::<u64>().read_unaligned();
                let b = p.add(8).cast::<u8>().read() as u64;
                // 64 bits starting at bit s: (a >> s) | (b << (64 - s)); s = 0 -> b contributes nothing
                let x = (a >> s) | ((b << 1) << (63 - s));
                // bzhi leaves the value untouched for w >= 64
                core::arch::x86_64::_bzhi_u64(x, w)
            } else {
                core::arch::x86_64::_bzhi_u64(p.cast::<u64>().read_unaligned() >> s, w)
            };
            *dst.add(i + l) = T::from_u64((*lo.add(id)).wrapping_add(v));
            c[l] += w as usize;
        }
        i += 4;
    }
    tail::<T>(ids, full, &mut c, bits, t, dst);
}
