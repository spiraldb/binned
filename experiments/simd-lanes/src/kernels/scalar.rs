//! Portable reference decoder for any lane count, and the binned crate's 4-lane decoder.
use super::Out;
use crate::Block;

#[inline(always)]
fn word(bits: &[u8], c: usize) -> u64 {
    let b = c >> 3;
    (u128::from_le_bytes(bits[b..b + 16].try_into().unwrap()) >> (c & 7)) as u64
}

pub unsafe fn decode<T: Out, const L: usize>(b: &Block<'_>, dst: &mut [T]) {
    let t = b.t;
    let mut cur: [usize; L] = core::array::from_fn(|l| b.lane_offs[l] as usize * 8);
    let full = b.ids.len() / L * L;
    let get = |c: usize, id: u8| -> u64 {
        let w = t.eb[id as usize];
        let m = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
        t.lo[id as usize].wrapping_add(word(b.bits, c) & m)
    };
    for i in 0..b.ids.len() {
        let l = if i < full { i % L } else { 0 };
        let id = b.ids[i];
        dst[i] = T::from_u64(get(cur[l], id));
        cur[l] += t.eb[id as usize] as usize;
    }
}

/// The shipping binned decoder (BMI2 on x86) into u64, then a cast pass for narrower types.
pub unsafe fn crate_baseline<T: Out>(b: &Block<'_>, dst: &mut [T]) {
    thread_local! {
        static SCRATCH: core::cell::RefCell<Vec<u64>> = const { core::cell::RefCell::new(Vec::new()) };
    }
    let t = b.t;
    let luts = binned::DecodeLuts::from_slices(&t.lo[..t.nbins], &t.eb[..t.nbins]);
    let offs: [usize; 4] = core::array::from_fn(|l| b.lane_offs[l] as usize);
    if core::any::TypeId::of::<T>() == core::any::TypeId::of::<u64>() {
        let d: &mut [u64] = unsafe { &mut *(dst as *mut [T] as *mut [u64]) };
        unsafe { binned::unpack_block_4way_u64(b.ids, offs, b.bits, &luts, t.max_ebits, d) };
        return;
    }
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        s.resize(b.ids.len(), 0);
        unsafe { binned::unpack_block_4way_u64(b.ids, offs, b.bits, &luts, t.max_ebits, &mut s) };
        for (d, &v) in dst.iter_mut().zip(s.iter()) {
            *d = T::from_u64(v);
        }
    });
}
