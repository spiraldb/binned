//! 4-lane (format v1) AVX2 / AVX-512 decoders. Best kernels per ISA.
//! Design notes: see four_lane.md next to this file.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    unsafe_op_in_unsafe_fn
)]
use super::{Kernel, Out};
use crate::{Block, Tables};
use core::any::TypeId;

pub mod avx2;
pub mod avx2w;
pub mod avx512;
pub mod common;

fn has_avx512() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vbmi")
        && std::arch::is_x86_feature_detected!("avx512vbmi2")
        && std::arch::is_x86_feature_detected!("bmi2")
}

fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2")
}

fn le16(t: &Tables) -> bool {
    t.max_ebits <= 16
}

pub fn kernels<T: Out>() -> Vec<Kernel<T>> {
    vec![
        Kernel {
            name: "BEST avx512",
            available: has_avx512,
            supports: best_sup::<T>,
            f: best512::<T>,
        },
        Kernel {
            name: "BEST avx2",
            available: has_avx2,
            supports: best_sup::<T>,
            f: best2::<T>,
        },
    ]
}

fn is<T: 'static, U: 'static>() -> bool {
    TypeId::of::<T>() == TypeId::of::<U>()
}

/// u16 outputs need fields <= 16 bits; u32/u64 kernels take everything.
fn best_sup<T: Out>(t: &Tables) -> bool {
    !is::<T, u16>() || le16(t)
}

/// Best AVX-512 kernel per output type.
unsafe fn best512<T: Out>(b: &Block<'_>, dst: &mut [T]) {
    let (p, n) = (dst.as_mut_ptr(), dst.len());
    if is::<T, u16>() {
        avx512::decode_u16_v3(b, core::slice::from_raw_parts_mut(p.cast(), n))
    } else if is::<T, u32>() {
        avx512::decode_u32(b, core::slice::from_raw_parts_mut(p.cast(), n))
    } else {
        avx512::decode_u64(b, core::slice::from_raw_parts_mut(p.cast(), n))
    }
}

/// Best AVX2 (+BMI2) kernel per output type; the scalar BMI2 loop where gathers would dominate.
unsafe fn best2<T: Out>(b: &Block<'_>, dst: &mut [T]) {
    let (p, n) = (dst.as_mut_ptr(), dst.len());
    if is::<T, u16>() {
        avx2::decode_u16_v2(b, core::slice::from_raw_parts_mut(p.cast(), n))
    } else if avx2w::prefer_scalar(b.t, is::<T, u64>()) {
        scalar4_k::<T>(b, dst)
    } else if is::<T, u32>() {
        avx2w::decode_u32(b, core::slice::from_raw_parts_mut(p.cast(), n))
    } else {
        avx2w::decode_u64(b, core::slice::from_raw_parts_mut(p.cast(), n))
    }
}

unsafe fn scalar4_k<T: Out>(b: &Block<'_>, dst: &mut [T]) {
    if b.t.max_ebits > 57 {
        common::scalar4::<T, true>(b.ids, b.lane_offs, b.bits.as_ptr(), b.t, dst.as_mut_ptr())
    } else {
        common::scalar4::<T, false>(b.ids, b.lane_offs, b.bits.as_ptr(), b.t, dst.as_mut_ptr())
    }
}
