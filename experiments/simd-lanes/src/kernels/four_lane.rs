//! 4-lane (format v1) AVX2 / AVX-512 decoders. Best kernels per ISA.
//! Design notes: see four_lane.md next to this file.
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    unsafe_op_in_unsafe_fn
)]
use super::{KFn, Kernel, Out};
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

/// Casts a kernel written for a concrete output type to the generic `KFn<T>` (T must match).
fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("bmi2")
}

fn cast<T: Out, U: Out>(f: KFn<U>) -> Option<KFn<T>> {
    if TypeId::of::<T>() == TypeId::of::<U>() {
        Some(unsafe { core::mem::transmute::<KFn<U>, KFn<T>>(f) })
    } else {
        None
    }
}

fn le16(t: &Tables) -> bool {
    t.max_ebits <= 16
}

pub fn kernels<T: Out>() -> Vec<Kernel<T>> {
    let mut v = Vec::new();
    v.push(Kernel {
        name: "BEST avx512",
        lanes: 4,
        available: has_avx512,
        supports: best_sup::<T>,
        f: best512::<T>,
    });
    v.push(Kernel {
        name: "BEST avx2",
        lanes: 4,
        available: has_avx2,
        supports: best_sup::<T>,
        f: best2::<T>,
    });
    let mut add = |name: &'static str,
                   available: fn() -> bool,
                   supports: fn(&Tables) -> bool,
                   f: Option<KFn<T>>| {
        if let Some(f) = f {
            v.push(Kernel {
                name,
                lanes: 4,
                available,
                supports,
                f,
            });
        }
    };
    add(
        "avx2 u16 v1 pshufb lane-major",
        has_avx2,
        le16,
        cast::<T, u16>(avx2::decode_u16),
    );
    add(
        "avx2 u16 v2 pipelined",
        has_avx2,
        le16,
        cast::<T, u16>(avx2::decode_u16_v2),
    );
    add(
        "avx2 u16 v3 pipelined-addr",
        has_avx2,
        le16,
        cast::<T, u16>(avx2::decode_u16_v3),
    );
    add(
        "avx2 u32 v1 qword-pairs",
        has_avx2,
        any,
        cast::<T, u32>(avx2w::decode_u32),
    );
    add(
        "avx2 u64 v1 qword-pairs",
        has_avx2,
        any,
        cast::<T, u64>(avx2w::decode_u64),
    );
    add(
        "scalar4 bmi2 (four_lane)",
        has_avx2,
        any,
        Some(scalar4_k::<T>),
    );
    add(
        "avx512 u16 v1 vpermi2b-window",
        has_avx512,
        le16,
        cast::<T, u16>(avx512::decode_u16),
    );
    add(
        "avx512 u16 v2 byte-prefix",
        has_avx512,
        le16,
        cast::<T, u16>(avx512::decode_u16_v2),
    );
    add(
        "avx512 u16 v3 pipelined",
        has_avx512,
        le16,
        cast::<T, u16>(avx512::decode_u16_v3),
    );
    add(
        "avx512 u16 v3w pipelined vpermi2w",
        has_avx512,
        le16,
        cast::<T, u16>(avx512::decode_u16_v3w),
    );
    add(
        "avx512 u32 v1 vpermt2d-funnel",
        has_avx512,
        any,
        cast::<T, u32>(avx512::decode_u32),
    );
    add(
        "avx512 u64 v1 vpermt2q-funnel",
        has_avx512,
        any,
        cast::<T, u64>(avx512::decode_u64),
    );
    v
}

fn any(_: &Tables) -> bool {
    true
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

#[allow(dead_code)]
pub(crate) fn _unused(_: &Block<'_>) {}
