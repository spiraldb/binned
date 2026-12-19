//! Kernel registry. Every kernel decodes ONE block into `dst` (len == block.ids.len()).
//! Kernels may assume: `dst.len() == ids.len()`, ids < nbins, offsets valid, 16 B slack.
//! Add new kernels to the `*_kernels()` lists; `bench` checks every one against the input.
use crate::{Block, Tables};

/// Best AVX2/AVX-512 decoders for the 4-lane (format v1) layout.
pub mod four_lane;
pub mod scalar;

pub trait Out: Copy + Default + PartialEq + core::fmt::Debug + 'static {
    fn from_u64(v: u64) -> Self;
}
impl Out for u16 {
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v as u16
    }
}
impl Out for u32 {
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v as u32
    }
}
impl Out for u64 {
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v
    }
}

pub type KFn<T> = unsafe fn(&Block<'_>, &mut [T]);

pub struct Kernel<T> {
    pub name: &'static str,
    /// Lane count of the layout this kernel reads (4 or 8).
    pub lanes: usize,
    /// Runtime CPU feature check.
    pub available: fn() -> bool,
    /// Whether the kernel handles this table (e.g. max_ebits <= 57); otherwise it is skipped.
    pub supports: fn(&Tables) -> bool,
    pub f: KFn<T>,
}

pub fn always() -> bool {
    true
}
pub fn any_table(_: &Tables) -> bool {
    true
}

macro_rules! reg {
    ($t:ty) => {{
        let mut v: Vec<Kernel<$t>> = vec![
            Kernel {
                name: "scalar",
                lanes: 4,
                available: always,
                supports: any_table,
                f: scalar::decode::<$t, 4>,
            },
            Kernel {
                name: "scalar",
                lanes: 8,
                available: always,
                supports: any_table,
                f: scalar::decode::<$t, 8>,
            },
            Kernel {
                name: "crate bmi2 (u64 + cast)",
                lanes: 4,
                available: || std::arch::is_x86_feature_detected!("bmi2"),
                supports: any_table,
                f: scalar::crate_baseline::<$t>,
            },
        ];
        // Further kernels come from `extra()`; keep names unique and descriptive.
        v.extend(extra::<$t>());
        v
    }};
}

/// Kernels contributed by the optimisers. Each module exposes `kernels<T: Out>() -> Vec<Kernel<T>>`.
fn extra<T: Out>() -> Vec<Kernel<T>> {
    four_lane::kernels::<T>()
}

pub fn u16_kernels() -> Vec<Kernel<u16>> {
    reg!(u16)
}
pub fn u32_kernels() -> Vec<Kernel<u32>> {
    reg!(u32)
}
pub fn u64_kernels() -> Vec<Kernel<u64>> {
    reg!(u64)
}
