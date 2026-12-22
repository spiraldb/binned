// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Pack all four remainder lanes together when SVE supplies at least four u64 lanes.

/// Same preconditions as `try_pack_pow2`, plus SVE support.
#[target_feature(enable = "sve")]
pub(in crate::simd) unsafe fn pack_sve(
    vals: &[u64],
    syms: &mut [u8],
    lanes: [*mut u8; 4],
) -> [usize; 4] {
    let vector_lanes: usize;
    // SAFETY: SVE is enabled. CNTD accesses no memory.
    unsafe {
        core::arch::asm!("cntd {n}", n = out(reg) vector_lanes,
            options(nomem, nostack, preserves_flags));
    }
    if vector_lanes < 4 {
        // SAFETY: NEON is available and the buffer preconditions are identical.
        return unsafe { super::pack_neon(vals, syms, lanes) };
    }
    let mut offsets = [0usize; 4];
    let mut buffers = [0u64; 4];
    let pairs = vals.len() / 8;
    if pairs != 0 {
        // SAFETY: VL >=256 and P0 activates exactly four u64 lanes, including on
        // wider machines. Each iteration reads eight values and writes eight
        // symbols. Four disjoint lane buffers have room for all bits plus slack.
        // Two widths <=28 and a partial byte occupy at most 63 bits.
        unsafe {
            core::arch::asm!(
                "ptrue p0.d, vl4",
                "mov z4.d, #0",
                "mov z5.d, #0",
                "ld1d {{z6.d}}, p0/z, [{lanes}]",
                "mov z7.d, #64",
                "mov z8.d, #1",
                "2:",
                "ld1d {{z0.d}}, p0/z, [{src}]",
                "add {tmp}, {src}, #32",
                "ld1d {{z1.d}}, p0/z, [{tmp}]",
                "clz z2.d, p0/m, z0.d",
                "clz z3.d, p0/m, z1.d",
                "sub z2.d, z7.d, z2.d",
                "sub z3.d, z7.d, z3.d",
                "st1b {{z2.d}}, p0, [{syms}]",
                "add {tmp}, {syms}, #4",
                "st1b {{z3.d}}, p0, [{tmp}]",
                "uqsub z2.d, z2.d, #1",
                "uqsub z3.d, z3.d, #1",
                "mov z9.d, z8.d",
                "mov z10.d, z8.d",
                "lsl z9.d, p0/m, z9.d, z2.d",
                "lsl z10.d, p0/m, z10.d, z3.d",
                "bic z0.d, z0.d, z9.d",
                "bic z1.d, z1.d, z10.d",
                "mov z9.d, z4.d",
                "and z9.d, z9.d, #7",
                "add z10.d, z9.d, z2.d",
                "lsl z0.d, p0/m, z0.d, z9.d",
                "lsl z1.d, p0/m, z1.d, z10.d",
                "orr z0.d, z0.d, z1.d",
                "orr z5.d, z5.d, z0.d",
                "lsr z10.d, z4.d, #3",
                "add z10.d, z10.d, z6.d",
                "st1d {{z5.d}}, p0, [z10.d]",
                "add z2.d, z2.d, z3.d",
                "add z4.d, z4.d, z2.d",
                "add z9.d, z9.d, z2.d",
                "and z9.d, z9.d, #0xfffffffffffffff8",
                "lsr z5.d, p0/m, z5.d, z9.d",
                "add {src}, {src}, #64",
                "add {syms}, {syms}, #8",
                "subs {pairs}, {pairs}, #1",
                "b.ne 2b",
                "st1d {{z4.d}}, p0, [{offsets}]",
                "st1d {{z5.d}}, p0, [{buffers}]",
                src = inout(reg) vals.as_ptr() => _,
                syms = inout(reg) syms.as_mut_ptr() => _,
                pairs = inout(reg) pairs => _,
                lanes = in(reg) lanes.as_ptr(),
                offsets = in(reg) offsets.as_mut_ptr(),
                buffers = in(reg) buffers.as_mut_ptr(),
                tmp = out(reg) _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("p0") _,
                options(nostack),
            );
        }
    }
    let quad_end = vals.len() / 4 * 4;
    for i in pairs * 8..vals.len() {
        let lane = if i < quad_end { i % 4 } else { 0 };
        let sym = crate::pow2::pow2_sym(vals[i]);
        syms[i] = sym;
        let eb = usize::from(sym.saturating_sub(1));
        let delta = vals[i] & !(1 << eb);
        let shift = offsets[lane] & 7;
        let word = buffers[lane] | (delta << shift);
        // SAFETY: The caller provides capacity for the packed bits plus slack.
        unsafe {
            lanes[lane]
                .add(offsets[lane] >> 3)
                .cast::<u64>()
                .write_unaligned(word);
        }
        buffers[lane] = word >> ((shift + eb) & !7);
        offsets[lane] += eb;
    }
    offsets
}
