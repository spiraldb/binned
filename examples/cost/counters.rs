// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

#[cfg(target_os = "macos")]
pub(super) fn counters() -> Option<[u64; 2]> {
    let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: The version selects the matching buffer type. Only use it
    // after libproc reports success, and only for the current process.
    unsafe {
        if libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            info.as_mut_ptr().cast(),
        ) != 0
        {
            return None;
        }
        let info = info.assume_init();
        Some([info.ri_cycles, info.ri_instructions])
    }
}

#[cfg(not(target_os = "macos"))]
pub(super) fn counters() -> Option<[u64; 2]> {
    None
}
