//! macOS virtual-memory pressure sampling for idle GPU residency keep-alive.
//!
//! Reads `kern.memorystatus_vm_pressure_level` (defined by Apple's
//! `sys/kern_memorystatus.h`: `kVMPressureNormal = 1`, `kVMPressureWarning = 2`,
//! `kVMPressureCritical = 4`). Failing to query the sysctl returns `Warning`
//! so background keep-alive pauses safely instead of pulsing blindly under
//! unknown memory pressure.

// The workspace confines unsafe code to a few documented modules. This one
// makes one synchronous kernel `sysctlbyname` call into a uniquely writable
// local `i32`, and nothing unsafe leaves the file.
#![allow(unsafe_code)]

/// Operating-system virtual-memory pressure state observed by the worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmPressureLevel {
    Normal,
    Warning,
    Critical,
}

/// Maps the raw integer reported by `kern.memorystatus_vm_pressure_level` to a
/// typed pressure level. Negative values are treated fail-safe as `Warning`.
#[must_use]
pub const fn vm_pressure_level_from_sysctl_value(raw_level: i32) -> VmPressureLevel {
    match raw_level {
        0..=1 => VmPressureLevel::Normal,
        ..=-1 | 2..=3 => VmPressureLevel::Warning,
        _ => VmPressureLevel::Critical,
    }
}

/// Samples the current operating-system VM pressure level.
#[cfg(target_os = "macos")]
#[must_use]
pub fn read_system_vm_pressure_level() -> VmPressureLevel {
    let mut raw_level: i32 = 0;
    let mut value_byte_count = std::mem::size_of::<i32>();
    // SAFETY: the sysctl name is a NUL-terminated static literal, `raw_level`
    // is a uniquely owned `i32`, and `value_byte_count` matches its byte size.
    let status = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            (&raw mut raw_level).cast(),
            &raw mut value_byte_count,
            std::ptr::null_mut(),
            0,
        )
    };
    if status != 0 || value_byte_count != std::mem::size_of::<i32>() {
        return VmPressureLevel::Warning;
    }
    vm_pressure_level_from_sysctl_value(raw_level)
}

/// Non-macOS targets do not expose `kern.memorystatus_vm_pressure_level`.
#[cfg(not(target_os = "macos"))]
#[must_use]
pub fn read_system_vm_pressure_level() -> VmPressureLevel {
    VmPressureLevel::Normal
}

#[cfg(test)]
mod tests {
    use super::{
        VmPressureLevel, read_system_vm_pressure_level, vm_pressure_level_from_sysctl_value,
    };

    #[test]
    fn should_classify_macos_vm_pressure_sysctl_values() {
        assert_eq!(
            vm_pressure_level_from_sysctl_value(0),
            VmPressureLevel::Normal
        );
        assert_eq!(
            vm_pressure_level_from_sysctl_value(1),
            VmPressureLevel::Normal
        );
        assert_eq!(
            vm_pressure_level_from_sysctl_value(2),
            VmPressureLevel::Warning
        );
        assert_eq!(
            vm_pressure_level_from_sysctl_value(3),
            VmPressureLevel::Warning
        );
        assert_eq!(
            vm_pressure_level_from_sysctl_value(4),
            VmPressureLevel::Critical
        );
        assert_eq!(
            vm_pressure_level_from_sysctl_value(8),
            VmPressureLevel::Critical
        );
        assert_eq!(
            vm_pressure_level_from_sysctl_value(-1),
            VmPressureLevel::Warning
        );
    }

    #[test]
    fn should_sample_system_vm_pressure_level_without_panicking() {
        let level = read_system_vm_pressure_level();
        assert!(matches!(
            level,
            VmPressureLevel::Normal | VmPressureLevel::Warning | VmPressureLevel::Critical
        ));
    }
}
