//! macOS APFS-aware volume free-space lookup for model downloads (#3710).
//!
//! POSIX `statvfs` (`fs4::available_space`) reports only non-purgeable free
//! blocks and ignores APFS purgeable space (Time Machine local snapshots,
//! iCloud caches, system caches) that macOS automatically reclaims on write.
//! Apple's documentation instructs apps to query
//! `kCFURLVolumeAvailableCapacityForImportantUsageKey` before user-initiated
//! downloads so the figure agrees with Finder and never falsely blocks
//! downloads on a volume with hundreds of gigabytes of reclaimable space.

use std::ffi::{c_ulong, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::NonNull;

type CFAllocatorRef = *const c_void;
type CFURLRef = *const c_void;
type CFStringRef = *const c_void;
type CFNumberRef = *const c_void;
type CFErrorRef = *const c_void;
type CFIndex = isize;
type CFNumberType = CFIndex;
type CFTypeID = c_ulong;
type Boolean = u8;

/// CoreFoundation `kCFNumberSInt64Type` from `<CoreFoundation/CFNumber.h>`.
const CF_NUMBER_SINT64_TYPE: CFNumberType = 4;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFURLVolumeAvailableCapacityForImportantUsageKey: CFStringRef;

    fn CFURLCreateFromFileSystemRepresentation(
        allocator: CFAllocatorRef,
        buffer: *const u8,
        buf_len: CFIndex,
        is_directory: Boolean,
    ) -> CFURLRef;

    fn CFURLCopyResourcePropertyForKey(
        url: CFURLRef,
        key: CFStringRef,
        property_value_type_ref_ptr: *mut *const c_void,
        error: *mut CFErrorRef,
    ) -> Boolean;

    fn CFGetTypeID(cf: *const c_void) -> CFTypeID;

    fn CFNumberGetTypeID() -> CFTypeID;

    fn CFNumberGetValue(
        number: CFNumberRef,
        the_type: CFNumberType,
        value_ptr: *mut c_void,
    ) -> Boolean;

    fn CFRelease(cf: *const c_void);
}

/// RAII wrapper ensuring every owned non-null CoreFoundation reference is
/// released on every exit path, including early returns.
struct OwnedCfRef(NonNull<c_void>);

impl OwnedCfRef {
    fn from_non_null(raw_ref: *const c_void) -> Option<Self> {
        NonNull::new(raw_ref.cast_mut()).map(Self)
    }

    const fn as_ptr(&self) -> *const c_void {
        self.0.as_ptr().cast_const()
    }
}

impl Drop for OwnedCfRef {
    fn drop(&mut self) {
        // SAFETY: `OwnedCfRef` holds a guaranteed non-null owned CF reference
        // returned by a CoreFoundation `Create` or `Copy` call.
        unsafe {
            CFRelease(self.as_ptr());
        }
    }
}

/// Queries macOS `kCFURLVolumeAvailableCapacityForImportantUsageKey` for an
/// existing path on the target volume, returning `None` when the filesystem
/// does not expose the property so the caller can fall back to `statvfs`.
pub(super) fn important_usage_available_space_bytes(existing_anchor_path: &Path) -> Option<u64> {
    let raw_path_bytes = existing_anchor_path.as_os_str().as_bytes();
    let path_length = CFIndex::try_from(raw_path_bytes.len()).ok()?;
    let is_directory = u8::from(existing_anchor_path.is_dir());

    // SAFETY: `raw_path_bytes` is a valid slice of `path_length` bytes;
    // passing a null allocator selects `kCFAllocatorDefault`.
    let owned_url = OwnedCfRef::from_non_null(unsafe {
        CFURLCreateFromFileSystemRepresentation(
            std::ptr::null(),
            raw_path_bytes.as_ptr(),
            path_length,
            is_directory,
        )
    })?;

    let mut raw_value: *const c_void = std::ptr::null();
    let mut raw_error: CFErrorRef = std::ptr::null();

    // SAFETY: `owned_url` is a valid `CFURLRef`, `kCFURLVolumeAvailableCapacityForImportantUsageKey`
    // is a framework constant `CFStringRef`, and both out-pointers are valid stack slots.
    let succeeded = unsafe {
        CFURLCopyResourcePropertyForKey(
            owned_url.as_ptr(),
            kCFURLVolumeAvailableCapacityForImportantUsageKey,
            &mut raw_value,
            &mut raw_error,
        )
    };
    let _owned_error = OwnedCfRef::from_non_null(raw_error);
    if succeeded == 0 {
        return None;
    }
    let owned_number = OwnedCfRef::from_non_null(raw_value)?;
    // SAFETY: `owned_number` is a valid non-null CF object returned by
    // `CFURLCopyResourcePropertyForKey`; verifying its type ID ensures
    // `CFNumberGetValue` only ever receives a genuine `CFNumberRef`.
    let is_cf_number = unsafe { CFGetTypeID(owned_number.as_ptr()) == CFNumberGetTypeID() };
    if !is_cf_number {
        return None;
    }

    let mut capacity_bytes: i64 = 0;
    // SAFETY: `owned_number` has been verified as a `CFNumberRef` and
    // `capacity_bytes` is a valid writable `i64` slot matching `CF_NUMBER_SINT64_TYPE`.
    let converted = unsafe {
        CFNumberGetValue(
            owned_number.as_ptr(),
            CF_NUMBER_SINT64_TYPE,
            (&mut capacity_bytes as *mut i64).cast::<c_void>(),
        )
    };
    if converted == 0 {
        return None;
    }
    u64::try_from(capacity_bytes).ok()
}
