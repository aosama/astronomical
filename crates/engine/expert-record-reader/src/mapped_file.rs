//! Safe read-only `MAP_PRIVATE` file mapping with sampled `mincore` residency
//! checks so streamed dense layers copy directly from `macos_file_cache` at
//! ~100 GB/s when warm while falling back cleanly to parallel `preadv` when
//! pages are cold on storage (issue #2570).

use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;

/// Safe read-only private memory mapping of an immutable model shard file.
///
/// Pages remain clean, pageable file-backed mappings owned by the OS file
/// cache (`macos_file_cache`), consuming zero wired memory and zero MLX
/// active memory.
pub struct MappedReadOnlyFile {
    base_address: *const u8,
    byte_length: usize,
}

// SAFETY: `MappedReadOnlyFile` maps an immutable file read-only (`PROT_READ`)
// for the lifetime of `self`, so sharing immutable byte slices across threads
// is race-free.
unsafe impl Send for MappedReadOnlyFile {}
// SAFETY: as above; only immutable read access is exposed.
unsafe impl Sync for MappedReadOnlyFile {}

impl MappedReadOnlyFile {
    /// Maps `file` read-only with `MAP_PRIVATE`. Returns `Ok(None)` when the
    /// file is empty.
    pub fn map(file: &File) -> io::Result<Option<Self>> {
        let file_length = file.metadata()?.len();
        if file_length == 0 {
            return Ok(None);
        }
        let byte_length = usize::try_from(file_length).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "shard file length exceeds process address space",
            )
        })?;
        // SAFETY: `file` is a valid live file descriptor; `PROT_READ |
        // MAP_PRIVATE` creates a read-only private mapping whose lifetime is
        // tied to `Self::drop`.
        let mapped_pointer = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                byte_length,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if mapped_pointer == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Some(Self {
            base_address: mapped_pointer.cast(),
            byte_length,
        }))
    }

    /// Total mapped byte length of the shard file.
    #[must_use]
    pub const fn byte_length(&self) -> usize {
        self.byte_length
    }

    /// Returns an immutable slice of `byte_count` bytes starting at
    /// `file_offset`, or `None` if the range extends past the mapped file.
    #[must_use]
    pub fn slice_at(&self, file_offset: u64, byte_count: usize) -> Option<&[u8]> {
        let start = usize::try_from(file_offset).ok()?;
        let end = start.checked_add(byte_count)?;
        if end > self.byte_length {
            return None;
        }
        // SAFETY: `start..end` lies strictly within `0..self.byte_length`, and
        // the read-only mapping stays alive for `&self`.
        Some(unsafe { std::slice::from_raw_parts(self.base_address.add(start), byte_count) })
    }

    /// Checks whether the page containing `file_offset` is currently resident
    /// in `macos_file_cache` (kernel page residency via `mincore(2)`). Returns
    /// `false` if `file_offset` is out of bounds or the page is cold on
    /// storage.
    #[must_use]
    pub fn is_page_resident(&self, file_offset: u64) -> bool {
        let Ok(offset) = usize::try_from(file_offset) else {
            return false;
        };
        if offset >= self.byte_length {
            return false;
        }
        let page_size = os_page_size();
        let aligned_offset = offset & !(page_size - 1);
        let probe_length = (self.byte_length - aligned_offset).min(page_size);
        if probe_length == 0 {
            return false;
        }
        #[cfg(target_os = "macos")]
        let mut residency_flag: libc::c_char = 0;
        #[cfg(not(target_os = "macos"))]
        let mut residency_flag: libc::c_uchar = 0;
        // SAFETY: `aligned_offset` is page-aligned within the live mapping,
        // `probe_length <= page_size`, and `residency_flag` holds one page's
        // residency byte.
        let status = unsafe {
            libc::mincore(
                self.base_address.add(aligned_offset).cast_mut().cast(),
                probe_length,
                &mut residency_flag,
            )
        };
        status == 0 && (residency_flag & 1) != 0
    }
}

impl Drop for MappedReadOnlyFile {
    fn drop(&mut self) {
        // SAFETY: `base_address` and `byte_length` came directly from a
        // successful `mmap` in `MappedReadOnlyFile::map` and are unmapped once.
        unsafe {
            libc::munmap(self.base_address.cast_mut().cast(), self.byte_length);
        }
    }
}

fn os_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
    let raw_page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(raw_page_size)
        .ok()
        .filter(|&size| size > 0 && size.is_power_of_two())
        .unwrap_or(4096)
}
