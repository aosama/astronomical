//! macOS `F_NOCACHE` file-descriptor helper for storage reads that should bypass
//! `macos_file_cache` (such as scattered 4 KiB n-gram table lookups, #3175).

use std::fs::File;
use std::io;

/// Requests that reads on `file` bypass `macos_file_cache` so random lookups
/// into multi-gigabyte storage-resident tables do not evict unified memory.
///
/// On macOS, `F_NOCACHE` applies to the underlying open file description
/// (`struct fileglob`), so callers sharing a descriptor with cached readers
/// should first obtain an independent open file description via
/// [`open_independent_direct_read_file_bypassing_macos_file_cache`].
///
/// On non-macOS platforms this is a no-op returning `Ok(())`.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub fn enable_direct_storage_read_bypassing_macos_file_cache(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;

    // SAFETY: `file` is a live file descriptor owned by the caller, and
    // `fcntl(fd, F_NOCACHE, 1)` takes a single `c_int` flag without pointers.
    let status = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1 as libc::c_int) };
    if status == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// No-op on non-macOS platforms where `F_NOCACHE` does not exist.
#[cfg(not(target_os = "macos"))]
pub fn enable_direct_storage_read_bypassing_macos_file_cache(_file: &File) -> io::Result<()> {
    Ok(())
}

/// Opens a fresh independent open file description for the same regular file as
/// `source_file` and enables `F_NOCACHE` on the new description only.
///
/// Re-opening by resolved path (verified against `(st_dev, st_ino)`) avoids
/// leaking `F_NOCACHE` onto a shared `struct fileglob` created by `try_clone`
/// (`dup`), which would otherwise strip `macos_file_cache` from non-n-gram
/// tensors stored in the same safetensors shard (#3175).
#[cfg(target_os = "macos")]
pub fn open_independent_direct_read_file_bypassing_macos_file_cache(
    source_file: &File,
) -> io::Result<File> {
    use std::os::unix::fs::MetadataExt;

    let resolved_path = resolve_open_file_path_macos(source_file)?;
    let expected_meta = source_file.metadata()?;
    let independent_file = File::open(&resolved_path)?;
    let opened_meta = independent_file.metadata()?;
    if opened_meta.dev() != expected_meta.dev() || opened_meta.ino() != expected_meta.ino() {
        return Err(io::Error::other(
            "re-opened shard path no longer matches validated file identity",
        ));
    }
    enable_direct_storage_read_bypassing_macos_file_cache(&independent_file)?;
    Ok(independent_file)
}

/// Duplicates `source_file` on non-macOS platforms where `F_NOCACHE` is a no-op.
#[cfg(not(target_os = "macos"))]
pub fn open_independent_direct_read_file_bypassing_macos_file_cache(
    source_file: &File,
) -> io::Result<File> {
    source_file.try_clone()
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn resolve_open_file_path_macos(file: &File) -> io::Result<std::path::PathBuf> {
    use std::ffi::CStr;
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;

    let mut path_bytes = [0_u8; libc::MAXPATHLEN as usize];
    // SAFETY: `file` is a live descriptor and `path_bytes` is a writable buffer
    // of `MAXPATHLEN` bytes as required by macOS `fcntl(F_GETPATH)`.
    let status = unsafe {
        libc::fcntl(
            file.as_raw_fd(),
            libc::F_GETPATH,
            path_bytes.as_mut_ptr().cast::<libc::c_char>(),
        )
    };
    if status == -1 {
        return Err(io::Error::last_os_error());
    }
    let c_path = CStr::from_bytes_until_nul(&path_bytes)
        .map_err(|_| io::Error::other("F_GETPATH returned an unterminated path buffer"))?;
    Ok(std::path::PathBuf::from(std::ffi::OsStr::from_bytes(
        c_path.to_bytes(),
    )))
}

#[cfg(test)]
mod macos_nocache_tests {
    use std::fs::File;
    use std::io::{Read, Write};

    use super::{
        enable_direct_storage_read_bypassing_macos_file_cache,
        open_independent_direct_read_file_bypassing_macos_file_cache,
    };

    #[test]
    fn should_enable_direct_storage_read_bypass_on_regular_file() {
        let mut probe_file = tempfile::NamedTempFile::new().expect("temp file creates");
        probe_file.write_all(b"ngram-payload").expect("write");
        let reopened = File::open(probe_file.path()).expect("temp file opens");
        enable_direct_storage_read_bypassing_macos_file_cache(&reopened)
            .expect("F_NOCACHE succeeds on a regular file");
    }

    #[test]
    fn should_open_independent_direct_read_descriptor_with_identical_contents() {
        let mut probe_file = tempfile::NamedTempFile::new().expect("temp file creates");
        probe_file.write_all(b"isolated-fileglob").expect("write");
        let shared_reader = File::open(probe_file.path()).expect("temp file opens");
        let mut independent_reader =
            open_independent_direct_read_file_bypassing_macos_file_cache(&shared_reader)
                .expect("independent direct read descriptor opens");
        let mut payload = Vec::new();
        independent_reader
            .read_to_end(&mut payload)
            .expect("read succeeds");
        assert_eq!(payload, b"isolated-fileglob");
    }

    #[test]
    fn should_handle_empty_regular_file_without_error() {
        let empty_file = tempfile::NamedTempFile::new().expect("empty file creates");
        let reopened = File::open(empty_file.path()).expect("empty file opens");
        let independent = open_independent_direct_read_file_bypassing_macos_file_cache(&reopened)
            .expect("F_NOCACHE succeeds on empty regular file");
        assert_eq!(independent.metadata().expect("meta").len(), 0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn should_reject_unlinked_or_replaced_file_when_opening_independent_direct_read_descriptor() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("shard.bin");
        std::fs::write(&path, b"original-shard").expect("write original");
        let original_file = File::open(&path).expect("open original");
        // Unlink and recreate a different inode at the same path so the
        // `(st_dev, st_ino)` identity guard rejects the re-open.
        std::fs::remove_file(&path).expect("remove original");
        std::fs::write(&path, b"replaced-shard").expect("write replacement");
        let outcome = open_independent_direct_read_file_bypassing_macos_file_cache(&original_file);
        assert!(
            outcome.is_err(),
            "independent direct-read open must reject an unlinked or replaced inode"
        );
    }
}
