//! How many bytes a directory's files hold, for the disk column of a
//! measurement.

use std::io;
use std::path::Path;

/// The summed length of every file under `directory`, links not followed.
pub(crate) fn directory_size_bytes(directory: &Path) -> io::Result<u64> {
    let mut total_bytes = 0;
    for directory_entry in std::fs::read_dir(directory)? {
        let directory_entry = directory_entry?;
        let metadata = directory_entry.metadata()?;
        if metadata.is_dir() {
            total_bytes += directory_size_bytes(&directory_entry.path())?;
        } else if metadata.is_file() {
            total_bytes += metadata.len();
        }
    }
    Ok(total_bytes)
}
