//! Reads the fresh Mac's account details without ever printing them.
//!
//! The file is `KEY=value` lines, and a value may hold spaces without quotes
//! (a full name such as `Fresh Tester`), so it is read line by line, never
//! handed to a shell: `source` would run the second word of that name as a
//! command.

use std::path::{Path, PathBuf};

/// Where the account file lives, relative to the home folder. The values in
/// it were chosen for a throwaway test Mac and are kept out of the repository.
pub(crate) const ACCOUNT_FILE_RELATIVE_PATH: &str =
    ".config/astronomical-vm-testing/fresh-mac-golden.env";

/// The account file's place under `home_folder`.
pub(crate) fn account_file_path(home_folder: &Path) -> PathBuf {
    home_folder.join(ACCOUNT_FILE_RELATIVE_PATH)
}

/// The value of `account_key` in the file's text, or None when the key is
/// absent or empty. Only the first `=` splits, so a password may contain one.
pub(crate) fn account_value(account_file_text: &str, account_key: &str) -> Option<String> {
    for account_line in account_file_text.lines() {
        let Some((line_key, line_value)) = account_line.split_once('=') else {
            continue;
        };
        if line_key.trim() == account_key && !line_value.is_empty() {
            return Some(line_value.to_owned());
        }
    }
    None
}

/// Reads `account_key` from the account file. The error names the key and the
/// file, never a value.
pub(crate) fn read_account_value(home_folder: &Path, account_key: &str) -> Result<String, String> {
    let account_path = account_file_path(home_folder);
    let account_file_text = match std::fs::read_to_string(&account_path) {
        Ok(account_file_text) => account_file_text,
        Err(read_error) => {
            return Err(format!(
                "cannot read the fresh Mac account file {}: {read_error}",
                account_path.display()
            ));
        }
    };
    match account_value(&account_file_text, account_key) {
        Some(found_value) => Ok(found_value),
        None => Err(format!(
            "the fresh Mac account file has no value for {account_key}; expected a line {account_key}=..."
        )),
    }
}

#[cfg(test)]
#[path = "account_file_tests.rs"]
mod account_file_tests;
