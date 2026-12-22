//! The one argument the write-or-check commands take: none to write, or
//! `--check` to change nothing and fail on a difference. `site-layout`,
//! `skill-site` and `shared-palette` share it, so each reads it the same way.

/// Whether `arguments` asks for a check only; anything but nothing or a lone
/// `--check` is refused with the command's `usage`.
pub(crate) fn is_check_only(arguments: &[String], usage: &str) -> Result<bool, String> {
    match arguments {
        [] => Ok(false),
        [check_flag] if check_flag == "--check" => Ok(true),
        _ => Err(usage.to_owned()),
    }
}
