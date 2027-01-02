//! Pure-Rust UTC ISO-8601 timestamp formatting (`YYYY-MM-DDTHH:MM:SS+0000`).
//!
//! Implemented without `libc` or `unsafe` so CI and static-check crates stay
//! free of C FFI while preserving the exact timestamp format that step logs and
//! disposable-target lifecycle logs emit.

use std::time::{SystemTime, UNIX_EPOCH};

const SECONDS_PER_DAY: i64 = 86_400;
const SECONDS_PER_HOUR: i64 = 3_600;
const SECONDS_PER_MINUTE: i64 = 60;

/// Current Unix epoch time in whole seconds.
pub fn unix_epoch_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since_epoch| since_epoch.as_secs())
        .unwrap_or(0)
}

/// Formats the current wall-clock time as `YYYY-MM-DDTHH:MM:SS+0000`.
pub fn local_timestamp() -> String {
    format_utc_timestamp(unix_epoch_seconds())
}

/// Formats a Unix epoch timestamp (in seconds) as `YYYY-MM-DDTHH:MM:SS+0000`
/// using Howard Hinnant's civil-from-days algorithm.
pub fn format_utc_timestamp(epoch_seconds: u64) -> String {
    let total_seconds = i64::try_from(epoch_seconds).unwrap_or(0);
    let days_since_epoch = total_seconds.div_euclid(SECONDS_PER_DAY);
    let seconds_of_day = total_seconds.rem_euclid(SECONDS_PER_DAY);
    let (year, month, day) = civil_date_from_unix_days(days_since_epoch);
    let hour = seconds_of_day / SECONDS_PER_HOUR;
    let minute = (seconds_of_day % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE;
    let second = seconds_of_day % SECONDS_PER_MINUTE;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}+0000")
}

/// Converts days since 1970-01-01 to proleptic Gregorian `(year, month, day)`.
pub fn civil_date_from_unix_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let shifted_days = days_since_epoch + 719_468;
    let era = if shifted_days >= 0 {
        shifted_days
    } else {
        shifted_days - 146_096
    } / 146_097;
    let day_of_era = (shifted_days - era * 146_097) as u64;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year_starting_march = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let march_based_month = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * march_based_month + 2) / 5 + 1) as u32;
    let month = if march_based_month < 10 {
        march_based_month + 3
    } else {
        march_based_month - 9
    } as u32;
    let year = year_starting_march + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
#[path = "time_tests.rs"]
mod tests;
