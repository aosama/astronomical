//! `cargo xtask keep-model-cold MODEL_ID [--seconds N]` — keeps one
//! Development model's weight files out of the `macos_file_cache` for N
//! seconds (120 unless named), so a reply taken by hand under a memory limit,
//! such as the one an Observatory screenshot for the website shows, is
//! measured the way `measure-speed` measures a limited case.

use std::path::Path;
use std::time::{Duration, Instant};

use super::cold_macos_file_cache::{ColdMacosFileCache, development_model_directory};

const STATUS_PREFIX: &str = "[keep-model-cold]";
const DEFAULT_COLD_SECONDS: u64 = 120;
/// Progress and time left are printed this often.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(5);

/// The model to keep cold and for how long.
#[derive(Debug, PartialEq, Eq)]
pub struct KeepModelColdOptions {
    pub model_id: String,
    pub cold_seconds: u64,
}

impl KeepModelColdOptions {
    pub fn parse(arguments: &[String]) -> Result<Self, String> {
        let mut model_id = None;
        let mut cold_seconds = DEFAULT_COLD_SECONDS;
        let mut remaining_arguments = arguments.iter();
        while let Some(argument) = remaining_arguments.next() {
            if argument == "--seconds" {
                let seconds_text = remaining_arguments
                    .next()
                    .ok_or("--seconds needs a number of seconds")?;
                cold_seconds = seconds_text
                    .parse()
                    .ok()
                    .filter(|seconds| *seconds > 0)
                    .ok_or_else(|| {
                        format!("--seconds takes a whole number above 0, not {seconds_text}")
                    })?;
            } else if argument.starts_with("--") || model_id.is_some() {
                return Err(format!(
                    "unexpected argument {argument}; usage: keep-model-cold MODEL_ID [--seconds N]"
                ));
            } else {
                model_id = Some(argument.clone());
            }
        }
        let model_id = model_id.ok_or("keep-model-cold needs a MODEL_ID")?;
        Ok(Self {
            model_id,
            cold_seconds,
        })
    }
}

pub fn run(arguments: &[String]) -> Result<(), String> {
    let keep_model_cold_options = KeepModelColdOptions::parse(arguments)?;
    let home_directory = std::env::var_os("HOME")
        .ok_or("HOME is not set, so the Development models folder cannot be found")?;
    let model_directory = development_model_directory(
        Path::new(&home_directory),
        &keep_model_cold_options.model_id,
    )
    .ok_or_else(|| {
        format!(
            "{} is not in the Development models folder",
            keep_model_cold_options.model_id
        )
    })?;
    let cold_macos_file_cache = ColdMacosFileCache::start(&model_directory)?;
    let cold_duration = Duration::from_secs(keep_model_cold_options.cold_seconds);
    let started_at = Instant::now();
    println!(
        "{STATUS_PREFIX} status=start model={} seconds={}",
        keep_model_cold_options.model_id, keep_model_cold_options.cold_seconds
    );
    while started_at.elapsed() < cold_duration {
        std::thread::sleep(
            PROGRESS_INTERVAL.min(cold_duration.saturating_sub(started_at.elapsed())),
        );
        let elapsed = started_at.elapsed().min(cold_duration);
        println!(
            "{STATUS_PREFIX} status=cold percent={} seconds_left={}",
            elapsed.as_secs() * 100 / keep_model_cold_options.cold_seconds,
            cold_duration
                .saturating_sub(elapsed)
                .as_millis()
                .div_ceil(1000)
        );
    }
    println!(
        "{STATUS_PREFIX} status=success sweeps={}",
        cold_macos_file_cache.finish()
    );
    Ok(())
}

#[cfg(test)]
#[path = "keep_model_cold_tests.rs"]
mod keep_model_cold_tests;
