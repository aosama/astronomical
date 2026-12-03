//! A line every five seconds while one long step runs (a Core ML compile, a
//! long prediction), with the time spent and the time left against an
//! expected duration, so a journey never goes quiet.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const PROGRESS_INTERVAL: Duration = Duration::from_secs(5);
const STOP_CHECK_INTERVAL: Duration = Duration::from_millis(100);

/// Prints until dropped.
pub(crate) struct ProgressTicker {
    should_stop: Arc<AtomicBool>,
    ticker_thread: Option<JoinHandle<()>>,
}

impl ProgressTicker {
    pub(crate) fn start(step_label: &str, expected_duration: Duration) -> Self {
        let should_stop = Arc::new(AtomicBool::new(false));
        let thread_should_stop = Arc::clone(&should_stop);
        let thread_step_label = step_label.to_owned();
        // A thread needs its body as a closure; the work itself is a named fn.
        let ticker_thread = std::thread::spawn(move || {
            print_until_stopped(&thread_step_label, expected_duration, &thread_should_stop);
        });
        Self {
            should_stop,
            ticker_thread: Some(ticker_thread),
        }
    }
}

fn print_until_stopped(step_label: &str, expected_duration: Duration, should_stop: &AtomicBool) {
    let started_at = Instant::now();
    let mut last_line_at = started_at;
    while !should_stop.load(Ordering::Relaxed) {
        std::thread::sleep(STOP_CHECK_INTERVAL);
        if last_line_at.elapsed() < PROGRESS_INTERVAL {
            continue;
        }
        last_line_at = Instant::now();
        let elapsed = started_at.elapsed();
        // A zero expectation would divide by zero; it reads as "already due".
        let expected_seconds = expected_duration.as_secs_f64().max(f64::MIN_POSITIVE);
        let percent = (elapsed.as_secs_f64() * 100.0 / expected_seconds).min(99.0);
        let left_seconds = expected_duration.saturating_sub(elapsed).as_secs();
        eprintln!(
            "[progress] {step_label}: {:.0} s spent, about {percent:.0}% of the expected time, about {left_seconds} s left",
            elapsed.as_secs_f64()
        );
    }
}

impl Drop for ProgressTicker {
    fn drop(&mut self) {
        self.should_stop.store(true, Ordering::Relaxed);
        if let Some(ticker_thread) = self.ticker_thread.take() {
            let _ = ticker_thread.join();
        }
    }
}
