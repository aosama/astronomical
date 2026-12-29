//! TTY-aware 5-step progress bar, spinner, and smoothed overall ETA renderer for
//! `astronomical ngram` CLI commands. Interactive terminals get a live in-place Unicode
//! progress bar with braille spinner and ANSI color; piped/non-TTY streams get clean
//! ASCII newline updates with zero escape codes.

use std::time::Duration;

use ngram_database_contract::{FactCompileStatus, NgramDaemonAction, SqlExecutionOutput};

use crate::verbs::ngram::ngram_progress_parser::{
    RawProgressMetrics, classify_compile_line, classify_default_line, parse_raw_metrics,
    strip_sync_prefix,
};

const PROGRESS_BAR_WIDTH: usize = 24;
const ETA_SMOOTHING_ALPHA: f64 = 0.35;
const COMPILE_STAGE_ANCHOR_PERCENT: u8 = 18;
const MAX_IN_FLIGHT_PERCENT: u8 = 99;
const SPINNER_FRAMES: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

const ANSI_RESET: &str = "\x1b[0m";
const ANSI_ACCENT: &str = "\x1b[36m";
const ANSI_OK: &str = "\x1b[32m";
const ANSI_WARN: &str = "\x1b[33m";
const ANSI_DANGER: &str = "\x1b[31m";
const ANSI_DIM: &str = "\x1b[2m";

/// Progress interpretation mode matching the operation being executed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum NgramProgressMode {
    Compile,
    Default,
}

impl NgramProgressMode {
    pub(crate) fn for_action(action: &NgramDaemonAction) -> Self {
        match action {
            NgramDaemonAction::ContinueRefinements { .. } => Self::Compile,
            NgramDaemonAction::ExecuteSql { statement, .. } if is_compile_sql(statement) => {
                Self::Compile
            }
            _ => Self::Default,
        }
    }
}

/// Returns true when `action` may run long enough to show an immediate initial progress bar.
pub(crate) fn is_long_running_ngram_action(action: &NgramDaemonAction) -> bool {
    match action {
        NgramDaemonAction::ListModels
        | NgramDaemonAction::Describe
        | NgramDaemonAction::SelectAll
        | NgramDaemonAction::ListShards
        | NgramDaemonAction::InspectRow { .. } => false,
        NgramDaemonAction::ExecuteSql { statement, .. } => {
            let trimmed = statement.trim_start();
            !starts_with_ascii_keyword(trimmed, "SELECT")
                && !starts_with_ascii_keyword(trimmed, "DESCRIBE")
        }
        NgramDaemonAction::CreateCustomModel { .. }
        | NgramDaemonAction::ProbePhrase { .. }
        | NgramDaemonAction::Ablate { .. }
        | NgramDaemonAction::Ask { .. }
        | NgramDaemonAction::ContinueRefinements { .. } => true,
    }
}

fn is_compile_sql(statement: &str) -> bool {
    let trimmed = statement.trim_start();
    starts_with_ascii_keyword(trimmed, "INSERT") || starts_with_ascii_keyword(trimmed, "UPDATE")
}

fn starts_with_ascii_keyword(text: &str, keyword: &str) -> bool {
    text.get(..keyword.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(keyword))
        && text
            .as_bytes()
            .get(keyword.len())
            .is_none_or(|next| next.is_ascii_whitespace())
}

/// Stateful monotonic progress tracker and terminal line renderer for one CLI invocation.
pub(crate) struct NgramCliProgressTracker {
    mode: NgramProgressMode,
    is_tty: bool,
    max_percent: u8,
    saw_polish: bool,
    anchor_percent: Option<u8>,
    anchor_elapsed_secs: Option<f64>,
    smoothed_remaining_secs: Option<f64>,
    spinner_tick: usize,
    longest_visible_chars: usize,
    has_rendered: bool,
    last_percent: Option<u8>,
    last_stage_badge: &'static str,
    last_summary: String,
    last_eta_text: String,
}

impl NgramCliProgressTracker {
    pub(crate) fn new(mode: NgramProgressMode, is_tty: bool) -> Self {
        Self {
            mode,
            is_tty,
            max_percent: 0,
            saw_polish: false,
            anchor_percent: None,
            anchor_elapsed_secs: None,
            smoothed_remaining_secs: None,
            spinner_tick: 0,
            longest_visible_chars: 0,
            has_rendered: false,
            last_percent: None,
            last_stage_badge: "",
            last_summary: String::new(),
            last_eta_text: String::new(),
        }
    }

    /// Formats an immediate initial TTY progress bar for GPU/long-running operations.
    pub(crate) fn render_initial(&mut self, action: &NgramDaemonAction) -> Option<String> {
        if !self.is_tty || !is_long_running_ngram_action(action) {
            return None;
        }
        self.last_stage_badge = if self.mode == NgramProgressMode::Compile {
            "Step 1/5"
        } else {
            ""
        };
        self.last_summary = initial_action_summary(action).to_owned();
        self.has_rendered = true;
        Some(self.format_running_frame(Duration::ZERO))
    }

    /// Consumes a raw daemon progress string and returns the rendered progress line.
    pub(crate) fn on_progress_message(
        &mut self,
        raw_line: &str,
        elapsed: Duration,
    ) -> Option<String> {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let metrics = parse_raw_metrics(trimmed);
        if self.mode == NgramProgressMode::Compile {
            self.advance_compile_state(trimmed, &metrics, elapsed.as_secs_f64());
        } else if let Some((pct, summary)) = classify_default_line(trimmed, &metrics) {
            self.last_percent = pct;
            self.last_stage_badge = "";
            self.last_summary = summary;
            self.last_eta_text = metrics
                .raw_eta_seconds
                .map(|secs| format_eta_duration(secs, ""))
                .unwrap_or_default();
        } else {
            self.last_percent = metrics
                .raw_percent
                .map(|pct| pct.min(MAX_IN_FLIGHT_PERCENT));
            self.last_stage_badge = "";
            self.last_summary = strip_sync_prefix(trimmed).to_owned();
            self.last_eta_text = metrics
                .raw_eta_seconds
                .map(|secs| format_eta_duration(secs, ""))
                .unwrap_or_default();
        }
        self.spinner_tick = self.spinner_tick.wrapping_add(1);
        self.has_rendered = true;
        Some(self.format_running_frame(elapsed))
    }

    /// Advances the TTY spinner and elapsed timer between daemon updates.
    pub(crate) fn on_spinner_tick(&mut self, elapsed: Duration) -> Option<String> {
        if !self.is_tty || !self.has_rendered {
            return None;
        }
        self.spinner_tick = self.spinner_tick.wrapping_add(1);
        Some(self.format_running_frame(elapsed))
    }

    /// Formats the final completion line (ending with `\n`) if any progress was rendered.
    pub(crate) fn render_completed(
        &mut self,
        output: &SqlExecutionOutput,
        elapsed: Duration,
    ) -> Option<String> {
        if !self.has_rendered {
            return None;
        }
        let is_refining = matches!(
            output,
            SqlExecutionOutput::Mutated {
                compile_status: FactCompileStatus::Refining,
                ..
            }
        );
        let elapsed_label = format_elapsed(elapsed);
        let (symbol, color, pct, text) = if is_refining {
            (
                "!",
                ANSI_WARN,
                90_u8,
                format!(
                    "Saved — remaining phrasings can be polished with `astronomical ngram refine` ({elapsed_label})"
                ),
            )
        } else {
            ("✓", ANSI_OK, 100_u8, format!("Done in {elapsed_label}"))
        };
        Some(self.format_terminal_line(symbol, color, Some(pct), &text))
    }

    /// Formats a failure line (ending with `\n`) if any progress was rendered.
    pub(crate) fn render_failed(&mut self, elapsed: Duration) -> Option<String> {
        if !self.has_rendered {
            return None;
        }
        let text = format!("Failed after {}", format_elapsed(elapsed));
        Some(self.format_terminal_line("✗", ANSI_DANGER, self.last_percent, &text))
    }

    fn advance_compile_state(
        &mut self,
        trimmed: &str,
        metrics: &RawProgressMetrics,
        elapsed_secs: f64,
    ) {
        let Some(classified) = classify_compile_line(trimmed, metrics, self.saw_polish) else {
            self.last_summary = trimmed.to_owned();
            if let Some(secs) = metrics.raw_eta_seconds {
                self.last_eta_text = format_eta_duration(secs, "Step");
            }
            return;
        };
        if classified.enters_polish {
            self.saw_polish = true;
        }
        let monotonic = classified
            .percent
            .max(self.max_percent)
            .min(MAX_IN_FLIGHT_PERCENT);
        self.max_percent = monotonic;
        self.last_percent = Some(monotonic);
        self.last_stage_badge = classified.stage_badge;
        self.last_summary = classified.summary;
        let next_eta = self.estimate_overall_eta(
            monotonic,
            elapsed_secs,
            metrics.raw_eta_seconds,
            classified.in_compile_core,
        );
        if !next_eta.is_empty() {
            self.last_eta_text = next_eta;
        }
    }

    fn estimate_overall_eta(
        &mut self,
        current_pct: u8,
        elapsed_secs: f64,
        raw_eta_secs: Option<f64>,
        in_compile_core: bool,
    ) -> String {
        if !in_compile_core || current_pct < COMPILE_STAGE_ANCHOR_PERCENT {
            return raw_eta_secs
                .map(|secs| format_eta_duration(secs, "Step"))
                .unwrap_or_default();
        }
        let Some(anchor_pct) = self.anchor_percent else {
            self.anchor_percent = Some(current_pct);
            self.anchor_elapsed_secs = Some(elapsed_secs.max(0.0));
            return raw_eta_secs
                .map(|secs| format_eta_duration(secs, "Step"))
                .unwrap_or_default();
        };
        let progressed = current_pct.saturating_sub(anchor_pct);
        let compile_elapsed = elapsed_secs - self.anchor_elapsed_secs.unwrap_or(0.0);
        if progressed < 4 || compile_elapsed < 2.0 {
            return raw_eta_secs
                .map(|secs| format_eta_duration(secs, "Step"))
                .unwrap_or_default();
        }
        let remaining_pct = f64::from(100_u8.saturating_sub(current_pct).max(1));
        let instant = ((compile_elapsed / f64::from(progressed)) * remaining_pct).min(600.0);
        let smoothed = match self.smoothed_remaining_secs {
            Some(previous) => {
                ETA_SMOOTHING_ALPHA * instant + (1.0 - ETA_SMOOTHING_ALPHA) * previous
            }
            None => instant,
        };
        self.smoothed_remaining_secs = Some(smoothed);
        format_eta_duration(smoothed, "")
    }

    fn format_running_frame(&mut self, elapsed: Duration) -> String {
        let bar = format_bar(self.last_percent, self.spinner_tick, self.is_tty);
        let pct_label = match self.last_percent {
            Some(pct) => format!("{pct:>3}%"),
            None => " ...".to_owned(),
        };
        let stage_prefix = if self.last_stage_badge.is_empty() {
            String::new()
        } else {
            format!("{} · ", self.last_stage_badge)
        };
        let eta_suffix = if self.last_eta_text.is_empty() {
            String::new()
        } else {
            format!(" · {}", self.last_eta_text)
        };
        let elapsed_label = format_elapsed(elapsed);
        let plain_body = format!(
            "{bar} {pct_label}  {stage_prefix}{}{eta_suffix} ({elapsed_label})",
            self.last_summary
        );
        if !self.is_tty {
            return format!("{plain_body}\n");
        }
        let spinner = SPINNER_FRAMES[self.spinner_tick % SPINNER_FRAMES.len()];
        let visible_len = 2 + plain_body.chars().count();
        let padding = self.padding_for(visible_len);
        format!(
            "\r{ANSI_ACCENT}{spinner} {bar}{ANSI_RESET} {pct_label}  {stage_prefix}{}{ANSI_DIM}{eta_suffix} ({elapsed_label}){ANSI_RESET}{padding}",
            self.last_summary
        )
    }

    fn format_terminal_line(
        &mut self,
        symbol: &str,
        color: &str,
        percent: Option<u8>,
        message: &str,
    ) -> String {
        let bar = format_bar(percent, self.spinner_tick, self.is_tty);
        let pct_label = match percent {
            Some(pct) => format!("{pct:>3}%"),
            None => "    ".to_owned(),
        };
        let plain_body = format!("{symbol} {bar} {pct_label}  {message}");
        if !self.is_tty {
            return format!("{plain_body}\n");
        }
        let padding = self.padding_for(plain_body.chars().count());
        format!("\r{color}{symbol} {bar}{ANSI_RESET} {pct_label}  {message}{padding}\n")
    }

    fn padding_for(&mut self, visible_len: usize) -> String {
        if visible_len > self.longest_visible_chars {
            self.longest_visible_chars = visible_len;
        }
        " ".repeat(self.longest_visible_chars.saturating_sub(visible_len))
    }
}

fn initial_action_summary(action: &NgramDaemonAction) -> &'static str {
    match action {
        NgramDaemonAction::CreateCustomModel { .. } => "Creating custom model copy…",
        NgramDaemonAction::ContinueRefinements { .. } => "Polishing pending facts on GPU…",
        NgramDaemonAction::Ask { .. } => "Loading model and asking with no hidden hints…",
        NgramDaemonAction::ProbePhrase { .. } => "Loading model and inspecting phrase…",
        NgramDaemonAction::Ablate { .. } => "Comparing answers with memory on vs. off…",
        NgramDaemonAction::ExecuteSql { statement, .. } if is_compile_sql(statement) => {
            "Loading model onto GPU…"
        }
        _ => "Updating saved memory files…",
    }
}

fn format_bar(percent: Option<u8>, tick: usize, is_tty: bool) -> String {
    let (filled_char, empty_char) = if is_tty { ('█', '░') } else { ('#', '-') };
    let mut bar = String::with_capacity(PROGRESS_BAR_WIDTH + 2);
    bar.push('[');
    if let Some(pct) = percent {
        let filled = ((usize::from(pct.min(100)) * PROGRESS_BAR_WIDTH) + 50) / 100;
        for pos in 0..PROGRESS_BAR_WIDTH {
            bar.push(if pos < filled {
                filled_char
            } else {
                empty_char
            });
        }
    } else {
        let slug_width = 5;
        let span = PROGRESS_BAR_WIDTH - slug_width;
        let cycle = span * 2;
        let phase = tick % cycle;
        let start = if phase <= span { phase } else { cycle - phase };
        for pos in 0..PROGRESS_BAR_WIDTH {
            let inside = pos >= start && pos < start + slug_width;
            bar.push(if inside { filled_char } else { empty_char });
        }
    }
    bar.push(']');
    bar
}

pub(crate) fn format_elapsed(elapsed: Duration) -> String {
    let total_secs = elapsed.as_secs();
    format!("{}:{:02}", total_secs / 60, total_secs % 60)
}

pub(crate) fn format_eta_duration(remaining_seconds: f64, prefix_label: &str) -> String {
    if !remaining_seconds.is_finite() || remaining_seconds <= 0.0 {
        return String::new();
    }
    let rounded = remaining_seconds.round().max(1.0) as u64;
    let duration = if rounded >= 60 {
        format!("{}m {:02}s", rounded / 60, rounded % 60)
    } else {
        format!("{rounded}s")
    };
    if prefix_label.is_empty() {
        format!("~{duration} left")
    } else {
        format!("{prefix_label} ~{duration}")
    }
}
