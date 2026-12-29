//! Pure stateless parser and 5-step compile stage classifier for Qwen 4 N-gram worker
//! progress heartbeats (`[shards]`, `[bind]`, `[expressions]`, `[stage-1a/1b/1c]`,
//! `[verify]`, `[polish]`, `[locality]`, `[sync]`).

pub(crate) struct RawProgressMetrics {
    pub(crate) raw_percent: Option<u8>,
    pub(crate) step_fraction: Option<(usize, usize)>,
    pub(crate) raw_eta_seconds: Option<f64>,
    pub(crate) mean_prob_pct: Option<String>,
    pub(crate) worst_tok_pct: Option<String>,
}

pub(crate) struct ClassifiedStage {
    pub(crate) percent: u8,
    pub(crate) stage_badge: &'static str,
    pub(crate) summary: String,
    pub(crate) in_compile_core: bool,
    pub(crate) enters_polish: bool,
}

pub(crate) fn parse_raw_metrics(text: &str) -> RawProgressMetrics {
    let mut raw_percent = None;
    if let Some(bracket_end) = text.find(']')
        && text.starts_with('[')
    {
        raw_percent = extract_percent_number(&text[1..bracket_end]);
    }
    let step_fraction = extract_step_fraction(text);
    if raw_percent.is_none()
        && let Some((current, total)) = step_fraction
        && total > 0
    {
        let pct = ((current.saturating_mul(100) + total / 2) / total).min(100);
        raw_percent = u8::try_from(pct).ok();
    }
    RawProgressMetrics {
        raw_percent,
        step_fraction,
        raw_eta_seconds: extract_eta_seconds(text),
        mean_prob_pct: extract_named_percent(text, "mean_prob="),
        worst_tok_pct: extract_named_percent(text, "worst_tok="),
    }
}

pub(crate) fn classify_compile_line(
    text: &str,
    metrics: &RawProgressMetrics,
    saw_polish: bool,
) -> Option<ClassifiedStage> {
    classify_load_or_expression(text, metrics)
        .or_else(|| classify_optimization(text, metrics, saw_polish))
        .or_else(|| classify_verify_or_finalize(text, metrics, saw_polish))
}

pub(crate) fn classify_default_line(
    text: &str,
    metrics: &RawProgressMetrics,
) -> Option<(Option<u8>, String)> {
    if text.starts_with("[shards") {
        let note = extract_after_prefix(text, "Mapped shard ")
            .map(|frac| format!("reading file {frac}"))
            .unwrap_or_else(|| "reading model files".to_owned());
        let scaled = interpolate(10, 75, metrics.raw_percent);
        return Some((Some(scaled), format!("Loading model — {note}")));
    }
    if text.starts_with("[bind") {
        let note = extract_after_prefix(text, "Bound ")
            .map(|frac| format!("preparing layer {frac}"))
            .unwrap_or_else(|| "preparing layers".to_owned());
        let scaled = interpolate(75, 90, metrics.raw_percent);
        return Some((Some(scaled), format!("Loading model — {note}")));
    }
    if text.starts_with("[sync") {
        return Some((Some(95), strip_sync_prefix(text).to_owned()));
    }
    None
}

pub(crate) fn strip_sync_prefix(text: &str) -> &str {
    if text.starts_with("[sync")
        && let Some(end) = text.find(']')
    {
        return text[end + 1..].trim_start();
    }
    text
}

fn extract_percent_number(header: &str) -> Option<u8> {
    let pct_pos = header.find('%')?;
    let digits: String = header[..pct_pos]
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect::<Vec<char>>()
        .into_iter()
        .rev()
        .collect();
    digits.parse::<u8>().ok().map(|value| value.min(100))
}

fn extract_step_fraction(text: &str) -> Option<(usize, usize)> {
    for keyword in ["Step ", "verify "] {
        if let Some(pos) = text.find(keyword) {
            let after = &text[pos + keyword.len()..];
            let token = after.split_whitespace().next()?;
            let (left, right) = token.split_once('/')?;
            let right_clean = right.trim_end_matches(|ch: char| !ch.is_ascii_digit());
            if let (Ok(current), Ok(total)) = (left.parse::<usize>(), right_clean.parse::<usize>())
            {
                return Some((current, total));
            }
        }
    }
    None
}

fn extract_eta_seconds(text: &str) -> Option<f64> {
    let pos = text.find("ETA ")?;
    let after = &text[pos + 4..];
    let end = after.find('s')?;
    after[..end].parse::<f64>().ok()
}

fn extract_named_percent(text: &str, key: &str) -> Option<String> {
    let pos = text.find(key)?;
    let after = &text[pos + key.len()..];
    let end = after.find('%')?;
    let value = &after[..end];
    if value.chars().all(|ch| ch.is_ascii_digit() || ch == '.') && !value.is_empty() {
        Some(value.to_owned())
    } else {
        None
    }
}

fn classify_load_or_expression(
    text: &str,
    metrics: &RawProgressMetrics,
) -> Option<ClassifiedStage> {
    if text.starts_with("Preparing Qwen 4") {
        return Some(stage(
            2,
            "Step 1/5",
            "Loading model onto GPU…".to_owned(),
            false,
            false,
        ));
    }
    if text.starts_with("[shards") {
        let note = extract_after_prefix(text, "Mapped shard ")
            .map(|frac| format!("reading file {frac}"))
            .unwrap_or_else(|| "reading model files".to_owned());
        return Some(stage(
            interpolate(2, 8, metrics.raw_percent),
            "Step 1/5",
            format!("Loading model — {note}"),
            false,
            false,
        ));
    }
    if text.starts_with("[bind") {
        let note = extract_after_prefix(text, "Bound ")
            .map(|frac| format!("preparing layer {frac}"))
            .unwrap_or_else(|| "preparing layers".to_owned());
        return Some(stage(
            interpolate(8, 12, metrics.raw_percent),
            "Step 1/5",
            format!("Loading model — {note}"),
            false,
            false,
        ));
    }
    if let Some(rest) = text.strip_prefix("[expressions]") {
        let detail = rest.trim();
        let is_generating = detail.starts_with("Generating natural question paraphrases");
        let summary = if is_generating {
            "Writing practice questions to test recall…".to_owned()
        } else {
            format!("Practice questions ready — {detail}")
        };
        return Some(stage(
            if is_generating { 14 } else { 18 },
            "Step 2/5",
            summary,
            !is_generating,
            false,
        ));
    }
    None
}

fn classify_optimization(
    text: &str,
    metrics: &RawProgressMetrics,
    saw_polish: bool,
) -> Option<ClassifiedStage> {
    let suffix = format_quality_suffix(metrics);
    if text.starts_with("[stage-1a warmup") {
        return Some(stage(
            interpolate(18, 34, metrics.raw_percent),
            "Step 3/5",
            format!("Teaching model — initial pass{suffix}"),
            true,
            false,
        ));
    }
    if text.starts_with("[stage-1a joint") {
        return Some(stage(
            interpolate(34, 58, metrics.raw_percent),
            "Step 3/5",
            format!("Teaching across different phrasings{suffix}"),
            true,
            false,
        ));
    }
    if text.starts_with("[stage-1a delta") {
        return Some(stage(
            interpolate(18, 58, metrics.raw_percent),
            "Step 3/5",
            format!("Teaching model{suffix}"),
            true,
            false,
        ));
    }
    if text.starts_with("[stage-1a done]") {
        return Some(stage(
            58,
            "Step 3/5",
            "Memory update ready; placing into storage rows…".to_owned(),
            true,
            false,
        ));
    }
    if text.starts_with("[stage-1b allocate]") {
        return Some(stage(
            60,
            "Step 3/5",
            "Placed fact into memory rows".to_owned(),
            true,
            false,
        ));
    }
    if text.starts_with("[stage-1c") {
        return Some(stage(
            interpolate(60, 72, metrics.raw_percent),
            "Step 3/5",
            format!("Packing into compact memory rows{suffix}"),
            true,
            false,
        ));
    }
    if text.starts_with("[compile ") {
        let (start, end, badge, label) = if saw_polish {
            (84, 92, "Step 4/5", "Polishing missed phrasings")
        } else {
            (18, 72, "Step 3/5", "Teaching model")
        };
        return Some(stage(
            interpolate(start, end, metrics.raw_percent),
            badge,
            format!("{label}{suffix}"),
            true,
            false,
        ));
    }
    None
}

fn classify_verify_or_finalize(
    text: &str,
    metrics: &RawProgressMetrics,
    saw_polish: bool,
) -> Option<ClassifiedStage> {
    if text.starts_with("[verify ") {
        let verdict = if text.contains(" PASS]") {
            " · Pass"
        } else if text.contains(" FAIL]") {
            " · Needs polish"
        } else {
            ""
        };
        let count_note = match metrics.step_fraction {
            Some((cur, total)) => format!(" ({cur}/{total}{verdict})"),
            None => String::new(),
        };
        let (start, end) = if saw_polish { (88, 95) } else { (72, 82) };
        return Some(stage(
            interpolate(start, end, metrics.raw_percent),
            "Step 4/5",
            format!("Testing recall{count_note}"),
            true,
            false,
        ));
    }
    if text.starts_with("[polish") || text.starts_with("[refine]") {
        let pct = if text.starts_with("[polish stage-2]") {
            83
        } else {
            84
        };
        return Some(stage(
            pct,
            "Step 4/5",
            "Polishing phrasings that missed on the first test…".to_owned(),
            true,
            true,
        ));
    }
    if text.starts_with("[locality]") {
        return Some(stage(
            96,
            "Step 5/5",
            "Checking that previously saved facts still work".to_owned(),
            true,
            false,
        ));
    }
    if text.starts_with("[sync") || text.contains("refreshing serving") {
        return Some(stage(
            98,
            "Step 5/5",
            "Refreshing model and prompt cache for Chat…".to_owned(),
            true,
            false,
        ));
    }
    None
}

fn stage(
    percent: u8,
    stage_badge: &'static str,
    summary: String,
    in_compile_core: bool,
    enters_polish: bool,
) -> ClassifiedStage {
    ClassifiedStage {
        percent,
        stage_badge,
        summary,
        in_compile_core,
        enters_polish,
    }
}

fn interpolate(start: u8, end: u8, local_pct: Option<u8>) -> u8 {
    let local = u16::from(local_pct.unwrap_or(0).min(100));
    let span = u16::from(end.saturating_sub(start));
    start.saturating_add(((span * local + 50) / 100) as u8)
}

fn format_quality_suffix(metrics: &RawProgressMetrics) -> String {
    let mut parts = Vec::new();
    if let Some((cur, total)) = metrics.step_fraction {
        parts.push(format!("step {cur}/{total}"));
    }
    if let Some(mean) = metrics.mean_prob_pct.as_deref() {
        parts.push(format!("confidence {mean}%"));
    }
    if let Some(worst) = metrics.worst_tok_pct.as_deref() {
        parts.push(format!("weakest word {worst}%"));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(" ({})", parts.join(" · "))
    }
}

fn extract_after_prefix<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let pos = text.find(prefix)?;
    text[pos + prefix.len()..].split_whitespace().next()
}
