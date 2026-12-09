//! Byte-level JSON-escape and unified-diff cue detectors, text transforms, and
//! per-shadow silence tracking for lazy shadow suffix automata.

/// Maximum byte distance between `\n-` and `\n+` to trigger unified-diff mode.
const DIFF_PAIR_WINDOW_BYTES: u32 = 256;

const SILENCE_WINDOW_ROUNDS: usize = 8;
const SILENCE_COOLDOWN_ROUNDS: usize = 16;

/// Escapes raw UTF-8 text as a JSON string body (without surrounding quotes).
#[must_use]
pub fn shadow_json_escape(raw_text: &str) -> String {
    let mut escaped = String::with_capacity(raw_text.len() + raw_text.len() / 8 + 16);
    if raw_text.is_ascii() {
        for byte in raw_text.bytes() {
            append_json_escaped_ascii_byte(byte, &mut escaped);
        }
        return escaped;
    }
    for character in raw_text.chars() {
        if character.is_ascii() {
            append_json_escaped_ascii_byte(character as u8, &mut escaped);
        } else {
            escaped.push(character);
        }
    }
    escaped
}

fn append_json_escaped_ascii_byte(byte: u8, output: &mut String) {
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    match byte {
        b'"' => output.push_str("\\\""),
        b'\\' => output.push_str("\\\\"),
        b'\n' => output.push_str("\\n"),
        b'\r' => output.push_str("\\r"),
        b'\t' => output.push_str("\\t"),
        control if control < 0x20 => {
            output.push_str("\\u00");
            output.push(HEX_DIGITS[usize::from((control >> 4) & 0x0f)] as char);
            output.push(HEX_DIGITS[usize::from(control & 0x0f)] as char);
        }
        printable => output.push(printable as char),
    }
}

/// Prefixes every line of `raw_text` with `line_prefix` (`' '`, `'-'`, or `'+'`),
/// starting with a leading newline so unified-diff BPE boundary merges match.
#[must_use]
pub fn prefix_lines_for_diff(raw_text: &str, line_prefix: char) -> String {
    if raw_text.is_empty() {
        return String::new();
    }
    let mut prefixed = String::with_capacity(raw_text.len() + raw_text.len() / 16 + 10);
    prefixed.push('\n');
    prefixed.push(line_prefix);
    let mut chars = raw_text.chars().peekable();
    while let Some(character) = chars.next() {
        prefixed.push(character);
        if character == '\n' && chars.peek().is_some() {
            prefixed.push(line_prefix);
        }
    }
    prefixed
}

#[derive(Debug, Clone, Default)]
pub(super) struct ShadowSilenceTracker {
    hit_ring: [u8; SILENCE_WINDOW_ROUNDS],
    recorded_rounds: usize,
    ring_cursor: usize,
    remaining_silent_rounds: usize,
}

impl ShadowSilenceTracker {
    pub(super) fn check_and_tick(&mut self) -> bool {
        if self.remaining_silent_rounds > 0 {
            self.remaining_silent_rounds -= 1;
            return true;
        }
        false
    }

    pub(super) fn observe(&mut self, proposed_count: usize, accepted_count: usize) {
        if proposed_count == 0 {
            return;
        }
        self.hit_ring[self.ring_cursor] = u8::from(accepted_count > 0);
        self.ring_cursor = (self.ring_cursor + 1) % SILENCE_WINDOW_ROUNDS;
        if self.recorded_rounds < SILENCE_WINDOW_ROUNDS {
            self.recorded_rounds += 1;
        }
        if self.recorded_rounds == SILENCE_WINDOW_ROUNDS {
            let mut total_hits = 0usize;
            for hit in self.hit_ring {
                total_hits += usize::from(hit);
            }
            if total_hits == 0 {
                self.remaining_silent_rounds = SILENCE_COOLDOWN_ROUNDS;
                self.hit_ring = [0; SILENCE_WINDOW_ROUNDS];
                self.recorded_rounds = 0;
                self.ring_cursor = 0;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct JsonCueDetector {
    pub(super) triggered: bool,
    pub(super) saw_json_structure: bool,
    previous_was_backslash: bool,
    pending_backslash_n: bool,
    escaped_quote_count: u8,
    recent_bytes: [u8; 4],
    recent_byte_count: usize,
}

impl JsonCueDetector {
    fn push_byte(&mut self, byte: u8, structure_only: bool) {
        if self.triggered {
            return;
        }
        push_recent_byte(&mut self.recent_bytes, &mut self.recent_byte_count, byte);
        if !self.saw_json_structure {
            self.saw_json_structure =
                matches_json_string_framing(&self.recent_bytes, self.recent_byte_count);
        }
        if structure_only {
            return;
        }
        if self.pending_backslash_n {
            self.pending_backslash_n = false;
            // Reject LaTeX macros (\nabla, \neq, \newline, ...) when outside JSON framing.
            if !byte.is_ascii_lowercase() {
                self.triggered = true;
                return;
            }
        }
        if self.previous_was_backslash {
            self.previous_was_backslash = false;
            if byte == b'n' {
                if self.saw_json_structure {
                    self.triggered = true;
                } else {
                    self.pending_backslash_n = true;
                }
            } else if byte == b'"' {
                self.escaped_quote_count = self.escaped_quote_count.saturating_add(1);
                if self.saw_json_structure || self.escaped_quote_count >= 2 {
                    self.triggered = true;
                }
            }
        } else if byte == b'\\' {
            self.previous_was_backslash = true;
        }
    }

    pub(super) fn feed_piece(&mut self, piece_bytes: &[u8], structure_only: bool) {
        let mut byte_index = 0usize;
        while byte_index < piece_bytes.len() && !self.triggered {
            let (decoded_byte, consumed) = decode_gpt2_or_raw_byte(piece_bytes, byte_index);
            self.push_byte(decoded_byte, structure_only);
            byte_index += consumed;
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct DiffCueDetector {
    pub(super) triggered: bool,
    saw_minus_header: bool,
    saw_plus_header: bool,
    bytes_seen: u32,
    last_minus_byte: u32,
    last_plus_byte: u32,
    has_minus_line: bool,
    has_plus_line: bool,
    recent_bytes: [u8; 4],
    recent_byte_count: usize,
}

impl DiffCueDetector {
    fn push_byte(&mut self, byte: u8) {
        if self.triggered {
            return;
        }
        self.bytes_seen = self.bytes_seen.saturating_add(1);
        push_recent_byte(&mut self.recent_bytes, &mut self.recent_byte_count, byte);
        self.update_line_markers();
        self.update_header_markers();
        if (self.saw_minus_header && self.saw_plus_header) || self.has_nearby_minus_plus_pair() {
            self.triggered = true;
        }
    }

    fn update_line_markers(&mut self) {
        if self.recent_byte_count < 2 {
            return;
        }
        let previous = self.recent_bytes[self.recent_byte_count - 2];
        let current = self.recent_bytes[self.recent_byte_count - 1];
        if previous == b'\n' && current == b'-' {
            self.last_minus_byte = self.bytes_seen;
            self.has_minus_line = true;
        }
        if previous == b'\n' && current == b'+' {
            self.last_plus_byte = self.bytes_seen;
            self.has_plus_line = true;
        }
    }

    fn update_header_markers(&mut self) {
        if self.recent_byte_count != 4 {
            return;
        }
        match &self.recent_bytes {
            b"@@ -" => self.triggered = true,
            b"--- " => self.saw_minus_header = true,
            b"+++ " => self.saw_plus_header = true,
            _ => {}
        }
    }

    fn has_nearby_minus_plus_pair(&self) -> bool {
        self.has_minus_line
            && self.has_plus_line
            && self.last_minus_byte.abs_diff(self.last_plus_byte) <= DIFF_PAIR_WINDOW_BYTES
    }

    pub(super) fn feed_piece(&mut self, piece_bytes: &[u8]) {
        let mut byte_index = 0usize;
        while byte_index < piece_bytes.len() && !self.triggered {
            let (decoded_byte, consumed) = decode_gpt2_or_raw_byte(piece_bytes, byte_index);
            self.push_byte(decoded_byte);
            byte_index += consumed;
        }
    }
}

fn push_recent_byte(recent_bytes: &mut [u8; 4], recent_byte_count: &mut usize, byte: u8) {
    if *recent_byte_count == 4 {
        recent_bytes[0] = recent_bytes[1];
        recent_bytes[1] = recent_bytes[2];
        recent_bytes[2] = recent_bytes[3];
        recent_bytes[3] = byte;
    } else {
        recent_bytes[*recent_byte_count] = byte;
        *recent_byte_count += 1;
    }
}

fn matches_json_string_framing(recent_bytes: &[u8; 4], count: usize) -> bool {
    if count >= 2 {
        let first = recent_bytes[count - 2];
        let second = recent_bytes[count - 1];
        if (first == b'{' || first == b'[') && second == b'"' {
            return true;
        }
    }
    if count >= 3
        && recent_bytes[count - 3] == b'"'
        && recent_bytes[count - 2] == b':'
        && recent_bytes[count - 1] == b'"'
    {
        return true;
    }
    count == 4
        && recent_bytes[0] == b'"'
        && recent_bytes[1] == b':'
        && (recent_bytes[2] == b' ' || recent_bytes[2] == b'\t')
        && recent_bytes[3] == b'"'
}

/// Converts GPT-2 byte-level space (`Ġ` = `0xC4 0xA0`) and newline (`Ċ` =
/// `0xC4 0x8A`) tokens into ASCII `' '` and `'\n'` for uniform cue scanning.
fn decode_gpt2_or_raw_byte(piece_bytes: &[u8], byte_index: usize) -> (u8, usize) {
    let first = piece_bytes[byte_index];
    if first == 0xC4 && byte_index + 1 < piece_bytes.len() {
        match piece_bytes[byte_index + 1] {
            0xA0 => return (b' ', 2),
            0x8A => return (b'\n', 2),
            _ => {}
        }
    }
    (first, 1)
}
