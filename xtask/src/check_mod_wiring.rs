//! `cargo xtask check-mod-wiring` — enforces that every `mod.rs` file in the
//! authored workspace roots stays focused on module declarations, re-exports,
//! and wiring without defining functions or methods (issue #2994).
//!
//! The scanner skips Rust line comments, nested block comments, normal and raw
//! string literals, and character literals, and distinguishes `fn name(...)`
//! declarations from `fn(...) -> ...` function-pointer type aliases so it runs
//! across the entire repository in milliseconds without invoking Cargo.

use std::fs;
use std::path::Path;

use crate::step_log::log_line;
use crate::workspace_source_walk::collect_authored_file_paths;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModWiringViolation {
    pub(crate) relative_path: String,
    pub(crate) line_number: usize,
    pub(crate) function_name: String,
}

pub fn run(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    if !arguments.is_empty() {
        return Err("usage: cargo xtask check-mod-wiring".to_owned());
    }
    let (violations, scanned_mod_file_count) = find_mod_wiring_violations(repository_root)?;
    if violations.is_empty() {
        log_line(&format!(
            "check-mod-wiring status=success mod_files={scanned_mod_file_count} violations=0"
        ));
        return Ok(());
    }
    for violation in &violations {
        eprintln!(
            "[check-mod-wiring] violation location={}:{} function={} hint=\"move function and method implementations out of mod.rs into a dedicated submodule and re-export from mod.rs\"",
            violation.relative_path, violation.line_number, violation.function_name
        );
    }
    Err(format!(
        "[check-mod-wiring] status=failed mod_files={scanned_mod_file_count} violations={}",
        violations.len()
    ))
}

pub(crate) fn find_mod_wiring_violations(
    repository_root: &Path,
) -> Result<(Vec<ModWiringViolation>, usize), String> {
    let mod_paths = collect_authored_file_paths(repository_root, is_mod_rs_file_name);
    let mut violations = Vec::new();
    for relative_path in &mod_paths {
        let file_bytes = fs::read(repository_root.join(relative_path))
            .map_err(|read_error| format!("could not read {relative_path}: {read_error}"))?;
        let source_text = String::from_utf8_lossy(&file_bytes);
        for (line_number, function_name) in function_declarations_in_rust_source(&source_text) {
            violations.push(ModWiringViolation {
                relative_path: relative_path.clone(),
                line_number,
                function_name,
            });
        }
    }
    Ok((violations, mod_paths.len()))
}

fn is_mod_rs_file_name(file_name: &str) -> bool {
    file_name == "mod.rs"
}

struct SourceCursor<'source> {
    source_text: &'source str,
    bytes: &'source [u8],
    offset: usize,
    line_number: usize,
}

impl<'source> SourceCursor<'source> {
    fn new(source_text: &'source str) -> Self {
        Self {
            source_text,
            bytes: source_text.as_bytes(),
            offset: 0,
            line_number: 1,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.offset).copied()
    }

    fn peek_at(&self, lookahead: usize) -> Option<u8> {
        self.bytes.get(self.offset + lookahead).copied()
    }

    fn advance_one(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.offset += 1;
        if byte == b'\n' {
            self.line_number += 1;
        }
        Some(byte)
    }

    fn advance_bytes(&mut self, byte_count: usize) {
        for _ in 0..byte_count {
            self.advance_one();
        }
    }
}

/// Returns `(line_number, function_name)` for every `fn <identifier>` token
/// pair in `source_text`, ignoring comments, strings, and `fn(...)` pointer types.
pub(crate) fn function_declarations_in_rust_source(source_text: &str) -> Vec<(usize, String)> {
    let mut cursor = SourceCursor::new(source_text);
    let mut declarations = Vec::new();
    while cursor.peek().is_some() {
        skip_whitespace_and_comments(&mut cursor);
        let Some(current_byte) = cursor.peek() else {
            break;
        };
        if try_skip_raw_string(&mut cursor) {
            continue;
        }
        if current_byte == b'"' {
            skip_quoted_string(&mut cursor);
            continue;
        }
        if current_byte == b'\'' {
            skip_char_literal_or_lifetime(&mut cursor);
            continue;
        }
        let token_line = cursor.line_number;
        if let Some(identifier) = read_identifier(&mut cursor) {
            if identifier == "fn" {
                skip_whitespace_and_comments(&mut cursor);
                if let Some(function_name) = read_identifier(&mut cursor) {
                    declarations.push((token_line, function_name.to_owned()));
                }
            }
            continue;
        }
        cursor.advance_one();
    }
    declarations
}

fn skip_whitespace_and_comments(cursor: &mut SourceCursor<'_>) {
    loop {
        while cursor.peek().is_some_and(|byte| byte.is_ascii_whitespace()) {
            cursor.advance_one();
        }
        match (cursor.peek(), cursor.peek_at(1)) {
            (Some(b'/'), Some(b'/')) => skip_line_comment(cursor),
            (Some(b'/'), Some(b'*')) => skip_nested_block_comment(cursor),
            _ => break,
        }
    }
}

fn skip_line_comment(cursor: &mut SourceCursor<'_>) {
    while let Some(byte) = cursor.advance_one() {
        if byte == b'\n' {
            break;
        }
    }
}

fn skip_nested_block_comment(cursor: &mut SourceCursor<'_>) {
    cursor.advance_one();
    cursor.advance_one();
    let mut nesting_depth = 1usize;
    while nesting_depth > 0 && cursor.peek().is_some() {
        match (cursor.peek(), cursor.peek_at(1)) {
            (Some(b'/'), Some(b'*')) => {
                cursor.advance_one();
                cursor.advance_one();
                nesting_depth += 1;
            }
            (Some(b'*'), Some(b'/')) => {
                cursor.advance_one();
                cursor.advance_one();
                nesting_depth -= 1;
            }
            _ => {
                cursor.advance_one();
            }
        }
    }
}

fn skip_quoted_string(cursor: &mut SourceCursor<'_>) {
    cursor.advance_one();
    while let Some(byte) = cursor.advance_one() {
        if byte == b'\\' {
            cursor.advance_one();
        } else if byte == b'"' {
            break;
        }
    }
}

fn try_skip_raw_string(cursor: &mut SourceCursor<'_>) -> bool {
    let prefix_length = match (cursor.peek(), cursor.peek_at(1)) {
        (Some(b'r'), _) => 1,
        (Some(b'b' | b'c'), Some(b'r')) => 2,
        _ => return false,
    };
    let mut hash_count = 0usize;
    while cursor.peek_at(prefix_length + hash_count) == Some(b'#') {
        hash_count += 1;
    }
    if cursor.peek_at(prefix_length + hash_count) != Some(b'"') {
        return false;
    }
    for _ in 0..=(prefix_length + hash_count) {
        cursor.advance_one();
    }
    while let Some(byte) = cursor.advance_one() {
        if byte == b'"' && has_leading_hashes(cursor, hash_count) {
            for _ in 0..hash_count {
                cursor.advance_one();
            }
            break;
        }
    }
    true
}

fn has_leading_hashes(cursor: &SourceCursor<'_>, hash_count: usize) -> bool {
    for hash_offset in 0..hash_count {
        if cursor.peek_at(hash_offset) != Some(b'#') {
            return false;
        }
    }
    true
}

fn skip_char_literal_or_lifetime(cursor: &mut SourceCursor<'_>) {
    cursor.advance_one();
    if cursor.peek() == Some(b'\\') {
        cursor.advance_one();
        while let Some(byte) = cursor.advance_one() {
            if byte == b'\'' {
                break;
            }
        }
        return;
    }
    if let Some(remaining_text) = cursor.source_text.get(cursor.offset..) {
        let mut remaining_chars = remaining_text.chars();
        if let Some(literal_char) = remaining_chars.next()
            && literal_char != '\''
            && remaining_chars.as_str().starts_with('\'')
        {
            cursor.advance_bytes(literal_char.len_utf8() + 1);
            return;
        }
    }
    let _ = read_identifier(cursor);
}

fn read_identifier<'source>(cursor: &mut SourceCursor<'source>) -> Option<&'source str> {
    let start_offset = cursor.offset;
    if cursor.peek() == Some(b'r')
        && cursor.peek_at(1) == Some(b'#')
        && cursor.peek_at(2).is_some_and(is_identifier_start)
    {
        cursor.advance_one();
        cursor.advance_one();
    } else if !cursor.peek().is_some_and(is_identifier_start) {
        return None;
    }
    while cursor.peek().is_some_and(is_identifier_continue) {
        cursor.advance_one();
    }
    std::str::from_utf8(&cursor.bytes[start_offset..cursor.offset]).ok()
}

fn is_identifier_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

fn is_identifier_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}
