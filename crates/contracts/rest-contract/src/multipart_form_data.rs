//! Pure-Rust RFC 7578 `multipart/form-data` framing parser.
//!
//! Separated from endpoint DTO mapping so boundary matching, header/body
//! splitting, and quoted parameter parsing stay self-contained and testable.

/// Extracts the `boundary` parameter from a `multipart/form-data` `Content-Type` header.
pub(crate) fn extract_multipart_boundary(content_type_header: &str) -> Option<String> {
    let mut parameters = split_header_parameters(content_type_header);
    let media_type = parameters.next()?.trim();
    if !media_type.eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    for parameter in parameters {
        let Some((parameter_name, parameter_value)) = parse_header_parameter(parameter) else {
            continue;
        };
        if parameter_name.eq_ignore_ascii_case("boundary") && !parameter_value.is_empty() {
            return Some(parameter_value);
        }
    }
    None
}

/// Splits a `multipart/form-data` body into `(field_name, payload_bytes)` pairs.
///
/// Boundaries are matched only at line start (or byte 0 for the opening
/// boundary) and must be followed by a line ending or `--`, preventing binary
/// payloads that happen to contain `--{boundary}` mid-stream from splitting.
pub(crate) fn split_multipart_parts<'body>(
    body_bytes: &'body [u8],
    boundary: &str,
) -> Option<Vec<(String, &'body [u8])>> {
    let opening_delimiter = format!("--{boundary}").into_bytes();
    let crlf_delimiter = format!("\r\n--{boundary}").into_bytes();
    let lf_delimiter = format!("\n--{boundary}").into_bytes();
    let mut cursor = find_opening_boundary_end(body_bytes, &opening_delimiter)?;
    let mut extracted_parts = Vec::new();
    let mut saw_closing_boundary = false;

    while cursor < body_bytes.len() {
        if body_bytes[cursor..].starts_with(b"--") {
            saw_closing_boundary = true;
            break;
        }
        cursor = skip_line_ending(body_bytes, cursor)?;
        let (part_end_offset, next_cursor) =
            find_next_line_anchored_boundary(body_bytes, cursor, &crlf_delimiter, &lf_delimiter)?;
        let part_slice = &body_bytes[cursor..part_end_offset];
        if let Some((field_name, payload)) = parse_single_part(part_slice)? {
            extracted_parts.push((field_name, payload));
        }
        cursor = next_cursor;
    }

    saw_closing_boundary.then_some(extracted_parts)
}

fn find_opening_boundary_end(body_bytes: &[u8], opening_delimiter: &[u8]) -> Option<usize> {
    if body_bytes.starts_with(opening_delimiter)
        && is_valid_boundary_terminator(body_bytes, opening_delimiter.len())
    {
        return Some(opening_delimiter.len());
    }
    let crlf_delimiter = [b"\r\n", opening_delimiter].concat();
    let lf_delimiter = [b"\n", opening_delimiter].concat();
    let (_, boundary_end) =
        find_next_line_anchored_boundary(body_bytes, 0, &crlf_delimiter, &lf_delimiter)?;
    Some(boundary_end)
}

fn find_next_line_anchored_boundary(
    body_bytes: &[u8],
    search_start: usize,
    crlf_delimiter: &[u8],
    lf_delimiter: &[u8],
) -> Option<(usize, usize)> {
    let mut scan_offset = search_start;
    while scan_offset < body_bytes.len() {
        let crlf_match = find_subslice(&body_bytes[scan_offset..], crlf_delimiter)
            .map(|rel| (scan_offset + rel, crlf_delimiter.len()));
        let lf_match = find_subslice(&body_bytes[scan_offset..], lf_delimiter)
            .map(|rel| (scan_offset + rel, lf_delimiter.len()));
        let (match_start, delimiter_len) = earliest_match(crlf_match, lf_match)?;
        let boundary_end = match_start + delimiter_len;
        if is_valid_boundary_terminator(body_bytes, boundary_end) {
            return Some((match_start, boundary_end));
        }
        scan_offset = match_start + 1;
    }
    None
}

fn is_valid_boundary_terminator(body_bytes: &[u8], boundary_end: usize) -> bool {
    let remaining = &body_bytes[boundary_end..];
    remaining.starts_with(b"\r\n")
        || remaining.starts_with(b"\n")
        || remaining.starts_with(b"--")
}

fn parse_single_part(part_bytes: &[u8]) -> Option<Option<(String, &[u8])>> {
    // Pick whichever header/body separator appears earliest so an LF-delimited
    // header block is never split inside a binary payload that contains `\r\n\r\n`.
    let crlf_separator = find_subslice(part_bytes, b"\r\n\r\n").map(|offset| (offset, 4usize));
    let lf_separator = find_subslice(part_bytes, b"\n\n").map(|offset| (offset, 2usize));
    let (separator_offset, separator_len) = earliest_match(crlf_separator, lf_separator)?;
    let header_bytes = &part_bytes[..separator_offset];
    let payload_bytes = &part_bytes[separator_offset + separator_len..];
    let header_text = std::str::from_utf8(header_bytes).ok()?;
    for header_line in header_text.lines() {
        let Some((header_name, header_value)) = header_line.split_once(':') else {
            continue;
        };
        if header_name
            .trim()
            .eq_ignore_ascii_case("content-disposition")
            && let Some(field_name) = extract_disposition_name(header_value)
        {
            return Some(Some((field_name, payload_bytes)));
        }
    }
    Some(None)
}

fn extract_disposition_name(header_value: &str) -> Option<String> {
    for parameter in split_header_parameters(header_value) {
        let Some((parameter_name, parameter_value)) = parse_header_parameter(parameter) else {
            continue;
        };
        if parameter_name.eq_ignore_ascii_case("name") && !parameter_value.is_empty() {
            return Some(parameter_value);
        }
    }
    None
}

/// Splits semicolon-delimited header parameters while ignoring semicolons
/// inside double-quoted values (such as `filename="note;1.wav"`).
fn split_header_parameters(header_value: &str) -> impl Iterator<Item = &str> {
    let mut segments = Vec::new();
    let mut segment_start = 0usize;
    let mut in_quotes = false;
    let mut is_escaped = false;
    for (byte_index, character) in header_value.char_indices() {
        if is_escaped {
            is_escaped = false;
            continue;
        }
        match character {
            '\\' if in_quotes => is_escaped = true,
            '"' => in_quotes = !in_quotes,
            ';' if !in_quotes => {
                segments.push(&header_value[segment_start..byte_index]);
                segment_start = byte_index + 1;
            }
            _ => {}
        }
    }
    segments.push(&header_value[segment_start..]);
    segments.into_iter()
}

fn parse_header_parameter(parameter: &str) -> Option<(&str, String)> {
    let (raw_key, raw_value) = parameter.split_once('=')?;
    let trimmed_key = raw_key.trim();
    let trimmed_value = raw_value.trim();
    if let Some(quoted_inner) = trimmed_value
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
    {
        return Some((trimmed_key, unescape_quoted_value(quoted_inner)));
    }
    Some((trimmed_key, trimmed_value.to_owned()))
}

fn unescape_quoted_value(quoted_inner: &str) -> String {
    let mut decoded = String::with_capacity(quoted_inner.len());
    let mut is_escaped = false;
    for character in quoted_inner.chars() {
        if is_escaped {
            decoded.push(character);
            is_escaped = false;
        } else if character == '\\' {
            is_escaped = true;
        } else {
            decoded.push(character);
        }
    }
    decoded
}

fn skip_line_ending(bytes: &[u8], offset: usize) -> Option<usize> {
    if bytes[offset..].starts_with(b"\r\n") {
        Some(offset + 2)
    } else if bytes[offset..].starts_with(b"\n") {
        Some(offset + 1)
    } else {
        None
    }
}

fn earliest_match(
    first: Option<(usize, usize)>,
    second: Option<(usize, usize)>,
) -> Option<(usize, usize)> {
    match (first, second) {
        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
        (Some(found), None) | (None, Some(found)) => Some(found),
        (None, None) => None,
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}
