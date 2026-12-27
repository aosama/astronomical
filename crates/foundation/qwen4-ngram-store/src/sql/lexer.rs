//! SQL tokenizer supporting single-quoted string literals (with `''` escapes), numbers,
//! identifiers, line comments (`--`), and punctuation.

use crate::error::Qwen4NgramStoreError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SqlToken {
    Word(String),
    StringLiteral(String),
    Integer(u64),
    Comma,
    LParen,
    RParen,
    Equals,
    Asterisk,
    Semicolon,
}

/// Tokenizes a single SQL statement or script into [`SqlToken`] items.
pub fn tokenize_sql(input: &str) -> Result<Vec<SqlToken>, Qwen4NgramStoreError> {
    let characters: Vec<char> = input.chars().collect();
    let mut cursor = 0_usize;
    let mut tokens = Vec::new();
    while cursor < characters.len() {
        let ch = characters[cursor];
        if ch.is_whitespace() {
            cursor += 1;
        } else if ch == '-' && characters.get(cursor + 1) == Some(&'-') {
            while cursor < characters.len() && characters[cursor] != '\n' {
                cursor += 1;
            }
        } else if ch == '\'' {
            let (literal, next_pos) = read_quoted_string(&characters, cursor)?;
            tokens.push(SqlToken::StringLiteral(literal));
            cursor = next_pos;
        } else if ch.is_ascii_digit() {
            let (number, next_pos) = read_integer(&characters, cursor)?;
            tokens.push(SqlToken::Integer(number));
            cursor = next_pos;
        } else if ch.is_ascii_alphabetic() || ch == '_' {
            let (word, next_pos) = read_identifier(&characters, cursor);
            tokens.push(SqlToken::Word(word));
            cursor = next_pos;
        } else {
            tokens.push(match_punctuation(ch)?);
            cursor += 1;
        }
    }
    Ok(tokens)
}

fn read_quoted_string(
    characters: &[char],
    start: usize,
) -> Result<(String, usize), Qwen4NgramStoreError> {
    let mut cursor = start + 1;
    let mut text = String::new();
    while cursor < characters.len() {
        if characters[cursor] == '\'' {
            if characters.get(cursor + 1) == Some(&'\'') {
                text.push('\'');
                cursor += 2;
                continue;
            }
            return Ok((text, cursor + 1));
        }
        text.push(characters[cursor]);
        cursor += 1;
    }
    Err(Qwen4NgramStoreError::SqlSyntax {
        reason: "unterminated single-quoted string literal".to_owned(),
    })
}

fn read_integer(characters: &[char], start: usize) -> Result<(u64, usize), Qwen4NgramStoreError> {
    let mut stop = start;
    while stop < characters.len() && characters[stop].is_ascii_digit() {
        stop += 1;
    }
    let raw: String = characters[start..stop].iter().collect();
    let parsed = raw
        .parse::<u64>()
        .map_err(|_| Qwen4NgramStoreError::SqlSyntax {
            reason: format!("invalid integer literal `{raw}`"),
        })?;
    Ok((parsed, stop))
}

fn read_identifier(characters: &[char], start: usize) -> (String, usize) {
    let mut stop = start;
    while stop < characters.len()
        && (characters[stop].is_ascii_alphanumeric()
            || characters[stop] == '_'
            || characters[stop] == '.')
    {
        stop += 1;
    }
    (characters[start..stop].iter().collect(), stop)
}

fn match_punctuation(ch: char) -> Result<SqlToken, Qwen4NgramStoreError> {
    match ch {
        ',' => Ok(SqlToken::Comma),
        '(' => Ok(SqlToken::LParen),
        ')' => Ok(SqlToken::RParen),
        '=' => Ok(SqlToken::Equals),
        '*' => Ok(SqlToken::Asterisk),
        ';' => Ok(SqlToken::Semicolon),
        other => Err(Qwen4NgramStoreError::SqlSyntax {
            reason: format!("unexpected character `{other}`"),
        }),
    }
}
