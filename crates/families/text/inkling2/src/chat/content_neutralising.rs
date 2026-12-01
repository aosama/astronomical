//! Keeps text a client wrote from forming control tokens.
//!
//! Every control token of the pack's vocabulary opens with `<|`, and the
//! tokenizer reads that pair as structure wherever it appears. Content a
//! person typed, tool names, call arguments and parameter schemas all
//! reach the template, so each has the pair rewritten before rendering.

use serde_json::Value;

/// The opening of every control token.
const CONTROL_TOKEN_OPENING: &str = "<|";
/// What the opening is rewritten to inside content.
const NEUTRAL_OPENING: &str = "&lt;|";

/// Every control token starts `<|`. Content that contains that pair would
/// be tokenized as structure, letting a message close itself and open
/// another, so the pair is rewritten while every other less-than sign is
/// kept.
pub(crate) fn without_control_tokens(untrusted_content: &str) -> String {
    untrusted_content.replace(CONTROL_TOKEN_OPENING, NEUTRAL_OPENING)
}

/// A JSON document from a client, with every key and string neutralised.
/// The template writes parameter schemas and call arguments with `tojson`,
/// which leaves `<|` as it is, so a string inside one could otherwise close
/// the message it sits in.
pub(crate) fn json_without_control_tokens(client_document: Value) -> Value {
    match client_document {
        Value::String(text) => Value::String(without_control_tokens(&text)),
        Value::Array(elements) => {
            let mut neutral_elements = Vec::with_capacity(elements.len());
            for element in elements {
                neutral_elements.push(json_without_control_tokens(element));
            }
            Value::Array(neutral_elements)
        }
        Value::Object(fields) => {
            let mut neutral_fields = serde_json::Map::with_capacity(fields.len());
            for (field_name, field_value) in fields {
                neutral_fields.insert(
                    without_control_tokens(&field_name),
                    json_without_control_tokens(field_value),
                );
            }
            Value::Object(neutral_fields)
        }
        scalar @ (Value::Null | Value::Bool(_) | Value::Number(_)) => scalar,
    }
}

#[cfg(test)]
#[path = "content_neutralising_tests.rs"]
mod content_neutralising_tests;
