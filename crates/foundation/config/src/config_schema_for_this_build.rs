//! The configuration schema as this build serves it.
//!
//! The bundled schema is one file for every platform, and its `default`
//! values are the macOS ones. A default that differs by platform is filled
//! in with this build's own value before the schema is served, so the
//! settings page compares a saved value with the default this build really
//! uses. Without that, a Linux build's saved 64-token SSD-streaming chunk,
//! which is its default, reads as changed from 4,096.

use serde_json::Value;

use crate::DEFAULT_FIXED_SSD_STREAMING_PROMPT_PROCESSING_CHUNK_SIZE_TOKENS;
use crate::config_document_edit::config_schema_bytes;

const SSD_STREAMING_CHUNK_DEFAULT_POINTER: &str =
    "/$defs/chunking/properties/fixed_ssd_streaming_prompt_processing_chunk_size_tokens/default";

/// The bundled schema with this build's platform-dependent defaults.
///
/// # Errors
///
/// Returns the parse error when the bundled schema is not JSON.
pub fn config_schema_for_this_build() -> Result<Value, serde_json::Error> {
    let mut schema_document: Value = serde_json::from_slice(config_schema_bytes())?;
    set_ssd_streaming_chunk_default(
        &mut schema_document,
        DEFAULT_FIXED_SSD_STREAMING_PROMPT_PROCESSING_CHUNK_SIZE_TOKENS,
    );
    Ok(schema_document)
}

/// Pure: writes `default_chunk_tokens` as the SSD-streaming chunk's schema
/// default. A schema without that setting is left as it is, so a schema
/// that drops it serves without a made-up default.
fn set_ssd_streaming_chunk_default(schema_document: &mut Value, default_chunk_tokens: u32) {
    if let Some(chunk_default) = schema_document.pointer_mut(SSD_STREAMING_CHUNK_DEFAULT_POINTER) {
        *chunk_default = Value::from(default_chunk_tokens);
    }
}

#[cfg(test)]
#[path = "config_schema_for_this_build_tests.rs"]
mod tests;
