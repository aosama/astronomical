use serde_json::{Value, json};

use super::{
    SSD_STREAMING_CHUNK_DEFAULT_POINTER, config_schema_for_this_build,
    set_ssd_streaming_chunk_default,
};
use crate::DEFAULT_FIXED_SSD_STREAMING_PROMPT_PROCESSING_CHUNK_SIZE_TOKENS;
use crate::config_document_edit::config_schema_bytes;

fn bundled_schema() -> Value {
    serde_json::from_slice(config_schema_bytes()).expect("the bundled schema parses")
}

#[test]
fn should_serve_this_builds_ssd_streaming_chunk_default() {
    let served_schema = config_schema_for_this_build().expect("the bundled schema parses");
    assert_eq!(
        served_schema.pointer(SSD_STREAMING_CHUNK_DEFAULT_POINTER),
        Some(&json!(
            DEFAULT_FIXED_SSD_STREAMING_PROMPT_PROCESSING_CHUNK_SIZE_TOKENS
        ))
    );
}

#[test]
fn should_write_a_build_default_that_differs_from_the_bundled_one() {
    let mut schema_document = bundled_schema();
    set_ssd_streaming_chunk_default(&mut schema_document, 64);
    assert_eq!(
        schema_document.pointer(SSD_STREAMING_CHUNK_DEFAULT_POINTER),
        Some(&json!(64))
    );
}

#[test]
fn should_change_nothing_else_in_the_schema() {
    let original_schema = bundled_schema();
    let original_chunk_default = original_schema
        .pointer(SSD_STREAMING_CHUNK_DEFAULT_POINTER)
        .and_then(Value::as_u64)
        .expect("the bundled schema gives the setting a default");
    let mut schema_document = bundled_schema();
    set_ssd_streaming_chunk_default(&mut schema_document, 64);
    set_ssd_streaming_chunk_default(
        &mut schema_document,
        u32::try_from(original_chunk_default).expect("the default fits in u32"),
    );
    assert_eq!(schema_document, original_schema);
}

#[test]
fn should_leave_a_schema_without_the_setting_as_it_is() {
    let schema_without_the_setting = json!({
        "$defs": {"chunking": {"properties": {"prompt_processing_chunk_size_tokens": {"default": null}}}}
    });
    let mut schema_document = schema_without_the_setting.clone();
    set_ssd_streaming_chunk_default(&mut schema_document, 64);
    assert_eq!(schema_document, schema_without_the_setting);
}
