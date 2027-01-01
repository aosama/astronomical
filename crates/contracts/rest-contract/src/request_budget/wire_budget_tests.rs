use std::sync::LazyLock;

use crate::RequestBoundsError;
use crate::{
    MAX_IMAGE_DECODED_BYTES, MAX_IMAGE_PARTS_PER_REQUEST, MAX_INLINE_MEDIA_BYTES,
    MAX_REQUEST_BODY_BYTES, OpenAiChatCompletionRequest, OpenAiChatCompletionValidationError,
    OpenAiChatMessageParts, OpenAiResponsesRequest, OpenAiResponsesValidationError,
};

const MODEL_ID: &str = "astronomical/fake-mixture-of-experts";
const UNDECODABLE_IMAGE_DATA_URI: &str = "data:image/png;base64,A";
const THREE_BYTE_FILL_BASE64: &str = "QkJC";

/// Memoize the 7 MiB boundary data URI once so six boundary tests do not
/// repeatedly allocate and construct tens of megabytes of synthetic base64 text.
static MAX_IMAGE_BUDGET_URI: LazyLock<String> =
    LazyLock::new(|| image_data_uri(MAX_IMAGE_DECODED_BYTES));
static TINY_ONE_BYTE_IMAGE_URI: LazyLock<String> = LazyLock::new(|| image_data_uri(1));

/// Encodes `decoded_byte_count` copies of `0x42` directly into standard base64
/// (`[0x42, 0x42, 0x42]` -> `"QkJC"`) without allocating a multi-MiB input
/// buffer or running `-O0` byte-by-byte base64 encoding.
fn image_data_uri(decoded_byte_count: usize) -> String {
    let full_triplets = decoded_byte_count / 3;
    let remainder = decoded_byte_count % 3;
    let encoded_len = (full_triplets + usize::from(remainder > 0)) * 4;
    let prefix = "data:image/png;base64,";
    let mut uri = String::with_capacity(prefix.len() + encoded_len);
    uri.push_str(prefix);
    let chunk = THREE_BYTE_FILL_BASE64.repeat(256);
    for _ in 0..(full_triplets / 256) {
        uri.push_str(&chunk);
    }
    for _ in 0..(full_triplets % 256) {
        uri.push_str(THREE_BYTE_FILL_BASE64);
    }
    match remainder {
        1 => uri.push_str("Qg=="),
        2 => uri.push_str("QkI="),
        _ => {}
    }
    uri
}

fn chat_request_with_image_data_uris(image_data_uris: &[&str]) -> OpenAiChatCompletionRequest {
    let total_uri_bytes: usize = image_data_uris.iter().copied().map(str::len).sum();
    let mut request_json =
        String::with_capacity(total_uri_bytes + 256 + image_data_uris.len() * 48);
    request_json.push_str(r#"{"model":""#);
    request_json.push_str(MODEL_ID);
    request_json.push_str(
        r#"","messages":[{"role":"user","content":[{"type":"text","text":"Describe the screenshots."}"#,
    );
    for image_data_uri in image_data_uris {
        request_json.push_str(r#",{"type":"image_url","image_url":{"url":""#);
        request_json.push_str(image_data_uri);
        request_json.push_str(r#""}}"#);
    }
    request_json.push_str("]}]}");
    serde_json::from_str(&request_json)
        .expect("the chat request with image parts should deserialize")
}

fn responses_request_with_image_data_uris(image_data_uris: &[&str]) -> OpenAiResponsesRequest {
    let total_uri_bytes: usize = image_data_uris.iter().copied().map(str::len).sum();
    let mut request_json =
        String::with_capacity(total_uri_bytes + 256 + image_data_uris.len() * 64);
    request_json.push_str(r#"{"model":""#);
    request_json.push_str(MODEL_ID);
    request_json.push_str(
        r#"","input":[{"role":"user","content":[{"type":"input_text","text":"Describe the screenshots."}"#,
    );
    for image_data_uri in image_data_uris {
        request_json.push_str(r#",{"type":"input_image","image_url":""#);
        request_json.push_str(image_data_uri);
        request_json.push_str(r#"","detail":"auto"}"#);
    }
    request_json.push_str("]}]}");
    serde_json::from_str(&request_json)
        .expect("the Responses request with image parts should deserialize")
}

#[test]
fn should_pin_the_budget_values_to_their_documented_mainstream_figures() {
    assert_eq!(MAX_REQUEST_BODY_BYTES, 32_000_000);
    assert_eq!(MAX_IMAGE_DECODED_BYTES, 7 * 1024 * 1024);
    assert_eq!(MAX_INLINE_MEDIA_BYTES, 20 * 1024 * 1024);
    assert_eq!(MAX_IMAGE_PARTS_PER_REQUEST, 100);
}

#[test]
fn should_accept_and_reject_chat_per_image_budget_boundaries() {
    let exact_request = chat_request_with_image_data_uris(&[MAX_IMAGE_BUDGET_URI.as_str()]);
    exact_request
        .validate()
        .expect("exact per-image budget validates");
    exact_request
        .into_parts()
        .expect("exact per-image budget decodes");

    let over_uri = image_data_uri(MAX_IMAGE_DECODED_BYTES + 1);
    let over_request = chat_request_with_image_data_uris(&[over_uri.as_str()]);
    over_request.validate().expect("image count still valid");
    let validation_error = over_request
        .into_parts()
        .expect_err("one byte over per-image budget must fail");
    assert_eq!(
        validation_error,
        OpenAiChatCompletionValidationError::ImageTooLarge {
            actual_bytes: MAX_IMAGE_DECODED_BYTES + 1,
            maximum_bytes: MAX_IMAGE_DECODED_BYTES,
            excess_bytes: 1,
        }
    );
    assert!(validation_error.is_request_too_large());
    assert!(validation_error.to_string().contains("by 1 byte"));
}

#[test]
fn should_accept_and_reject_inline_media_budget_across_chat_and_responses() {
    let remainder = MAX_INLINE_MEDIA_BYTES - 2 * MAX_IMAGE_DECODED_BYTES;
    let exact_remainder_uri = image_data_uri(remainder);
    let exact_chat = chat_request_with_image_data_uris(&[
        MAX_IMAGE_BUDGET_URI.as_str(),
        MAX_IMAGE_BUDGET_URI.as_str(),
        exact_remainder_uri.as_str(),
    ]);
    let parts = exact_chat.into_parts().expect("exact inline media budget");
    let decoded_sum: usize = parts
        .messages
        .iter()
        .map(|msg| match msg {
            OpenAiChatMessageParts::User { images, .. } => {
                images.iter().map(|img| img.decoded_bytes().len()).sum()
            }
            _ => 0,
        })
        .sum();
    assert_eq!(decoded_sum, MAX_INLINE_MEDIA_BYTES);

    let over_remainder_uri = image_data_uri(remainder + 1);
    let over_uris = [
        MAX_IMAGE_BUDGET_URI.as_str(),
        MAX_IMAGE_BUDGET_URI.as_str(),
        over_remainder_uri.as_str(),
    ];
    let chat_err = chat_request_with_image_data_uris(&over_uris)
        .into_parts()
        .expect_err("chat +1 byte over inline media budget");
    assert!(matches!(
        chat_err,
        OpenAiChatCompletionValidationError::RequestBounds(
            RequestBoundsError::InlineMediaExceedsBudget {
                maximum_inline_media_bytes: MAX_INLINE_MEDIA_BYTES,
                excess_inline_media_bytes: 1,
                ..
            }
        )
    ));

    let resp_err = responses_request_with_image_data_uris(&over_uris)
        .into_parts()
        .expect_err("responses +1 byte over inline media budget");
    assert!(matches!(
        resp_err,
        OpenAiResponsesValidationError::RequestBounds(
            RequestBoundsError::InlineMediaExceedsBudget {
                maximum_inline_media_bytes: MAX_INLINE_MEDIA_BYTES,
                excess_inline_media_bytes: 1,
                ..
            }
        )
    ));
}

#[test]
fn should_enforce_image_part_count_budget_ahead_of_base64_decoding() {
    let at_limit = vec![TINY_ONE_BYTE_IMAGE_URI.as_str(); MAX_IMAGE_PARTS_PER_REQUEST];
    chat_request_with_image_data_uris(&at_limit)
        .into_parts()
        .expect("chat at image count ceiling");
    responses_request_with_image_data_uris(&at_limit)
        .into_parts()
        .expect("responses at image count ceiling");

    let undecodable_over = vec![UNDECODABLE_IMAGE_DATA_URI; MAX_IMAGE_PARTS_PER_REQUEST + 1];
    let chat_count_err = chat_request_with_image_data_uris(&undecodable_over)
        .into_parts()
        .expect_err("chat count guard must fire before base64 decode");
    assert!(matches!(
        chat_count_err,
        OpenAiChatCompletionValidationError::RequestBounds(
            RequestBoundsError::ImagePartCountExceedsBudget {
                actual_image_part_count: 101,
                excess_image_part_count: 1,
                ..
            }
        )
    ));

    let resp_count_err = responses_request_with_image_data_uris(&undecodable_over)
        .into_parts()
        .expect_err("responses count guard must fire before base64 decode");
    assert!(matches!(
        resp_count_err,
        OpenAiResponsesValidationError::RequestBounds(
            RequestBoundsError::ImagePartCountExceedsBudget {
                actual_image_part_count: 101,
                ..
            }
        )
    ));
}
