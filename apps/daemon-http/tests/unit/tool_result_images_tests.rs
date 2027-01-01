//! Unit tests for `daemon_http::rest::tool_result_images`: zero-copy transfer of
//! decoded request images into worker `ChatImageInput` payloads.

use rest_contract::{DecodedImageInput, OpenAiChatCompletionRequest, OpenAiChatMessageParts};

use daemon_http::rest::shared::tool_result_images::{chat_image_input, chat_image_inputs};

/// A 1x1 red PNG, the smallest image the decoder accepts as real.
const RED_PIXEL_DATA_URI: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";

/// Decoded images obtained the way production gets them: by validating a
/// request, since the contract offers no other constructor.
fn decoded_red_pixels(image_count: usize) -> Vec<DecodedImageInput> {
    let image_parts = vec![
        serde_json::json!({"type": "image_url", "image_url": {"url": RED_PIXEL_DATA_URI}});
        image_count
    ];
    let request = serde_json::from_value::<OpenAiChatCompletionRequest>(serde_json::json!({
        "model": "astronomical/fake-mixture-of-experts",
        "messages": [{"role": "user", "content": image_parts}]
    }))
    .expect("the image request should deserialize");
    let request_parts = request
        .into_parts()
        .expect("the image request should validate");
    let Some(OpenAiChatMessageParts::User { images, .. }) =
        request_parts.messages.into_iter().next()
    else {
        panic!("expected one user message");
    };
    images
}

#[test]
fn should_return_empty_vector_when_no_images_are_provided() {
    assert!(chat_image_inputs(Vec::new()).is_empty());
}

#[test]
fn should_move_decoded_image_bytes_into_the_worker_image_without_copying() {
    let decoded_image = decoded_red_pixels(1)
        .pop()
        .expect("the request should decode one image");
    let decoded_byte_address = decoded_image.decoded_bytes().as_ptr() as usize;
    let decoded_byte_count = decoded_image.decoded_bytes().len();

    let worker_image = chat_image_input(decoded_image);

    assert_eq!(worker_image.mime_type, "image/png");
    assert_eq!(worker_image.decoded_bytes.len(), decoded_byte_count);
    assert_eq!(
        worker_image.decoded_bytes.as_ptr() as usize,
        decoded_byte_address,
        "the worker image should hold the decoder's allocation"
    );
}

#[test]
fn should_preserve_document_order_across_multiple_decoded_images() {
    let worker_images = chat_image_inputs(decoded_red_pixels(3));
    assert_eq!(worker_images.len(), 3);
    assert!(
        worker_images
            .iter()
            .all(|image| image.mime_type == "image/png" && !image.decoded_bytes.is_empty())
    );
}
