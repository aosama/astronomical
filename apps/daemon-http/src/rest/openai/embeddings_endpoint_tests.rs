//! Beside-source coverage for the pure embeddings-endpoint units: the request
//! body parse, the validation-error to OpenAI-shaped HTTP 400 mapping, and
//! the IPC command translation. The endpoint orchestration itself runs under
//! the daemon integration journeys.

use axum::http::StatusCode;

use super::{
    build_embeddings_command, embeddings_validation_parameter,
    embeddings_validation_rejection_response, parse_embeddings_request,
};
use ipc_protocol::{EmbeddingEncodingFormat, RequestId};
use rest_contract::{
    OpenAiEmbeddingEncodingFormat as RestEncodingFormat, OpenAiEmbeddingsRequestParts,
    OpenAiEmbeddingsValidationError,
};

fn sample_request_parts(encoding_format: RestEncodingFormat) -> OpenAiEmbeddingsRequestParts {
    OpenAiEmbeddingsRequestParts {
        model: "embedder".to_owned(),
        inputs: vec!["shade".to_owned()],
        encoding_format,
        dimensions: None,
    }
}

#[test]
fn should_parse_valid_or_extra_field_embeddings_bodies_and_reject_empty_or_malformed_json() {
    assert!(
        parse_embeddings_request(
            br#"{"model":"embedder","input":"shade","encoding_format":"float"}"#,
        )
        .is_ok()
    );
    assert!(parse_embeddings_request(br#"{"model":"embedder","input":"shade","top_k":3}"#).is_ok());

    for malformed_body in [&b"not json"[..], &b""[..]] {
        let rejection = parse_embeddings_request(malformed_body).expect_err("must reject");
        assert_eq!(rejection.status(), StatusCode::BAD_REQUEST);
    }
}

#[test]
fn should_map_embeddings_validation_errors_to_http_400_and_exact_openai_parameter_names() {
    let rejection_response =
        embeddings_validation_rejection_response(OpenAiEmbeddingsValidationError::EmptyModel);
    assert_eq!(rejection_response.status(), StatusCode::BAD_REQUEST);

    let validation_cases = [
        (OpenAiEmbeddingsValidationError::EmptyModel, "model"),
        (OpenAiEmbeddingsValidationError::EmptyInput, "input"),
        (
            OpenAiEmbeddingsValidationError::InputCountExceeded {
                actual_input_count: 257,
                maximum_input_count: 256,
            },
            "input",
        ),
        (
            OpenAiEmbeddingsValidationError::InputTextTooLarge {
                actual_input_bytes: 8_193,
                maximum_input_bytes: 8_192,
            },
            "input",
        ),
        (
            OpenAiEmbeddingsValidationError::TotalInputBytesExceeded {
                actual_total_bytes: 1_000_001,
                maximum_total_bytes: 1_000_000,
            },
            "input",
        ),
        (
            OpenAiEmbeddingsValidationError::InvalidDimensions,
            "dimensions",
        ),
        (
            OpenAiEmbeddingsValidationError::UnknownField {
                field_name: "top_k".to_owned(),
            },
            "request",
        ),
        (
            OpenAiEmbeddingsValidationError::UnsupportedEncodingFormat {
                encoding_format: "float16".to_owned(),
            },
            "encoding_format",
        ),
    ];

    for (validation_error, expected_parameter) in validation_cases {
        assert_eq!(
            embeddings_validation_parameter(&validation_error),
            expected_parameter
        );
    }
}

#[test]
fn should_translate_validated_embeddings_parts_into_correlated_ipc_commands() {
    let float_command = build_embeddings_command(
        11,
        "embedder",
        sample_request_parts(RestEncodingFormat::Float),
    );
    assert_eq!(float_command.request_id, RequestId::new(11));
    assert_ne!(float_command.request_id, RequestId::new(12));
    assert_eq!(float_command.model, "embedder");
    assert_eq!(float_command.inputs, vec!["shade".to_owned()]);
    assert_eq!(
        float_command.encoding_format,
        EmbeddingEncodingFormat::Float
    );
    assert_eq!(float_command.dimensions, None);

    let mut dimensioned_base64_parts = sample_request_parts(RestEncodingFormat::Base64);
    dimensioned_base64_parts.dimensions = Some(768);
    let base64_command = build_embeddings_command(11, "embedder", dimensioned_base64_parts);
    assert_eq!(
        base64_command.encoding_format,
        EmbeddingEncodingFormat::Base64
    );
    assert_eq!(base64_command.dimensions, Some(768));
}
