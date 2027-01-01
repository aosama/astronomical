//! Unit tests for drafted decode pending-token consumption and truthful
//! zero-millisecond first-decode reporting.

use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;
use text_generation::engine_request_test_support::test_engine_request;

use super::queued_or_pending_token;
use crate::qwen3_5_text::inference_execution::engine_request::{
    Qwen3_5EngineRequest, Qwen3_5RequestExtension,
};

fn empty_qwen3_5_request() -> Qwen3_5EngineRequest {
    test_engine_request(Qwen3_5RequestExtension::for_new_request(64))
}

#[test]
fn should_return_queued_token_or_none_without_touching_first_decode_elapsed() {
    let mut request = empty_qwen3_5_request();

    // Negative: empty queue and no pending token returns None and leaves timing unset.
    assert_eq!(queued_or_pending_token(None, &mut request).unwrap(), None);
    assert_eq!(request.first_decode_forward_elapsed_millis, None);

    // Boundary: queued token takes precedence without modifying timing.
    assert_eq!(
        queued_or_pending_token(Some(19), &mut request).unwrap(),
        Some(19)
    );
    assert_eq!(request.first_decode_forward_elapsed_millis, None);
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_report_zero_first_decode_time_only_when_consuming_initial_pending_prefill_token() {
    let limits = MlxMemoryLimits::new(512 * 1_048_576, 128 * 1_048_576).expect("valid limits");
    let runtime = MlxRuntime::initialize(limits).expect("MLX runtime initializes");

    // Positive: consuming the prefill-produced pending token at generated_token_count == 0
    // reports a truthful 0 ms first-decode time matching plain decode.
    let mut initial_request = empty_qwen3_5_request();
    initial_request.pending_generated_token = Some(runtime.array_from_u32(&[42], &[1, 1]).unwrap());
    assert_eq!(
        queued_or_pending_token(None, &mut initial_request).unwrap(),
        Some(42)
    );
    assert_eq!(initial_request.first_decode_forward_elapsed_millis, Some(0));

    // Boundary: an already-measured first-decode duration is never overwritten.
    let mut already_measured = empty_qwen3_5_request();
    already_measured.first_decode_forward_elapsed_millis = Some(77);
    already_measured.pending_generated_token =
        Some(runtime.array_from_u32(&[55], &[1, 1]).unwrap());
    assert_eq!(
        queued_or_pending_token(None, &mut already_measured).unwrap(),
        Some(55)
    );
    assert_eq!(
        already_measured.first_decode_forward_elapsed_millis,
        Some(77)
    );

    // Boundary: after tokens have already been generated, consuming a pending token
    // does not synthesize a zero first-decode duration.
    let mut mid_reply = empty_qwen3_5_request();
    mid_reply.generated_token_count = 1;
    mid_reply.pending_generated_token = Some(runtime.array_from_u32(&[88], &[1, 1]).unwrap());
    assert_eq!(
        queued_or_pending_token(None, &mut mid_reply).unwrap(),
        Some(88)
    );
    assert_eq!(mid_reply.first_decode_forward_elapsed_millis, None);
}
