use std::path::PathBuf;

use engine_core::inference_engine::MlxInferenceExecution;
use ipc_protocol::RequestId;
use text_generation::TextInferenceRequest;

use super::{BonsaiAneInferenceExecution, required_multi_token_widths};

#[test]
fn should_compute_required_multi_token_widths_across_prompt_boundaries() {
    let widths = [128, 32, 1];
    assert_eq!(required_multi_token_widths(&widths, 0), Vec::<usize>::new());
    assert_eq!(required_multi_token_widths(&widths, 1), Vec::<usize>::new());
    assert_eq!(
        required_multi_token_widths(&widths, 31),
        Vec::<usize>::new()
    );
    assert_eq!(required_multi_token_widths(&widths, 32), vec![32]);
    assert_eq!(required_multi_token_widths(&widths, 128), vec![128]);
    assert_eq!(required_multi_token_widths(&widths, 159), vec![128]);
    assert_eq!(required_multi_token_widths(&widths, 160), vec![128, 32]);
    assert_eq!(required_multi_token_widths(&widths, 358), vec![128, 32]);
    assert_eq!(required_multi_token_widths(&[1], 500), Vec::<usize>::new());
}

#[test]
fn should_reject_empty_prompt_and_unloaded_requests_in_bonsai_ane_execution() {
    let mut execution = BonsaiAneInferenceExecution::new(PathBuf::from("missing_bundle"), vec![1]);
    let request_id = RequestId::new(1);
    let empty_prompt = TextInferenceRequest::new(request_id, Vec::new(), 16);
    assert!(execution.start_generation(empty_prompt).is_err());

    let non_empty_prompt = TextInferenceRequest::new(request_id, vec![42], 16);
    assert!(execution.start_generation(non_empty_prompt).is_err());
    assert!(execution.decode_next_token(request_id).is_err());
    assert!(execution.inject_input_tokens(request_id, vec![5]).is_err());
    assert!(execution.cancel_generation(request_id).is_ok());
}

#[test]
fn should_acknowledge_mlx_memory_limit_updates_without_requiring_mlx() {
    let mut execution = BonsaiAneInferenceExecution::new(PathBuf::from("bundle"), vec![1]);
    let adjustment = execution.update_mlx_memory_limit(4_096).unwrap();
    assert_eq!(adjustment.effective_mlx_memory_ceiling_bytes(), 4_096);
    assert_eq!(adjustment.minimum_mlx_memory_ceiling_bytes(), 1);
}
