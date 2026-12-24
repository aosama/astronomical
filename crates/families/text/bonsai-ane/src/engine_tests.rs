use std::path::PathBuf;

use engine_core::inference_engine::MlxInferenceExecution;
use ipc_protocol::RequestId;
use text_generation::TextInferenceRequest;

use super::BonsaiAneInferenceExecution;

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
    let residency = adjustment
        .expert_residency_telemetry()
        .expect("pure-ANE dense models report zero-expert residency telemetry");
    assert_eq!(residency.total_layer_count, 0);
    assert_eq!(residency.expert_capacity, 0);
    assert_eq!(residency.complete_expert_payload_byte_count, 0);
}

#[test]
fn should_report_zero_expert_residency_when_cancelling_unloaded_execution() {
    let mut execution = BonsaiAneInferenceExecution::new(PathBuf::from("bundle"), vec![1]);
    let finalization = execution.cancel_generation(RequestId::new(7)).unwrap();
    let residency = finalization
        .expert_residency_telemetry()
        .expect("finalization should carry dense residency telemetry");
    assert_eq!(residency.total_layer_count, 0);
    assert_eq!(residency.expert_capacity, 0);
}

#[test]
fn should_toggle_hybrid_metal_lm_head_preference_before_load() {
    let mut execution = BonsaiAneInferenceExecution::new(PathBuf::from("bundle"), vec![1])
        .with_hybrid_metal_lm_head(true);
    assert!(execution.load_options.enable_hybrid_metal_lm_head);
    execution.set_prefer_metal_lm_head(false);
    assert!(!execution.load_options.enable_hybrid_metal_lm_head);
    execution.set_prefer_metal_lm_head(true);
    assert!(execution.load_options.enable_hybrid_metal_lm_head);
}
