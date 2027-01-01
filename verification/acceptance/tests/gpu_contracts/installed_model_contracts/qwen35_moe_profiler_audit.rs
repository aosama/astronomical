//! Paired 12-round `mlx-performance-profiler` audit and served `T = 0.7`
//! confirmation for isolated `qwen35-moe` models (`Ornith-35B`, `122B`, #3765).

use model_primitives::PerformanceAttribution;
use model_serving::Qwen35MoeChatFamily;
use qwen35_moe::Qwen35MoeArtifactValidator;
use qwen35_moe::forward::Qwen35MoeModel;
use qwen35_moe::policy::resolve_qwen35_moe_execution_policy;
use text_generation::family_execution_policy::detect_prompt_chunk_gpu;

use super::hybrid_family_profiler_support::{
    HybridAuditInputs, apply_policy_and_execute_hybrid_races, extract_tokenizer_and_4096_tokens,
    initialize_audit_mlx_runtime,
};

crate::define_hybrid_family_profiler_audit_test!(
    test_fn = should_profile_and_confirm_qwen35_moe_prefill_and_decode,
    ignore_msg = "profiles an installed qwen35-moe model via cargo measure qwen35-moe-profiler-audit --configuration PATH",
    model_ty = Qwen35MoeModel,
    chat_family = Qwen35MoeChatFamily,
    default_gib = 36,
    report_subdir = "qwen35-moe-profiler-audit",
    served_tag = "qwen35-moe-served",
    race_fn = run_moe_races
);

fn run_moe_races(inputs: &HybridAuditInputs<'_>) {
    let mut artifact = Qwen35MoeArtifactValidator::new()
        .validate(inputs.model_directory, 512)
        .expect("qwen35-moe artifact validates");
    let (tokenizer, tokens) = extract_tokenizer_and_4096_tokens(artifact.tokenizer_bytes());
    let policy = resolve_qwen35_moe_execution_policy(detect_prompt_chunk_gpu());
    let model = Qwen35MoeModel::load_for_serving(
        initialize_audit_mlx_runtime(inputs.memory_limit_bytes),
        &mut artifact,
        inputs.model_directory,
        inputs.memory_limit_bytes,
        256,
        policy,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("qwen35-moe model loads for serving");
    apply_policy_and_execute_hybrid_races(
        "qwen35-moe-audit",
        model,
        policy,
        (tokenizer.as_deref(), &tokens),
        inputs,
        2_048,
        &[],
        None,
    );
}
