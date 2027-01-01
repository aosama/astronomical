//! Paired 12-round `mlx-performance-profiler` audit and served `T = 0.7`
//! confirmation for isolated `qwen35-dense` models (`27B`, `0.8B`, #3765).

use model_primitives::PerformanceAttribution;
use model_serving::Qwen35DenseChatFamily;
use qwen35_dense::Qwen35DenseArtifactValidator;
use qwen35_dense::forward::Qwen35DenseModel;
use qwen35_dense::policy::resolve_qwen35_dense_execution_policy;

use super::hybrid_family_profiler_support::{
    HybridAuditInputs, apply_policy_and_execute_hybrid_races, extract_tokenizer_and_4096_tokens,
    initialize_audit_mlx_runtime,
};
use super::qwen35_dense_decode_profiler::run_plain_decode_cadence_race;

pub(super) const AUDIT_LOG_TAG: &str = "qwen35-dense-audit";

crate::define_hybrid_family_profiler_audit_test!(
    test_fn = should_profile_and_confirm_qwen35_dense_prefill_and_decode,
    ignore_msg = "profiles an installed qwen35-dense model via cargo measure qwen35-dense-profiler-audit --configuration PATH",
    model_ty = Qwen35DenseModel,
    chat_family = Qwen35DenseChatFamily,
    default_gib = 24,
    report_subdir = "qwen35-dense-profiler-audit",
    served_tag = "qwen35-dense-served",
    race_fn = run_dense_races
);

fn run_dense_races(inputs: &HybridAuditInputs<'_>) {
    let mut artifact = Qwen35DenseArtifactValidator::new()
        .validate(inputs.model_directory, 512)
        .expect("qwen35-dense artifact validates");
    let (tokenizer, tokens) = extract_tokenizer_and_4096_tokens(artifact.tokenizer_bytes());
    let hidden = artifact.config().hidden_size() as usize;
    let model = Qwen35DenseModel::load_from_artifact(
        initialize_audit_mlx_runtime(inputs.memory_limit_bytes),
        &mut artifact,
        Some(inputs.model_directory),
        false,
        256,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("qwen35-dense model loads");
    let pairs: &[(&'static str, usize, &'static str, usize)] = if hidden <= 1_536 {
        &[
            ("cadence_4", 4, "cadence_1", 1),
            ("cadence_4", 4, "cadence_0_whole", 0),
        ]
    } else {
        &[("cadence_4", 4, "cadence_1", 1)]
    };
    apply_policy_and_execute_hybrid_races(
        AUDIT_LOG_TAG,
        model,
        resolve_qwen35_dense_execution_policy(hidden),
        (tokenizer.as_deref(), &tokens),
        inputs,
        if hidden >= 4_096 { 512 } else { 2_048 },
        pairs,
        Some(run_plain_decode_cadence_race),
    );
}
