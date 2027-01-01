//! Paired 12-round `mlx-performance-profiler` audit and served `T = 0.7`
//! confirmation for isolated `prism-ternary` models (`27B`, `4B`, `2B`, #3765).

use model_primitives::PerformanceAttribution;
use model_serving::PrismTernaryChatFamily;
use prism_ternary::PrismTernaryArtifactValidator;
use prism_ternary::forward::PrismTernaryModel;
use prism_ternary::policy::resolve_prism_ternary_execution_policy;

use super::hybrid_family_profiler_support::{
    HybridAuditInputs, apply_policy_and_execute_hybrid_races, extract_tokenizer_and_4096_tokens,
    initialize_audit_mlx_runtime,
};

crate::define_hybrid_family_profiler_audit_test!(
    test_fn = should_profile_and_confirm_prism_ternary_prefill_and_decode,
    ignore_msg = "profiles an installed prism-ternary model via cargo measure prism-ternary-profiler-audit --configuration PATH",
    model_ty = PrismTernaryModel,
    chat_family = PrismTernaryChatFamily,
    default_gib = 24,
    report_subdir = "prism-ternary-profiler-audit",
    served_tag = "prism-ternary-served",
    race_fn = run_prism_races
);

fn run_prism_races(inputs: &HybridAuditInputs<'_>) {
    let mut artifact = PrismTernaryArtifactValidator::new()
        .validate(inputs.model_directory, 512)
        .expect("prism-ternary artifact validates");
    let (tokenizer, tokens) = extract_tokenizer_and_4096_tokens(artifact.tokenizer_bytes());
    let hidden = artifact.config().hidden_size() as usize;
    let model = PrismTernaryModel::load_from_artifact(
        initialize_audit_mlx_runtime(inputs.memory_limit_bytes),
        &mut artifact,
        false,
        256,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("prism-ternary model loads");
    let pairs: &[(&'static str, usize, &'static str, usize)] = if hidden <= 2_048 {
        &[("cadence_1", 1, "cadence_4", 4)]
    } else if hidden <= 3_072 {
        &[("cadence_1", 1, "cadence_2", 2)]
    } else {
        &[("cadence_4", 4, "cadence_1", 1)]
    };
    apply_policy_and_execute_hybrid_races(
        "prism-ternary-audit",
        model,
        resolve_prism_ternary_execution_policy(hidden),
        (tokenizer.as_deref(), &tokens),
        inputs,
        if hidden >= 4_096 { 512 } else { 2_048 },
        pairs,
        None,
    );
}
