//! Where a streamed DFlash2 reply's time goes under a configured MLX memory
//! limit with a cold `macos_file_cache` on the coding fixture (matching
//! `cargo xtask measure-speed` prompts at temperature 0.7).

use std::time::Duration;

use ipc_protocol::RequestId;
use model_serving::Qwen3_5TextEngineTestControls;
use serial_test::serial;
use tokio::time::timeout;

use super::cold_macos_file_cache::ColdMacosFileCache;
use super::streamed_reply_requests::{code_prompt_token_ids, last_reply_stage_counts};
use crate::serving_acceptance::support::performance_attribution::{
    GenerationSampling, PagingExperimentEngine, RequestAttribution, load_paging_experiment_engine,
    run_generation_with_request_attribution,
};

const WARMUP_REQUEST_ID: RequestId = RequestId::new(98_901);
const CALIBRATION_REQUEST_ID: RequestId = RequestId::new(98_902);
const LONG_CODE_REQUEST_ID: RequestId = RequestId::new(98_903);
const SHORT_CODE_REQUEST_ID: RequestId = RequestId::new(98_904);
const WARMUP_PROMPT_TOKENS: usize = 500;
const CALIBRATION_PROMPT_TOKENS: usize = 128;
const LONG_PROMPT_TOKENS: usize = 5_000;
const SHORT_PROMPT_TOKENS: usize = 128;
const WARMUP_OUTPUT_TOKENS: u16 = 50;
const CALIBRATION_OUTPUT_TOKENS: u16 = 200;
const MEASURED_OUTPUT_TOKENS: u16 = 500;
const BYTES_PER_GB: f64 = 1_073_741_824.0;
const BYTES_PER_MIB: f64 = 1_048_576.0;
const PROBE_TIMEOUT: Duration = Duration::from_secs(240);

#[tokio::test]
#[ignore = "measures cold 10 GB prefill and steady-state DFlash2 decode stage breakdown on the coding fixture"]
#[serial]
async fn should_attribute_cold_dflash2_prefill_and_decode_stages_on_coding_fixture() {
    timeout(PROBE_TIMEOUT, measure_cold_dflash2_stages())
        .await
        .expect("the cold DFlash2 stage breakdown probe must finish within 240 seconds");
}

async fn measure_cold_dflash2_stages() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    enable_draft_and_memory_logging();
    let mut paging_engine = load_paging_experiment_engine("dflash2_10gb_load").await;
    let cold_macos_file_cache = ColdMacosFileCache::start(&paging_engine.model_directory);
    serve_chat_phase(
        &mut paging_engine,
        WARMUP_REQUEST_ID,
        WARMUP_PROMPT_TOKENS,
        WARMUP_OUTPUT_TOKENS,
        "warmup",
    )
    .await;
    serve_chat_phase(
        &mut paging_engine,
        CALIBRATION_REQUEST_ID,
        CALIBRATION_PROMPT_TOKENS,
        CALIBRATION_OUTPUT_TOKENS,
        "calibration",
    )
    .await;
    serve_and_report_phase(
        &mut paging_engine,
        LONG_CODE_REQUEST_ID,
        LONG_PROMPT_TOKENS,
        MEASURED_OUTPUT_TOKENS,
        "long_code_5000",
    )
    .await;
    serve_and_report_phase(
        &mut paging_engine,
        SHORT_CODE_REQUEST_ID,
        SHORT_PROMPT_TOKENS,
        MEASURED_OUTPUT_TOKENS,
        "short_code",
    )
    .await;
    eprintln!(
        "[dflash2-10gb] macos_file_cache_sweeps={}",
        cold_macos_file_cache.finish()
    );
}

async fn serve_chat_phase(
    paging_engine: &mut PagingExperimentEngine,
    request_id: RequestId,
    prompt_token_count: usize,
    output_token_count: u16,
    phase_name: &str,
) -> Vec<u32> {
    let prompt_token_ids = code_prompt_token_ids(
        &paging_engine.model_directory,
        request_id,
        prompt_token_count,
        output_token_count,
    );
    run_generation_with_request_attribution(
        &mut paging_engine.engine,
        request_id,
        &prompt_token_ids,
        phase_name,
        output_token_count,
        &paging_engine.end_of_sequence_token_ids,
        GenerationSampling::SeededForCode,
        RequestAttribution::Disabled,
    )
    .await
}

async fn serve_and_report_phase(
    paging_engine: &mut PagingExperimentEngine,
    request_id: RequestId,
    prompt_token_count: usize,
    output_token_count: u16,
    phase_name: &str,
) {
    let _ = paging_engine
        .engine
        .take_direct_expert_fetch_counts_for_tests()
        .await;
    let evictions_before = paging_engine
        .engine
        .astro_expert_cache_statistics_for_tests()
        .await
        .expect("astro_expert_cache stats before")
        .eviction_count;
    let generated_tokens = serve_chat_phase(
        paging_engine,
        request_id,
        prompt_token_count,
        output_token_count,
        phase_name,
    )
    .await;
    report_phase_telemetry(
        paging_engine,
        phase_name,
        generated_tokens.len(),
        evictions_before,
    )
    .await;
}

async fn report_phase_telemetry(
    paging_engine: &PagingExperimentEngine,
    phase_name: &str,
    reply_token_count: usize,
    evictions_before: u64,
) {
    let stage_counts = last_reply_stage_counts(paging_engine).await;
    let fetch_counts = paging_engine
        .engine
        .take_direct_expert_fetch_counts_for_tests()
        .await
        .expect("direct fetch counts");
    let in_graph_counts = paging_engine
        .engine
        .in_graph_serving_counts_for_tests()
        .await
        .expect("in-graph counts");
    let astro_expert_cache_statistics = paging_engine
        .engine
        .astro_expert_cache_statistics_for_tests()
        .await
        .expect("astro_expert_cache stats after");
    let rounds = stage_counts.draft_round_count.max(1) as f64;
    let tokens = reply_token_count.max(1) as f64;
    eprintln!(
        "[dflash2-10gb] phase={phase_name} reply_tokens={reply_token_count} forwards={} rows={} draft_rounds={} tokens_per_forward={:.2}",
        stage_counts.reply_forward_count,
        stage_counts.reply_row_count,
        stage_counts.draft_round_count,
        tokens / stage_counts.reply_forward_count.max(1) as f64,
    );
    eprintln!(
        "[dflash2-10gb] phase={phase_name} per_round_ms: draft={:.2} verify={:.2} pick={:.2} keep={:.2} | lookup_read={:.2} lookup_bookkeeping={:.2} | evals(d/v/p/k)={:.1}/{:.1}/{:.1}/{:.1}",
        stage_counts.draft_nanoseconds as f64 / 1e6 / rounds,
        stage_counts.verify_nanoseconds as f64 / 1e6 / rounds,
        stage_counts.pick_nanoseconds as f64 / 1e6 / rounds,
        stage_counts.keep_nanoseconds as f64 / 1e6 / rounds,
        stage_counts.lookup_storage_read_nanoseconds as f64 / 1e6 / rounds,
        stage_counts.lookup_bookkeeping_nanoseconds() as f64 / 1e6 / rounds,
        stage_counts.draft_blocking_evaluations as f64 / rounds,
        stage_counts.verify_blocking_evaluations as f64 / rounds,
        stage_counts.pick_blocking_evaluations as f64 / rounds,
        stage_counts.keep_blocking_evaluations as f64 / rounds,
    );
    eprintln!(
        "[dflash2-10gb] phase={phase_name} per_token_fetch: layers={:.1} experts={:.1} mib={:.1} read_ms={:.2} total_ms={:.2} table_refused={} | in_graph_cum: attempted={} refused={} (would_grow={} cannot_seat={} no_table={}) grown={}",
        fetch_counts.fetched_into_table_layer_count as f64 / tokens,
        fetch_counts.fetched_into_table_expert_count as f64 / tokens,
        fetch_counts.fetched_into_table_bytes as f64 / BYTES_PER_MIB / tokens,
        fetch_counts.storage_read_nanoseconds as f64 / 1e6 / tokens,
        fetch_counts.direct_fetch_nanoseconds as f64 / 1e6 / tokens,
        fetch_counts.table_could_not_take_them_count,
        in_graph_counts.attempted_token_count,
        in_graph_counts.refused_token_count,
        in_graph_counts.would_grow_refusal_count,
        in_graph_counts.cannot_seat_refusal_count,
        in_graph_counts.layers_without_a_table,
        in_graph_counts.tables_grown_ahead_count,
    );
    eprintln!(
        "[dflash2-10gb] phase={phase_name} astro_expert_cache: resident_experts={} resident_gb={:.2} warm_tables={} table_evictions={} hand_offs={:?}",
        astro_expert_cache_statistics.entry_count,
        astro_expert_cache_statistics.resident_payload_byte_count as f64 / BYTES_PER_GB,
        astro_expert_cache_statistics.partial_layer_count,
        astro_expert_cache_statistics
            .eviction_count
            .saturating_sub(evictions_before),
        stage_counts.hand_offs,
    );
}

fn enable_draft_and_memory_logging() {
    let draft_and_memory_filter = tracing_subscriber::EnvFilter::new(
        "qwen4_hybrid::qwen3_5_text::inference_execution::drafting::draft_round_payoff=info,\
         qwen4_hybrid::qwen3_5_text::inference_execution::decode::decode_expert_memory_handoff=info,\
         qwen4_hybrid::qwen3_5_text::model::speculative::draft_round_costs=info,\
         qwen4_hybrid::qwen3_5_text::model::memory::capacity_reporting=info,\
         qwen4_hybrid::qwen3_5_text::model::memory::system_wired_governance=info,\
         astro_expert_cache::astro_expert_cache::reclamation=info",
    );
    let _ = tracing_subscriber::fmt()
        .with_env_filter(draft_and_memory_filter)
        .with_writer(std::io::stderr)
        .try_init();
}

#[tokio::test]
#[ignore = "verifies token-for-token DFlash2 parity and speedup on structured JSON and repetition penalty"]
#[serial]
async fn should_match_plain_decode_for_structured_json_and_repetition_penalty_with_dflash2() {
    timeout(PROBE_TIMEOUT, verify_constrained_dflash2_parity_and_speed())
        .await
        .expect("constrained DFlash2 parity contract must finish within 240 seconds");
}

async fn verify_constrained_dflash2_parity_and_speed() {
    use ipc_protocol::StructuredGenerationConstraint;
    use model_serving::structured_generation::StructuredTokenConstraint;
    use model_serving::{Qwen3_5ArtifactValidator, Qwen3_5Tokenizer};

    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let mut paging_engine = load_paging_experiment_engine("dflash2_constrained_parity").await;
    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(&paging_engine.model_directory, 20_480)
        .expect("artifact validates");
    let tokenizer =
        Qwen3_5Tokenizer::from_validated_artifact(&validated_artifact).expect("tokenizer");
    let prompt_tokens = code_prompt_token_ids(
        &paging_engine.model_directory,
        RequestId::new(99_001),
        128,
        64,
    );
    let json_constraint = StructuredTokenConstraint::compile(
        &StructuredGenerationConstraint::JsonObject,
        tokenizer.vocabulary_pieces(),
        paging_engine.end_of_sequence_token_ids.clone(),
        Vec::new(),
    )
    .expect("json constraint compiles");
    let image_pad_token_id = tokenizer.image_pad_token_id();
    assert_constrained_case_matches_plain(
        &mut paging_engine,
        "structured_json",
        (RequestId::new(99_001), RequestId::new(99_002)),
        &prompt_tokens,
        image_pad_token_id,
        Some(json_constraint),
        1_000,
    )
    .await;
    assert_constrained_case_matches_plain(
        &mut paging_engine,
        "repetition_penalty_1.15",
        (RequestId::new(99_003), RequestId::new(99_004)),
        &prompt_tokens,
        image_pad_token_id,
        None,
        1_150,
    )
    .await;
}

async fn assert_constrained_case_matches_plain(
    paging_engine: &mut PagingExperimentEngine,
    case_label: &str,
    (plain_id, drafted_id): (RequestId, RequestId),
    prompt_tokens: &[u32],
    image_pad_token_id: u32,
    structured_generation: Option<model_serving::structured_generation::StructuredTokenConstraint>,
    repetition_penalty_thousandths: u16,
) {
    let (plain_tokens, plain_tps, _) = run_constrained_greedy_request(
        paging_engine,
        plain_id,
        prompt_tokens,
        image_pad_token_id,
        64,
        structured_generation.clone(),
        repetition_penalty_thousandths,
        false,
    )
    .await;
    let (drafted_tokens, drafted_tps, rounds) = run_constrained_greedy_request(
        paging_engine,
        drafted_id,
        prompt_tokens,
        image_pad_token_id,
        64,
        structured_generation,
        repetition_penalty_thousandths,
        true,
    )
    .await;
    eprintln!(
        "[dflash2-constrained] {case_label}: plain={plain_tps:.1} tok/s vs drafted={drafted_tps:.1} tok/s (rounds={rounds}, tokens={})",
        drafted_tokens.len()
    );
    assert!(rounds > 0, "{case_label} must run speculative draft rounds");
    assert_eq!(
        drafted_tokens, plain_tokens,
        "DFlash2 {case_label} output must match plain greedy decode token-for-token"
    );
}

#[allow(clippy::too_many_arguments)]
async fn run_constrained_greedy_request(
    paging_engine: &mut PagingExperimentEngine,
    request_id: RequestId,
    prompt_token_ids: &[u32],
    image_pad_token_id: u32,
    output_tokens: u16,
    structured_generation: Option<model_serving::structured_generation::StructuredTokenConstraint>,
    repetition_penalty_thousandths: u16,
    drafting_enabled: bool,
) -> (Vec<u32>, f64, u64) {
    use model_serving::{GeneratedToken, InferenceEngine, TextInferenceRequest};

    paging_engine
        .engine
        .set_hosted_drafter_writes_replies_for_tests(drafting_enabled)
        .await
        .expect("toggle hosted drafter");
    let mut request = TextInferenceRequest::new_sampling(
        request_id,
        prompt_token_ids.to_vec(),
        output_tokens,
        0,
        1_000,
        None,
    )
    .with_thinking_configuration(false, None, Vec::new(), Vec::new())
    .with_image_pad_token_id(image_pad_token_id)
    .with_repetition_penalty_thousandths(repetition_penalty_thousandths);
    if let Some(constraint) = structured_generation {
        request = request.with_structured_generation(constraint);
    }
    paging_engine
        .engine
        .start_generation(request)
        .await
        .expect("generation starts");
    let mut generated_tokens = Vec::with_capacity(usize::from(output_tokens));
    let mut decode_started_at = None;
    while generated_tokens.len() < usize::from(output_tokens) {
        let token = paging_engine
            .engine
            .decode_next_token(request_id)
            .await
            .expect("decode advances");
        if let GeneratedToken::TokenId { token_id, .. } = token {
            decode_started_at.get_or_insert_with(std::time::Instant::now);
            generated_tokens.push(token_id);
            if paging_engine.end_of_sequence_token_ids.contains(&token_id) {
                break;
            }
        }
    }
    let elapsed_secs =
        decode_started_at.map_or(1e-6, |started| started.elapsed().as_secs_f64().max(1e-6));
    let steady_tokens = generated_tokens.len().saturating_sub(1).max(1) as f64;
    let stage_counts = last_reply_stage_counts(paging_engine).await;
    (
        generated_tokens,
        steady_tokens / elapsed_secs,
        stage_counts.draft_round_count,
    )
}
