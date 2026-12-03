//! What the streamed-reply journeys share: the code prompt, the greedy
//! reply two ways of serving are compared on, and reading one long prompt.
//! How fast a model replies is measured only by `cargo xtask measure-speed`.

use std::path::Path;

use ipc_protocol::RequestId;
use model_serving::{InferenceEngine, TextInferenceRequest};

use crate::serving_acceptance::support::performance_attribution::{
    GenerationSampling, PagingExperimentEngine, RequestAttribution,
    run_generation_with_request_attribution,
};

const WARMUP_REQUEST_ID: RequestId = RequestId::new(98_501);
const WARMUP_PROMPT_TOKEN_COUNT: usize = 500;
const WARMUP_OUTPUT_TOKEN_COUNT: u16 = 50;
/// The warm-up every case serves first: its request, prompt tokens and
/// tokens written.
const WARMUP_SHAPE: (RequestId, usize, u16) = (
    WARMUP_REQUEST_ID,
    WARMUP_PROMPT_TOKEN_COUNT,
    WARMUP_OUTPUT_TOKEN_COUNT,
);
/// The model's id as prompts name it: its folder's name.
pub(super) fn model_id_of(model_directory: &Path) -> String {
    model_directory
        .file_name()
        .and_then(|name| name.to_str())
        .expect("the model directory has a UTF-8 name")
        .to_owned()
}

/// Whether the configured model routes tokens to experts; a dense model's
/// configuration names none.
pub fn model_has_experts(model_directory: &Path) -> bool {
    std::fs::read_to_string(model_directory.join("config.json"))
        .is_ok_and(|config_text| config_text.contains("\"num_experts\""))
}

/// A short reply two ways of serving are compared on: past the
/// sparse-attention budget of a lane-mixing model, and short enough to
/// read twice in a comparison's budget.
pub(super) const COMPARED_PROMPT_TOKEN_COUNT: usize = 2_600;
pub(super) const COMPARED_OUTPUT_TOKEN_COUNT: u16 = 96;

/// Writes the greedy reply to the compared Romeo and Juliet summary on the
/// engine as it is set up, and returns its tokens.
pub(super) async fn write_compared_greedy_reply(
    paging_engine: &mut PagingExperimentEngine,
    request_id: RequestId,
    phase_name: &str,
) -> Vec<u32> {
    let model_id = model_id_of(&paging_engine.model_directory);
    let prompt_token_ids =
        crate::serving_acceptance::support::romeo_and_juliet::prepare_romeo_and_juliet_three_paragraph_summary_prompt(
            &paging_engine.model_directory,
            &model_id,
            request_id,
            COMPARED_PROMPT_TOKEN_COUNT,
            COMPARED_OUTPUT_TOKEN_COUNT,
        );
    run_generation_with_request_attribution(
        &mut paging_engine.engine,
        request_id,
        &prompt_token_ids,
        phase_name,
        COMPARED_OUTPUT_TOKEN_COUNT,
        &paging_engine.end_of_sequence_token_ids,
        GenerationSampling::Greedy,
        RequestAttribution::Disabled,
    )
    .await
}

/// The engine's own stage tally of the last reply it wrote, which a drafted
/// reply always leaves.
pub(super) async fn last_reply_stage_counts(
    paging_engine: &PagingExperimentEngine,
) -> model_serving::ReplyStageCounts {
    use model_serving::Qwen3_5TextEngineTestControls;
    paging_engine
        .engine
        .last_reply_stage_counts_for_tests()
        .await
        .expect("the engine reports its reply stages")
        .expect("a drafted reply leaves its stage counts")
}

/// How many leading tokens two replies share.
pub(super) fn agreeing_prefix_length(first_reply: &[u32], second_reply: &[u32]) -> usize {
    first_reply
        .iter()
        .zip(second_reply)
        .take_while(|(first_token, second_token)| first_token == second_token)
        .count()
}

/// How a reply token finds the table slots of its routed experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RouteLookup {
    /// A lookup inside the token's graph, as the engine serves.
    InsideTheGraph,
    /// Each layer's route copied to the host, as the engine served before.
    OnTheHost,
}

/// The prompt every measured reply answers: real Python source for the
/// model to continue. Code is the only work these journeys measure, because
/// writing code is what most people use Astronomical for.
pub(super) fn code_prompt_token_ids(
    model_directory: &Path,
    request_id: RequestId,
    prompt_token_count: usize,
    output_token_count: u16,
) -> Vec<u32> {
    use crate::serving_acceptance::support::{romeo_and_juliet, source_code_prompt};
    romeo_and_juliet::prepare_instructed_source_prompt(
        source_code_prompt::SOURCE_CODE_CONTINUATION,
        model_directory,
        &model_id_of(model_directory),
        request_id,
        prompt_token_count,
        output_token_count,
    )
}

/// A long prompt's size and the few tokens written after it: the same
/// 5,000 tokens for every model, a dense one included, since reading the
/// prompt is the thing measured.
const LONG_PROMPT_TOKEN_COUNT: usize = 5_000;
const TOKENS_WRITTEN_AFTER_A_LONG_PROMPT: u16 = 16;
const LONG_PROMPT_REQUEST_ID: RequestId = RequestId::new(98_504);

/// Serves the warm-up, then one 5,000-token code prompt read once with a
/// few tokens written after it, on any text engine (issue #2585). The
/// `status=success` line of `phase_name` gives the request's and the
/// reply's seconds; their difference is the time to the first token.
pub(super) async fn serve_warmup_and_read_a_long_prompt(
    engine: &mut impl InferenceEngine<Request = TextInferenceRequest>,
    served_model: (&Path, &[u32]),
    phase_name: &str,
) -> Vec<u32> {
    let as_code = (
        GenerationSampling::SeededForCode,
        RequestAttribution::Disabled,
    );
    let warmup_phase = "long_prompt_reading_warmup";
    serve_one_prompt(engine, served_model, as_code, WARMUP_SHAPE, warmup_phase).await;
    let long_prompt_shape = (
        LONG_PROMPT_REQUEST_ID,
        LONG_PROMPT_TOKEN_COUNT,
        TOKENS_WRITTEN_AFTER_A_LONG_PROMPT,
    );
    let counts_before_the_prompt = graph_host_step::evaluation_counts();
    let written_token_ids =
        serve_one_prompt(engine, served_model, as_code, long_prompt_shape, phase_name).await;
    report_prompt_evaluations(phase_name, counts_before_the_prompt);
    report_memory_after_the_reply(phase_name);
    assert!(
        !written_token_ids.is_empty(),
        "{phase_name}: nothing was written after the prompt"
    );
    written_token_ids
}

/// One request of `(request id, prompt tokens, tokens to write)`, for
/// `(sampling, attribution)`, on the model `(folder, end tokens)`.
async fn serve_one_prompt(
    engine: &mut impl InferenceEngine<Request = TextInferenceRequest>,
    (model_directory, end_of_sequence_token_ids): (&Path, &[u32]),
    (generation_sampling, request_attribution): (GenerationSampling, RequestAttribution),
    (request_id, prompt_token_count, output_token_count): (RequestId, usize, u16),
    phase_name: &str,
) -> Vec<u32> {
    let prompt_token_ids = code_prompt_token_ids(
        model_directory,
        request_id,
        prompt_token_count,
        output_token_count,
    );
    run_generation_with_request_attribution(
        engine,
        request_id,
        &prompt_token_ids,
        phase_name,
        output_token_count,
        end_of_sequence_token_ids,
        generation_sampling,
        request_attribution,
    )
    .await
}

/// What MLX did for the long prompt and its few tokens, from its own
/// evaluator: how long the GPU was busy and how often work was handed over.
/// The request's wall time less the GPU's busy time is the GPU waiting for
/// the host: host-side work that a change can add or remove while the
/// arithmetic stays the same (issue #2585).
fn report_prompt_evaluations(
    phase_name: &str,
    counts_before_the_prompt: graph_host_step::EvaluationCounts,
) {
    let prompt_counts = graph_host_step::evaluation_counts().since(counts_before_the_prompt);
    #[expect(
        clippy::cast_precision_loss,
        reason = "nanoseconds of one request, far inside f64's exact range"
    )]
    let gpu_busy_seconds = prompt_counts.gpu_busy_nanoseconds as f64 / 1e9;
    eprintln!(
        "[prompt-evaluations] phase={phase_name} gpu_busy_seconds={gpu_busy_seconds:.3} blocking_evaluations={} asynchronous_evaluations={} waits_for_submitted_arrays={} gpu_primitives={} cpu_primitives={} gpu_command_buffers={}",
        prompt_counts.blocking_evaluations,
        prompt_counts.asynchronous_evaluations,
        prompt_counts.waits_for_submitted_arrays,
        prompt_counts.gpu_primitives,
        prompt_counts.cpu_primitives,
        prompt_counts.gpu_command_buffers,
    );
}

/// MLX's active and peak memory once the measured reply is written, in GB of
/// 2^30 bytes, so the same reply can be compared for memory between engines
/// as well as for speed (issue #2585). The peak is MLX's since an engine last
/// reset it, so it bounds the reply from above.
fn report_memory_after_the_reply(phase_name: &str) {
    const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;
    let active_bytes = mlx_bridge::active_memory_bytes().unwrap_or(0);
    let peak_bytes = mlx_bridge::peak_memory_bytes().unwrap_or(0);
    eprintln!(
        "[reply-memory] phase={phase_name} active_gb={:.2} peak_gb={:.2}",
        active_bytes as f64 / BYTES_PER_GIGABYTE,
        peak_bytes as f64 / BYTES_PER_GIGABYTE
    );
}
