//! What the draft vocabulary changes in a drafted reply's rounds, on one
//! loaded model with a multi-token-prediction head.
//!
//! The head's drafts score either the draft vocabulary's rows of the output
//! head or every row. One loaded model writes the same code reply at
//! temperature 0.7 both ways, the order flipped each pass, with one, two
//! and three drafts a round, and the engine's own stage tally gives each
//! reply's rounds: drafting, verifying, picking and keeping, and how many
//! tokens a round kept. Time a token is those stages' total over the reply's
//! tokens, so prompt reading and the first token stay out of it.
//!
//! The target picks every token with noise keyed by position, so a draft
//! vocabulary can change how many drafts are kept but never which tokens
//! are written; the journey prints how far the two replies agree, which
//! only several-row rounding can shorten.
//!
//! Run with `cargo measure draft-vocabulary-rounds --configuration PATH`,
//! whose `model_directory` names a model with a head (Tiel Coder
//! oQ6e-MTP). About a minute and a half.
//!
//! Read on Tiel Coder, held whole, on an M5 Pro: 11.96 against 11.31 ms a
//! token with one draft, 11.77 against 10.15 with two and 12.70 against
//! 10.78 with three, whole output head against draft vocabulary.

use std::time::Duration;

use ipc_protocol::RequestId;
use model_serving::Qwen3_5TextEngineTestControls;
use serial_test::serial;

use super::streamed_reply_requests::{
    agreeing_prefix_length, code_prompt_token_ids, last_reply_stage_counts,
};
use crate::serving_acceptance::support::performance_attribution::{
    GenerationSampling, PagingExperimentEngine, RequestAttribution, load_paging_experiment_engine,
    run_generation_with_request_attribution,
};

const PROMPT_TOKEN_COUNT: usize = 1_000;
const REPLY_TOKEN_COUNT: u16 = 300;
/// Passes a draft count, each writing the reply both ways in flipped order.
const PASS_COUNT: u64 = 3;
const DRAFT_COUNTS: [u32; 3] = [1, 2, 3];
const JOURNEY_BUDGET: Duration = Duration::from_secs(600);
const FIRST_REQUEST_ID: u64 = 98_801;

/// One drafted reply's rounds, as the engine tallied them.
struct ReplyRounds {
    token_ids: Vec<u32>,
    round_count: u64,
    draft_nanoseconds: u64,
    verify_nanoseconds: u64,
    stage_nanoseconds: u64,
    /// What MLX handed between the host and the GPU while the reply was
    /// written: kernels dispatched, blocking evaluations, and the GPU's own
    /// busy time, whose gap to the stage time is the GPU waiting on the host.
    hand_offs: graph_host_step::EvaluationCounts,
}

impl ReplyRounds {
    fn milliseconds_a_token(&self) -> f64 {
        self.stage_nanoseconds as f64 / 1e6 / self.token_ids.len().max(1) as f64
    }

    fn tokens_a_round(&self) -> f64 {
        self.token_ids.len() as f64 / self.round_count.max(1) as f64
    }
}

#[tokio::test]
#[ignore = "writes drafted code replies with and without the draft vocabulary on an installed model with a head"]
#[serial]
async fn should_report_drafted_rounds_with_and_without_the_draft_vocabulary() {
    tokio::time::timeout(JOURNEY_BUDGET, compare_draft_vocabularies())
        .await
        .expect("the draft vocabulary comparison must finish within its budget");
}

async fn compare_draft_vocabularies() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let mut paging_engine = load_paging_experiment_engine("draft_vocabulary_model_load").await;
    let mut next_request_id = FIRST_REQUEST_ID;
    // The first reply warms the kernels and the head; it is not measured.
    write_reply(&mut paging_engine, (true, 1), &mut next_request_id).await;
    for draft_count in DRAFT_COUNTS {
        let mut with_vocabulary = Vec::new();
        let mut whole_output_head = Vec::new();
        for pass_index in 0..PASS_COUNT {
            let vocabulary_first = pass_index % 2 == 0;
            for is_serving in [vocabulary_first, !vocabulary_first] {
                let reply = write_reply(
                    &mut paging_engine,
                    (is_serving, draft_count),
                    &mut next_request_id,
                )
                .await;
                if is_serving {
                    with_vocabulary.push(reply);
                } else {
                    whole_output_head.push(reply);
                }
            }
        }
        report_cell(draft_count, &with_vocabulary, &whole_output_head);
    }
}

async fn write_reply(
    paging_engine: &mut PagingExperimentEngine,
    (is_serving, draft_count): (bool, u32),
    next_request_id: &mut u64,
) -> ReplyRounds {
    let engine = &paging_engine.engine;
    engine
        .set_draft_vocabulary_serving_for_tests(is_serving)
        .await
        .expect("the model holds a draft vocabulary");
    engine
        .set_multi_token_prediction_draft_tokens_for_tests(draft_count)
        .await
        .expect("the engine takes the draft count");
    let request_id = RequestId::new(*next_request_id);
    *next_request_id += 1;
    let prompt_token_ids = code_prompt_token_ids(
        &paging_engine.model_directory,
        request_id,
        PROMPT_TOKEN_COUNT,
        REPLY_TOKEN_COUNT,
    );
    let token_ids = run_generation_with_request_attribution(
        &mut paging_engine.engine,
        request_id,
        &prompt_token_ids,
        "draft_vocabulary_reply",
        REPLY_TOKEN_COUNT,
        &paging_engine.end_of_sequence_token_ids,
        GenerationSampling::SeededForCode,
        RequestAttribution::Disabled,
    )
    .await;
    let stage_counts = last_reply_stage_counts(paging_engine).await;
    ReplyRounds {
        token_ids,
        round_count: stage_counts.draft_round_count,
        draft_nanoseconds: stage_counts.draft_nanoseconds,
        verify_nanoseconds: stage_counts.verify_nanoseconds,
        stage_nanoseconds: stage_counts.draft_nanoseconds
            + stage_counts.verify_nanoseconds
            + stage_counts.pick_nanoseconds
            + stage_counts.keep_nanoseconds,
        hand_offs: stage_counts.hand_offs,
    }
}

/// One line a way of drafting, from the median pass, and how far the
/// replies of the two ways agree.
fn report_cell(
    draft_count: u32,
    with_vocabulary: &[ReplyRounds],
    whole_output_head: &[ReplyRounds],
) {
    for (label, replies) in [
        ("draft_vocabulary", with_vocabulary),
        ("whole_output_head", whole_output_head),
    ] {
        let median_reply = median_by_time_a_token(replies);
        let rounds = median_reply.round_count.max(1);
        eprintln!(
            "[draft-vocabulary-rounds] draft_tokens={draft_count} way={label} ms_a_token={:.2} (passes {}) tokens_a_round={:.2} draft_us_a_round={} verify_us_a_round={}",
            median_reply.milliseconds_a_token(),
            pass_times_text(replies),
            median_reply.tokens_a_round(),
            median_reply.draft_nanoseconds / rounds / 1_000,
            median_reply.verify_nanoseconds / rounds / 1_000,
        );
        let hand_offs = &median_reply.hand_offs;
        eprintln!(
            "[draft-vocabulary-rounds] draft_tokens={draft_count} way={label} gpu_busy_ms_a_token={:.2} gpu_kernels_a_round={} blocking_evaluations_a_round={:.1} cross_stream_waits_a_round={:.1}",
            hand_offs.gpu_busy_nanoseconds as f64
                / 1e6
                / median_reply.token_ids.len().max(1) as f64,
            hand_offs.gpu_primitives / rounds,
            hand_offs.blocking_evaluations as f64 / rounds as f64,
            hand_offs.cross_stream_waits as f64 / rounds as f64,
        );
    }
    eprintln!(
        "[draft-vocabulary-rounds] draft_tokens={draft_count} replies_agree_for={} of {} tokens",
        agreeing_prefix_length(
            &with_vocabulary[0].token_ids,
            &whole_output_head[0].token_ids
        ),
        whole_output_head[0].token_ids.len()
    );
}

fn median_by_time_a_token(replies: &[ReplyRounds]) -> &ReplyRounds {
    let mut ordered = replies.iter().collect::<Vec<_>>();
    ordered.sort_by(|left, right| {
        left.milliseconds_a_token()
            .total_cmp(&right.milliseconds_a_token())
    });
    ordered[ordered.len() / 2]
}

fn pass_times_text(replies: &[ReplyRounds]) -> String {
    replies
        .iter()
        .map(|reply| format!("{:.2}", reply.milliseconds_a_token()))
        .collect::<Vec<_>>()
        .join("/")
}
