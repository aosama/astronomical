//! A streamed reply written in draft tree rounds by a hosted DFlash drafter,
//! against the same reply written one token a forward (issue #2330).
//!
//! The first journey compares: one loaded model writes one greedy reply
//! twice, with the drafter silent and with it proposing. Every token of
//! either reply is the target's own pick. On a dense model the two replies
//! must be equal: its tree pass gives every row the bits its one-token step
//! gives (issue #2599). On a mixture-of-experts model a tree pass is several
//! rows through the gathered expert kernels, which round a several-row pass
//! differently from a one-row one, so the two replies part where two tokens
//! are nearly tied (on a 35B-A3B the logits move by up to 1.6 between row
//! counts; `cargo test-streaming-draft-tree-verification` holds each tree
//! row to that); there the journey reports how far they agree and fails
//! only when they part at the first token. The drafted reply
//! must have run rounds and the plain
//! one none, or the comparison proves nothing.
//!
//! Run with `cargo test-hosted-drafter-reply --configuration PATH`, whose
//! `model_directory` names a model packaged with a DFlash drafter and whose
//! `paging_experiment.maximum_mlx_memory_gigabytes` sets the limit. About
//! forty seconds.

use ipc_protocol::RequestId;
use model_serving::Qwen3_5TextEngineTestControls;
use serial_test::serial;
use tokio::time::{Duration, timeout};

use super::streamed_reply_requests as reply_requests;
use crate::serving_acceptance::support::performance_attribution as engine_support;
use engine_support::PagingExperimentEngine;

const PLAIN_REQUEST_ID: RequestId = RequestId::new(98_701);
const DRAFTED_REQUEST_ID: RequestId = RequestId::new(98_702);
const PROOF_TIMEOUT: Duration = Duration::from_secs(120);

#[tokio::test]
#[ignore = "compares one greedy reply drafted and plain on an installed streamed model with a DFlash drafter"]
#[serial]
async fn should_begin_a_drafted_greedy_reply_as_the_plain_reply_begins() {
    timeout(PROOF_TIMEOUT, compare_greedy_replies())
        .await
        .expect("the hosted drafter proof must finish within its budget");
}

fn phase_name(hosted_drafter_writes_replies: bool) -> String {
    if hosted_drafter_writes_replies {
        "hosted_drafter_proposing".to_owned()
    } else {
        "hosted_drafter_silent".to_owned()
    }
}

async fn compare_greedy_replies() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let mut paging_engine =
        engine_support::load_paging_experiment_engine("hosted_drafter_model_load").await;
    let (plain_reply, plain_round_count) =
        write_greedy_reply(&mut paging_engine, PLAIN_REQUEST_ID, false).await;
    let (drafted_reply, drafted_round_count) =
        write_greedy_reply(&mut paging_engine, DRAFTED_REQUEST_ID, true).await;
    eprintln!(
        "[hosted-drafter-proof] reply_tokens={} plain_rounds={plain_round_count} drafted_rounds={drafted_round_count}",
        plain_reply.len()
    );
    assert_eq!(
        plain_round_count, 0,
        "the plain reply must be written without a round"
    );
    assert!(
        drafted_round_count > 0,
        "the drafted reply must run rounds for the comparison to prove anything"
    );
    assert!(
        plain_reply.len() > 1,
        "the compared reply must be more than one token"
    );
    assert_drafting_left_nothing_unaccounted(&paging_engine).await;
    let mut agreeing_token_count = 0;
    while agreeing_token_count < plain_reply.len().min(drafted_reply.len())
        && plain_reply[agreeing_token_count] == drafted_reply[agreeing_token_count]
    {
        agreeing_token_count += 1;
    }
    eprintln!(
        "[hosted-drafter-proof] agreeing_tokens={agreeing_token_count} of {}",
        plain_reply.len()
    );
    assert!(
        agreeing_token_count > 0,
        "a drafted reply must begin as the plain reply does"
    );
    // On an M5+ GPU a dense model's tree pass gives every row the bits its
    // one-token step gives (issue #2599): its projections are register-ordered
    // and its attention is row-exact. On GPUs without M5 matrix units (issue
    // #2649), dense targets serve in MLX's own layout and are held to rounding
    // just like mixture-of-experts targets.
    if !reply_requests::model_has_experts(&paging_engine.model_directory)
        && loaded_with_register_ordered_kernels(&paging_engine.load_result)
    {
        assert_eq!(
            agreeing_token_count,
            plain_reply.len(),
            "a dense model's drafted greedy reply must equal the plain one"
        );
    }
}

fn loaded_with_register_ordered_kernels(load_result: &model_serving::EngineLoadResult) -> bool {
    matches!(
        load_result.custom_metal_kernels_event(),
        Some(ipc_protocol::WorkerEvent::CustomMetalKernelsChanged {
            custom_metal_kernels,
        }) if custom_metal_kernels
            .in_use
            .iter()
            .any(|kernel_id| kernel_id == "row_batched_matmul")
    )
}

/// Writes the greedy reply with the drafter proposing or silent; returns
/// its tokens and the draft rounds it ran.
async fn write_greedy_reply(
    paging_engine: &mut PagingExperimentEngine,
    request_id: RequestId,
    hosted_drafter_writes_replies: bool,
) -> (Vec<u32>, u64) {
    paging_engine
        .engine
        .set_hosted_drafter_writes_replies_for_tests(hosted_drafter_writes_replies)
        .await
        .expect("the engine takes the drafter's part");
    let reply_token_ids = reply_requests::write_compared_greedy_reply(
        paging_engine,
        request_id,
        &phase_name(hosted_drafter_writes_replies),
    )
    .await;
    let draft_round_count = paging_engine
        .engine
        .last_reply_stage_counts_for_tests()
        .await
        .expect("the engine keeps the last reply's stages")
        .map_or(0, |stages| stages.draft_round_count);
    (reply_token_ids, draft_round_count)
}

/// The most a drafted reply may leave in none of the memory ledger's
/// accounts: the ledger's own margin as a share of the limit, or the fixed
/// allowance below when that is larger.
const MAXIMUM_UNACCOUNTED_PERMILLE_OF_LIMIT: u64 = 20;
/// What a drafted reply on the dense 27B leaves between rounds whatever the
/// limit: 0.27 GB at 12, 18 and 24 GB, and nothing after a reply with the
/// drafter silent. A round's kept rows are committed lazily and evaluated
/// with the next forward, so the stored state they replace is still held
/// when the round is measured (issue #2572). Before the drafter's own
/// weights were counted at a tight limit the figure at 12 GB was 1.22 GB,
/// which this bound exists to catch.
const DRAFTING_UNACCOUNTED_ALLOWANCE_GB: f64 = 0.3;
const BYTES_PER_GB: f64 = 1_073_741_824.0;

/// Reads the latest measured memory-governor ledger summary for `paging_engine`.
pub(super) async fn measured_memory_governor_reading(
    paging_engine: &PagingExperimentEngine,
) -> memory_policy::ledger::LedgerReading {
    paging_engine
        .engine
        .memory_governor_reading_for_tests()
        .await
        .expect("the engine answers for its ledger")
        .expect("an engine that has served replies has measured forwards")
}

/// Over every forward since the load, the silent reply's and the drafted
/// reply's, what MLX held beyond the ledger's accounts.
pub(super) async fn assert_drafting_left_nothing_unaccounted(
    paging_engine: &PagingExperimentEngine,
) {
    let ledger_reading = measured_memory_governor_reading(paging_engine).await;
    let largest_unaccounted_gb = ledger_reading.largest_unaccounted_bytes as f64 / BYTES_PER_GB;
    let margin_gb = (ledger_reading.accounts.limit_bytes / 1_000
        * MAXIMUM_UNACCOUNTED_PERMILLE_OF_LIMIT) as f64
        / BYTES_PER_GB;
    let allowed_gb = margin_gb.max(DRAFTING_UNACCOUNTED_ALLOWANCE_GB);
    eprintln!(
        "[hosted-drafter-proof] measured_steps={} largest_unaccounted_gb={largest_unaccounted_gb:.3} allowed_gb={allowed_gb:.3}",
        ledger_reading.observed_step_count,
    );
    assert!(
        largest_unaccounted_gb <= allowed_gb,
        "a drafted reply left {largest_unaccounted_gb:.3} GB in none of the ledger's accounts; {allowed_gb:.3} GB is allowed"
    );
}
