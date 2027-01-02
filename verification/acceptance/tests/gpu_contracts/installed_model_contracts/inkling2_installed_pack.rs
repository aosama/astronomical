//! What the Inkling 2 Mini journey needs to find the pack, read its
//! reference fixture and compare a reply with the reference's (issue #2775).

use std::path::PathBuf;

use config::AstronomicalConfig;

/// The id discovery gives the published pack.
const PACK_MODEL_ID: &str = "Inkling-2-Mini-4bit";

/// Finds an installed Inkling-2 model directory by model id, falling back to
/// `PACK_MODEL_ID` when omitted.
pub(super) fn inkling2_model_directory_by_id(model_id: &str) -> PathBuf {
    AstronomicalConfig::load_from_development_location()
        .expect("the standard Astronomical configuration should load for model acceptance")
        .find_configured_model_directory_by_id(model_id)
        .expect("the configured model directories are readable")
        .unwrap_or_else(|| panic!("no configured model directory holds {model_id}"))
}

/// Finds the pack under the configured model directories, by the rules
/// the daemon registers models by.
pub(super) fn inkling2_model_directory() -> PathBuf {
    inkling2_model_directory_by_id(PACK_MODEL_ID)
}

/// The token ids one entry of the reference fixture lists.
pub(super) fn reference_token_ids(token_id_list: &serde_json::Value) -> Vec<u32> {
    let listed_token_ids = token_id_list.as_array().expect("a token id list");
    let mut token_ids = Vec::with_capacity(listed_token_ids.len());
    for listed_token_id in listed_token_ids {
        let token_id = listed_token_id.as_u64().expect("a token id is a number");
        token_ids.push(u32::try_from(token_id).expect("a token id fits u32"));
    }
    token_ids
}

/// The widest gap between the reference's top two logits at which another
/// correct implementation may still pick the runner-up. Two implementations
/// that round float32 differently part ways only where the reference nearly
/// tied: on the published pack they parted at gaps of 0.0 (an exact tie) and
/// 0.16, and agreed at other steps as close as 0.08, so below this bound
/// either token is an honest rounding outcome. Above it, a different token
/// is a defect.
const NEAR_TIE_LOGIT_GAP: f32 = 0.25;

/// Checks a greedy reply against the reference token for token. Where they
/// first differ, the reference must have recorded a near-tie at that step;
/// past it the two continuations are different texts and are not compared.
pub(super) fn assert_reply_follows_the_reference(
    reply_token_ids: &[u32],
    reference_entry: &serde_json::Value,
    reply_name: &str,
) {
    let reference_reply = reference_token_ids(&reference_entry["reply_token_ids"]);
    let reference_gaps = reference_entry["reply_top_two_logit_gaps"]
        .as_array()
        .expect("the reference records its top-two logit gaps");
    let Some(reply_position) = first_difference(reply_token_ids, &reference_reply) else {
        assert_eq!(
            reply_token_ids, reference_reply,
            "{reply_name}: the reply must be the reference's, through its end"
        );
        return;
    };
    let reference_gap = reference_gaps[reply_position]
        .as_f64()
        .expect("a logit gap is a number") as f32;
    assert!(
        reference_gap <= NEAR_TIE_LOGIT_GAP,
        "{reply_name}: token {reply_position} differs from the reference where its top two \
         logits stood {reference_gap} apart, which is no near-tie: engine {reply_token_ids:?}, \
         reference {reference_reply:?}"
    );
}

/// Where two replies first name different tokens, if anywhere within the
/// shorter of the two.
fn first_difference(reply_token_ids: &[u32], reference_reply: &[u32]) -> Option<usize> {
    let compared_pairs = reply_token_ids.iter().zip(reference_reply);
    for (reply_position, (reply_token_id, reference_token_id)) in compared_pairs.enumerate() {
        if reply_token_id != reference_token_id {
            return Some(reply_position);
        }
    }
    None
}

/// One user question, decoded greedily, built from the JSON the daemon
/// sends. A thinking budget of zero asks for a direct answer.
pub(super) fn greedy_chat_command(
    model_id: &str,
    question: &str,
    thinking_budget: Option<u16>,
) -> ipc_protocol::ChatGenerationCommand {
    serde_json::from_value(serde_json::json!({
        "request_id": 1,
        "model": model_id,
        "messages": [{"role": "user", "content": question}],
        "tools": [],
        "tool_choice": {"kind": "auto"},
        "settings": {
            "max_output_tokens": 128,
            "temperature_thousandths": 0,
            "top_p_thousandths": null,
            "seed": null,
            "thinking_budget": thinking_budget,
        },
    }))
    .expect("the chat command is well formed")
}

#[test]
fn should_accept_a_reply_identical_to_the_reference() {
    let reference_entry = serde_json::json!({"reply_token_ids": [5, 6, 7], "reply_top_two_logit_gaps": [3.0, 3.0, 3.0]});
    assert_reply_follows_the_reference(&[5, 6, 7], &reference_entry, "identical");
}

#[test]
fn should_accept_a_reply_that_parts_ways_at_a_recorded_near_tie() {
    let reference_entry = serde_json::json!({"reply_token_ids": [5, 6, 7], "reply_top_two_logit_gaps": [3.0, 0.25, 3.0]});
    assert_reply_follows_the_reference(&[5, 9, 1], &reference_entry, "near tie at the bound");
}

#[test]
#[should_panic(expected = "which is no near-tie")]
fn should_refuse_a_reply_that_parts_ways_at_a_decisive_step() {
    let reference_entry = serde_json::json!({"reply_token_ids": [5, 6, 7], "reply_top_two_logit_gaps": [3.0, 0.26, 3.0]});
    assert_reply_follows_the_reference(&[5, 9, 7], &reference_entry, "decisive");
}

#[test]
#[should_panic(expected = "through its end")]
fn should_refuse_a_reply_that_stops_short_of_the_reference() {
    let reference_entry = serde_json::json!({"reply_token_ids": [5, 6, 7], "reply_top_two_logit_gaps": [3.0, 3.0, 3.0]});
    assert_reply_follows_the_reference(&[5, 6], &reference_entry, "short");
}
