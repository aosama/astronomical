use engine_core::speculative_decoding::tree_rows::TreeRows;
use engine_core::structured_generation::StructuredTokenConstraint;
use ipc_protocol::StructuredGenerationConstraint;
use text_generation::ThinkingBudgetState;

use super::sequential_constrained_verification::{
    SequentialLogitConstraints, apply_host_logit_bias, apply_host_repetition_penalty,
    matched_path_step_confidences, pick_host_token_from_logits,
};
use super::speculation_session_admission::VerificationTokenChoice;

fn json_vocabulary() -> Vec<String> {
    vec![
        "{".to_owned(),        // 0
        "\"".to_owned(),       // 1
        "a".to_owned(),        // 2
        ":".to_owned(),        // 3
        "1".to_owned(),        // 4
        "}".to_owned(),        // 5
        "\u{0007}".to_owned(), // 6: control char illegal everywhere in JSON
        "<eos>".to_owned(),    // 7
    ]
}

fn plain_thinking_state() -> ThinkingBudgetState {
    ThinkingBudgetState::new(false, None, Vec::new(), Vec::new())
        .expect("visible-answer thinking state builds")
}

#[test]
fn should_match_plain_sequential_json_structured_generation_token_for_token() {
    let constraint = StructuredTokenConstraint::compile(
        &StructuredGenerationConstraint::JsonObject,
        json_vocabulary(),
        vec![7],
        Vec::new(),
    )
    .expect("json constraint compiles");

    // Draft proposes `{"a":1}`: anchor `{` (0), drafts `"` (1), `a` (2), `"` (1), `:` (3), `1` (4), `}` (5).
    // Raw logits intentionally peak at illegal token `bad` (6) on every row so
    // only sequential grammar masking forces the legal JSON token!
    let tree_rows = TreeRows::from_linear_chain(0, &[1, 2, 1, 3, 4, 5]);
    let per_row_logits = vec![
        vec![0.0, 5.0, 1.0, 0.0, 0.0, 0.0, 9.0, 0.0], // after `{`: `"` (1) is highest legal
        vec![0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 9.0, 0.0], // after `{"`: `a` (2)
        vec![0.0, 5.0, 1.0, 0.0, 0.0, 0.0, 9.0, 0.0], // after `{"a`: `"` (1)
        vec![0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 9.0, 0.0], // after `{"a"`: `:` (3)
        vec![0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 9.0, 0.0], // after `{"a":`: `1` (4)
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 9.0, 0.0], // after `{"a":1`: `}` (5)
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 5.0], // after `{"a":1}`: `<eos>` (7)
    ];

    let mut constraints = SequentialLogitConstraints {
        repetition_penalty_thousandths: 1_000,
        penalized_token_ids: Vec::new(),
        structured_generation: Some(constraint),
        thinking_budget_state: plain_thinking_state(),
    };
    let kept = constraints
        .verify_tree_rows_from_host_logits(
            &tree_rows,
            10,
            &per_row_logits,
            VerificationTokenChoice::HighestLogit,
            0,
        )
        .expect("sequential structured verification succeeds");
    assert_eq!(kept.rows, vec![0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(kept.next_token_id, 7);
}

#[test]
fn should_apply_sequential_repetition_penalty_matching_plain_decode_at_every_step() {
    // Anchor token 0 is penalized before row 0's pick; then accepted token 1 is
    // added to penalized_token_ids before row 1's pick, flipping row 1 from 1 to 2!
    let tree_rows = TreeRows::from_linear_chain(0, &[1, 1]);
    let per_row_logits = vec![
        vec![4.0, 3.5, 1.0], // token 0 penalized by 1.5 -> 2.67, so token 1 (3.5) wins!
        vec![1.0, 4.0, 3.5], // token 1 NOW penalized by 1.5 -> 2.67, so token 2 (3.5) wins (mismatch draft 1)!
        vec![9.0, 0.0, 0.0], // never reached
    ];
    let mut constraints = SequentialLogitConstraints {
        repetition_penalty_thousandths: 1_500,
        penalized_token_ids: Vec::new(),
        structured_generation: None,
        thinking_budget_state: plain_thinking_state(),
    };
    let kept = constraints
        .verify_tree_rows_from_host_logits(
            &tree_rows,
            0,
            &per_row_logits,
            VerificationTokenChoice::HighestLogit,
            0,
        )
        .expect("sequential repetition penalty verification succeeds");
    assert_eq!(kept.rows, vec![0, 1]);
    assert_eq!(kept.next_token_id, 2);
}

#[test]
fn should_preserve_seeded_top_k_top_p_parity_with_penalized_and_masked_logits() {
    let tree_rows = TreeRows::from_linear_chain(0, &[1, 2]);
    let per_row_logits = vec![
        vec![2.0, 5.0, 4.5, -3.0],
        vec![1.0, 4.8, 5.2, -2.0],
        vec![3.0, 1.0, 2.0, 6.0],
    ];
    let choice = VerificationTokenChoice::TopKTopP {
        temperature_thousandths: 700,
        top_k: 3,
        top_p_thousandths: 900,
    };
    let mut first_run = SequentialLogitConstraints {
        repetition_penalty_thousandths: 1_200,
        penalized_token_ids: vec![0],
        structured_generation: None,
        thinking_budget_state: plain_thinking_state(),
    };
    let mut second_run = first_run.clone();
    let kept_first = first_run
        .verify_tree_rows_from_host_logits(&tree_rows, 5, &per_row_logits, choice, 42)
        .expect("first seeded run succeeds");
    let kept_second = second_run
        .verify_tree_rows_from_host_logits(&tree_rows, 5, &per_row_logits, choice, 42)
        .expect("second seeded run succeeds");
    assert_eq!(kept_first, kept_second);
}

#[test]
fn should_reject_out_of_range_repetition_penalty_and_empty_logits() {
    let mut logits = vec![1.0, -2.0];
    assert!(apply_host_repetition_penalty(&mut logits, &[0], 999).is_err());
    assert!(apply_host_repetition_penalty(&mut logits, &[0], 2_001).is_err());
    assert!(pick_host_token_from_logits(&[], VerificationTokenChoice::HighestLogit, 0, 1).is_err());
    assert!(
        pick_host_token_from_logits(
            &[1.0, 2.0],
            VerificationTokenChoice::TopKTopP {
                temperature_thousandths: 800,
                top_k: 2,
                top_p_thousandths: 1_001,
            },
            0,
            1
        )
        .is_err()
    );
}

#[test]
fn should_mask_trailing_padded_logits_sanitize_nans_and_align_branching_confidences() {
    // Trailing padded vocabulary slots beyond bias length must be masked to -inf.
    let mut padded_logits = vec![1.0, 2.0, 99.0];
    apply_host_logit_bias(&mut padded_logits, &[0.0, -5.0]);
    assert_eq!(padded_logits[0], 1.0);
    assert_eq!(padded_logits[1], -3.0);
    assert_eq!(padded_logits[2], f32::NEG_INFINITY);

    // NaN logits must not poison TopKTopP candidate ordering.
    let picked = pick_host_token_from_logits(
        &[f32::NAN, 4.0, f32::NAN, 1.0],
        VerificationTokenChoice::TopKTopP {
            temperature_thousandths: 700,
            top_k: 2,
            top_p_thousandths: 900,
        },
        7,
        1,
    )
    .expect("top-k sampling skips NaNs");
    assert!(picked == 1 || picked == 3);

    // Branching tree: root 0 -> child 1 (cond 0.8), child 2 (cond 0.5); child 2 -> child 3 (cond 0.7).
    // Kept path [0, 2] accepted child 2 (0.5) and rejected child 3 (0.7).
    let tree_rows = TreeRows {
        token_ids: vec![10, 11, 12, 13],
        parent_rows: vec![None, Some(0), Some(0), Some(2)],
        depths: vec![0, 1, 1, 2],
    };
    let kept = engine_core::speculative_decoding::tree_rows::KeptChain {
        rows: vec![0, 2],
        next_token_id: 99,
    };
    let step_confidences = vec![0.8f32, 0.5, 0.7];
    let confidences = matched_path_step_confidences(&tree_rows, &kept, &step_confidences);
    assert_eq!(confidences.len(), 2);
    assert!((confidences[0] - 0.5).abs() < 1e-6);
    assert!((confidences[1] - 0.7).abs() < 1e-6);
}

#[test]
fn should_route_repetition_penalty_only_rounds_to_gpu_and_keep_grammar_on_host() {
    let sampled_20 = VerificationTokenChoice::TopKTopP {
        temperature_thousandths: 1_000,
        top_k: 20,
        top_p_thousandths: 950,
    };
    let sampled_100 = VerificationTokenChoice::TopKTopP {
        temperature_thousandths: 1_000,
        top_k: 100,
        top_p_thousandths: 950,
    };
    let sampled_unbounded = VerificationTokenChoice::TopKTopP {
        temperature_thousandths: 1_000,
        top_k: 0,
        top_p_thousandths: 950,
    };

    // Positive: pure repetition penalty within rows <= 32 and 1 <= top_k <= 64 stays on GPU.
    let penalty_only = SequentialLogitConstraints {
        repetition_penalty_thousandths: 1_150,
        penalized_token_ids: vec![1, 2, 3],
        structured_generation: None,
        thinking_budget_state: plain_thinking_state(),
    };
    assert!(!penalty_only.requires_host_raw_logits(8, sampled_20));
    assert!(!penalty_only.requires_host_raw_logits(32, VerificationTokenChoice::HighestLogit));

    // Boundary: >32 tree rows, top_k == 0, or top_k > 64 falls back safely to host raw logits.
    assert!(penalty_only.requires_host_raw_logits(33, sampled_20));
    assert!(penalty_only.requires_host_raw_logits(8, sampled_100));
    assert!(penalty_only.requires_host_raw_logits(8, sampled_unbounded));

    // Negative: active structured grammar constraint always retains raw logits on host.
    let constraint = StructuredTokenConstraint::compile(
        &StructuredGenerationConstraint::JsonObject,
        json_vocabulary(),
        vec![7],
        Vec::new(),
    )
    .expect("json constraint compiles");
    let grammar_active = SequentialLogitConstraints {
        repetition_penalty_thousandths: 1_000,
        penalized_token_ids: Vec::new(),
        structured_generation: Some(constraint),
        thinking_budget_state: plain_thinking_state(),
    };
    assert!(grammar_active.requires_host_raw_logits(4, sampled_20));
}
