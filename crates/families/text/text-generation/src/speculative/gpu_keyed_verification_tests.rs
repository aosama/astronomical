use engine_core::speculative_decoding::tree_rows::TreeRows;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{append_target_token_choice_evaluation_arrays, build_target_token_choice_arrays};
use crate::speculative::draft_round_target::{EvaluatedTargetTokenChoices, RoundTree};
use crate::speculative::speculation_session_admission::VerificationTokenChoice;

fn make_test_runtime() -> MlxRuntime {
    let limits = MlxMemoryLimits::new(512 << 20, 128 << 20).expect("limits valid");
    MlxRuntime::initialize(limits).expect("runtime initializes")
}

fn round_tree_with_choice<'a>(
    rows: &'a TreeRows,
    choice: VerificationTokenChoice,
    constrained: bool,
) -> RoundTree<'a> {
    RoundTree {
        tree_rows: rows,
        anchor_position: 10,
        tap_layer_ids: &[],
        target_token_choice: choice,
        keyed_seed: 0x1234_5678_9abc_def0,
        gpu_repetition_penalty: None,
        retain_raw_logits_for_constraints: constrained,
    }
}

#[test]
#[file_serial]
fn should_select_highest_logit_or_keyed_picked_tokens_on_gpu() {
    let runtime = make_test_runtime();
    let tree_rows = TreeRows::from_linear_chain(4, &[7, 9]);
    let mut host_logits = vec![-5.0_f32; 3 * 128];
    for (row_idx, hot_col) in [(0, 11), (1, 22), (2, 33)] {
        host_logits[row_idx * 128 + hot_col] = 9.0 - row_idx as f32;
    }
    let logits = runtime
        .array_from_f32(&host_logits, &[1, 3, 128])
        .expect("logits upload");

    let greedy = RoundTree::greedy(&tree_rows, 10, &[]);
    let greedy_out =
        build_target_token_choice_arrays(&runtime, &logits, &greedy).expect("greedy picks");
    let mut eval_roots = Vec::new();
    append_target_token_choice_evaluation_arrays(&greedy_out, &mut eval_roots);
    runtime.evaluate_arrays(&eval_roots).expect("evaluates");
    let EvaluatedTargetTokenChoices::HighestLogit { argmax_token_ids } = greedy_out else {
        panic!("expected HighestLogit");
    };
    assert_eq!(
        argmax_token_ids.to_vec_u32().expect("u32"),
        vec![11, 22, 33]
    );

    let sampled = round_tree_with_choice(
        &tree_rows,
        VerificationTokenChoice::TopKTopP {
            temperature_thousandths: 600,
            top_k: 16,
            top_p_thousandths: 950,
        },
        false,
    );
    let sampled_out =
        build_target_token_choice_arrays(&runtime, &logits, &sampled).expect("sampled picks");
    let mut sampled_roots = Vec::new();
    append_target_token_choice_evaluation_arrays(&sampled_out, &mut sampled_roots);
    runtime.evaluate_arrays(&sampled_roots).expect("evaluates");
    assert!(!matches!(
        sampled_out,
        EvaluatedTargetTokenChoices::RawLogits { .. }
    ));
}

#[test]
#[file_serial]
fn should_retain_raw_logits_when_constraints_require_host_verification_or_wide_top_k_falls_back() {
    let runtime = make_test_runtime();
    let tree_rows = TreeRows::from_linear_chain(2, &[5]);
    let logits = runtime
        .array_from_f32(&vec![0.25_f32; 2 * 128], &[1, 2, 128])
        .expect("logits upload");

    let constrained =
        round_tree_with_choice(&tree_rows, VerificationTokenChoice::HighestLogit, true);
    let constrained_out =
        build_target_token_choice_arrays(&runtime, &logits, &constrained).expect("constrained");
    assert!(matches!(
        constrained_out,
        EvaluatedTargetTokenChoices::RawLogits { .. }
    ));

    let wide = round_tree_with_choice(
        &tree_rows,
        VerificationTokenChoice::TopKTopP {
            temperature_thousandths: 700,
            top_k: 80,
            top_p_thousandths: 900,
        },
        false,
    );
    let wide_out = build_target_token_choice_arrays(&runtime, &logits, &wide).expect("wide top_k");
    assert!(matches!(
        wide_out,
        EvaluatedTargetTokenChoices::TopKTopP { .. }
    ));
}
