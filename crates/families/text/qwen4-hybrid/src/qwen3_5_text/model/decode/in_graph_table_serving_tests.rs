//! How in-graph attempts are spaced after a refusal.

use std::sync::Arc;

use super::{
    InGraphLayerOutcome, InGraphLayerServing, InGraphTableServing,
    MAXIMUM_EXACT_TOKENS_AFTER_A_REFUSAL, SharedLayerOutcome, TableRefusal,
};
use crate::qwen3_5_text::expert_streaming::TableReadThrough;

/// How many tokens in a row wait before the next attempt is allowed.
fn exact_tokens_waited(in_graph_serving: &InGraphTableServing) -> u32 {
    let mut waited_token_count = 0;
    while in_graph_serving.waits_out_a_refusal() {
        waited_token_count += 1;
    }
    waited_token_count
}

#[test]
fn should_attempt_every_token_while_none_is_refused() {
    let in_graph_serving = InGraphTableServing::default();

    for _ in 0..3 {
        assert!(!in_graph_serving.waits_out_a_refusal());
        in_graph_serving.forget_refusals();
    }
}

#[test]
fn should_wait_twice_as_long_after_each_refusal_in_a_row_up_to_the_cap() {
    let in_graph_serving = InGraphTableServing::default();
    let mut waits = Vec::new();

    for _ in 0..8 {
        in_graph_serving.space_out_attempts_after_a_refusal();
        waits.push(exact_tokens_waited(&in_graph_serving));
    }

    assert_eq!(
        waits,
        vec![1, 2, 4, 8, 16, 32, 32, 32],
        "the wait doubles and stops at the cap"
    );
    assert_eq!(waits[5], MAXIMUM_EXACT_TOKENS_AFTER_A_REFUSAL);
}

#[test]
fn should_wait_one_token_again_after_a_served_token_ends_a_run_of_refusals() {
    let in_graph_serving = InGraphTableServing::default();
    for _ in 0..4 {
        in_graph_serving.space_out_attempts_after_a_refusal();
        exact_tokens_waited(&in_graph_serving);
    }

    in_graph_serving.forget_refusals();
    in_graph_serving.space_out_attempts_after_a_refusal();

    assert_eq!(exact_tokens_waited(&in_graph_serving), 1);
}

#[test]
fn should_serve_no_forward_and_report_no_refusal_before_a_forward_begins() {
    let in_graph_serving = InGraphTableServing::default();

    assert!(!in_graph_serving.is_serving_forward());
    assert!(!in_graph_serving.forward_was_refused());
    assert_eq!(in_graph_serving.counts().attempted_token_count, 0);
}

/// Adds a layer to the forward in progress with the outcome its lookup left.
fn add_layer_with_outcome(in_graph_serving: &InGraphTableServing, outcome: InGraphLayerOutcome) {
    let shared_outcome = Arc::new(SharedLayerOutcome::default());
    *shared_outcome.lock() = outcome;
    in_graph_serving
        .layer_servings
        .borrow_mut()
        .push(InGraphLayerServing {
            layer_index: 0,
            assignment_count: 8,
            table_payload_bytes: 0,
            expert_capacity: 256,
            outcome: shared_outcome,
        });
}

#[test]
fn should_serve_a_forward_whose_lookups_all_served() {
    let in_graph_serving = InGraphTableServing::default();
    in_graph_serving.window.open();
    add_layer_with_outcome(
        &in_graph_serving,
        InGraphLayerOutcome::Served(TableReadThrough::default()),
    );

    assert!(
        !in_graph_serving
            .conclude_forward()
            .expect("every lookup ran")
    );

    assert_eq!(in_graph_serving.counts().refused_token_count, 0);
    assert_eq!(
        in_graph_serving.layer_servings.borrow().len(),
        1,
        "the servings are kept for recording"
    );
}

#[test]
fn should_serve_a_refused_token_again_and_not_refuse_its_exact_rerun() {
    let in_graph_serving = InGraphTableServing::default();
    in_graph_serving.window.open();
    add_layer_with_outcome(
        &in_graph_serving,
        InGraphLayerOutcome::Refused(Some(TableRefusal::WouldGrow)),
    );
    in_graph_serving.window.mark_refused();

    assert!(
        in_graph_serving
            .conclude_forward()
            .expect("a refusal is not an error")
    );
    // The forward ends; the token is run again the exact way, and that
    // forward is concluded too, with the window closed and no lookups.
    in_graph_serving.window.close();
    let exact_rerun_was_refused = in_graph_serving.conclude_forward().expect("no lookups");

    assert!(
        !exact_rerun_was_refused,
        "an exact forward has no lookup to refuse it"
    );
    let counts = in_graph_serving.counts();
    assert_eq!(counts.refused_token_count, 1);
    assert_eq!(counts.would_grow_refusal_count, 1);
    assert!(in_graph_serving.layer_servings.borrow().is_empty());
    assert!(
        in_graph_serving.waits_out_a_refusal(),
        "the token after a refusal is served exactly"
    );
}

#[test]
fn should_fail_a_forward_nobody_refused_whose_lookup_never_ran() {
    let in_graph_serving = InGraphTableServing::default();
    in_graph_serving.window.open();
    add_layer_with_outcome(&in_graph_serving, InGraphLayerOutcome::NotRun);

    assert!(in_graph_serving.conclude_forward().is_err());
}

#[test]
fn should_not_fail_the_next_exact_forward_after_an_in_graph_forward_failed() {
    let in_graph_serving = InGraphTableServing::default();
    in_graph_serving.window.open();
    // The evaluation failed before this lookup ran, so nothing concluded it.
    add_layer_with_outcome(&in_graph_serving, InGraphLayerOutcome::NotRun);

    in_graph_serving.end_forward();

    assert!(in_graph_serving.layer_servings.borrow().is_empty());
    assert!(
        !in_graph_serving
            .conclude_forward()
            .expect("the exact forward has no lookups of its own"),
        "an exact forward is not refused"
    );
}

#[test]
fn should_count_a_refusal_for_want_of_seats_by_its_own_reason() {
    let in_graph_serving = InGraphTableServing::default();
    in_graph_serving.window.open();
    add_layer_with_outcome(
        &in_graph_serving,
        InGraphLayerOutcome::Refused(Some(TableRefusal::CannotSeatEveryExpert)),
    );
    add_layer_with_outcome(&in_graph_serving, InGraphLayerOutcome::Refused(None));
    in_graph_serving.window.mark_refused();

    assert!(
        in_graph_serving
            .conclude_forward()
            .expect("a refusal is not an error")
    );

    let counts = in_graph_serving.counts();
    assert_eq!(counts.cannot_seat_refusal_count, 1);
    assert_eq!(counts.would_grow_refusal_count, 0);
    assert_eq!(
        counts.refused_token_count, 1,
        "one token, however many layers"
    );
}

struct SyntheticIdentityRouteLookup;

impl graph_host_step::HostStep for SyntheticIdentityRouteLookup {
    fn run(
        &mut self,
        inputs: graph_host_step::HostStepInputs<'_>,
        output: &mut [u8],
    ) -> Result<(), graph_host_step::HostStepFailed> {
        let input_bytes = inputs.bytes(0).ok_or(graph_host_step::HostStepFailed)?;
        if input_bytes.len() != output.len() {
            return Err(graph_host_step::HostStepFailed);
        }
        output.copy_from_slice(input_bytes);
        Ok(())
    }
}

fn measure_routed_lookup_counts(
    runtime: &runtime_integration::MlxRuntime,
    expert_count: i32,
    experts_per_token: i32,
    layer_count: usize,
    use_read_once_gpu_barrier: bool,
) -> graph_host_step::EvaluationCounts {
    let table = runtime
        .zeros(&[expert_count, 32], mlx_bridge::MlxDtype::Float32)
        .expect("synthetic expert table allocates");
    let router = runtime
        .zeros(&[32, expert_count], mlx_bridge::MlxDtype::Float32)
        .expect("synthetic router allocates");
    let mut hidden_state = runtime
        .zeros(&[1, 32], mlx_bridge::MlxDtype::Float32)
        .expect("synthetic hidden state allocates");
    runtime
        .evaluate_arrays(&[&table, &router, &hidden_state])
        .expect("synthetic weights evaluate");

    graph_host_step::set_fast_synch(true);
    let counts_before = graph_host_step::evaluation_counts();
    for _ in 0..layer_count {
        let router_logits = runtime.matmul(&hidden_state, &router).expect("router");
        let top_indices = runtime
            .argpartition_axis(&router_logits, expert_count - experts_per_token, -1)
            .expect("argpartition");
        let selected_routes = runtime
            .astype(
                &runtime
                    .slice(
                        &top_indices,
                        &[0, expert_count - experts_per_token],
                        &[1, expert_count],
                        &[1, 1],
                    )
                    .expect("slice routes"),
                mlx_bridge::MlxDtype::UInt32,
            )
            .expect("u32 routes");
        let raw_table_slots = graph_host_step::append_host_step(
            &[&selected_routes],
            graph_host_step::HostStepOutput {
                shape: &[1, experts_per_token],
                dtype: mlx_bridge::MlxDtype::UInt32,
            },
            Box::new(SyntheticIdentityRouteLookup),
        )
        .expect("host step joins graph");
        // Mirrors `Qwen3_5Model::read_once_on_the_graphics_processor`: two
        // zero-copy GPU reshapes funnel all downstream gathers through a single
        // GPU wait on the host step's output.
        let table_slots = if use_read_once_gpu_barrier {
            let flattened = runtime.reshape(&raw_table_slots, &[-1]).expect("flatten");
            runtime
                .reshape(&flattened, &[1, experts_per_token])
                .expect("restore shape")
        } else {
            raw_table_slots
        };
        let gate_gather = runtime.take_axis(&table, &table_slots, 0).expect("gate");
        let up_gather = runtime.take_axis(&table, &table_slots, 0).expect("up");
        let down_gather = runtime.take_axis(&table, &table_slots, 0).expect("down");
        let combined = runtime
            .add(
                &gate_gather,
                &runtime.add(&up_gather, &down_gather).expect("sum"),
            )
            .expect("combine");
        let reduced = runtime.sum_axis(&combined, 1, false).expect("reduce");
        hidden_state = runtime.add(&hidden_state, &reduced).expect("residual");
    }
    runtime
        .evaluate_arrays(&[&hidden_state])
        .expect("single-eval multi-layer token completes");
    let counts = graph_host_step::evaluation_counts().since(counts_before);
    graph_host_step::set_fast_synch(false);
    counts
}

#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_pin_in_graph_lookup_waits_at_two_per_layer_for_256_and_512_expert_geometries() {
    let runtime = runtime_integration::MlxRuntime::initialize(
        runtime_integration::MlxMemoryLimits::new(1024 * 1024 * 1024, 256 * 1024 * 1024)
            .expect("valid test memory limits"),
    )
    .expect("direct MLX runtime initializes");
    const LAYER_COUNT: usize = 6;
    // Covers both 256-expert (Qwen4-35B-A3B, top_k=8) and 512-expert
    // (Qwen4-Flash-Next, top_k=10) sparse MoE geometries (issue #2570).
    for (expert_count, experts_per_token) in [(256, 8), (512, 10)] {
        let with_barrier = measure_routed_lookup_counts(
            &runtime,
            expert_count,
            experts_per_token,
            LAYER_COUNT,
            true,
        );
        assert_eq!(with_barrier.blocking_evaluations, 1);
        assert_eq!(
            with_barrier.cpu_primitives, LAYER_COUNT as u64,
            "geometry ({expert_count}, top_k={experts_per_token}) must run exactly 1 CPU primitive per lookup"
        );
        assert_eq!(
            with_barrier.cross_stream_waits,
            (LAYER_COUNT * 2) as u64,
            "geometry ({expert_count}, top_k={experts_per_token}) must stay pinned at the irreducible 2.0 cross-stream waits per lookup"
        );

        let without_barrier = measure_routed_lookup_counts(
            &runtime,
            expert_count,
            experts_per_token,
            LAYER_COUNT,
            false,
        );
        assert!(
            without_barrier.cross_stream_waits > with_barrier.cross_stream_waits,
            "without the read-once GPU barrier, multi-consumer layers must incur extra cross-stream waits (got {} vs {})",
            without_barrier.cross_stream_waits,
            with_barrier.cross_stream_waits
        );
    }
}
