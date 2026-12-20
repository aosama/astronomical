use std::time::Duration;

use ipc_protocol::{ModelLoadInFlight, ModelLoadStage};
use tokio::time::Instant;

use super::{
    MAXIMUM_MODEL_LOAD_MULTIPLIER, ModelLoadBudget, NEURAL_ENGINE_COMPILE_STALL_MULTIPLIER,
};

#[tokio::test(start_paused = true)]
async fn should_keep_base_timeout_when_no_progress_is_reported() {
    let base_timeout = Duration::from_secs(60);
    let started_at = Instant::now();
    let mut budget = ModelLoadBudget::start(started_at, base_timeout);

    assert_eq!(budget.next_deadline(), started_at + base_timeout);
    assert_eq!(budget.effective_timeout_millis(), 60_000);

    // Negative: opening metadata-only announcement and zero-unit repeats must
    // not push a silent hang past the base timeout.
    budget.observe_model_load_in_flight(
        started_at + Duration::from_secs(30),
        &ModelLoadInFlight::for_model("hung/model"),
    );
    budget.observe_model_load_in_flight(
        started_at + Duration::from_secs(45),
        &ModelLoadInFlight::for_model("hung/model").with_progress(0, 4, 45_000),
    );

    assert_eq!(budget.next_deadline(), started_at + base_timeout);
    assert_eq!(budget.effective_timeout_millis(), 60_000);
}

#[tokio::test(start_paused = true)]
async fn should_extend_stall_deadline_when_entering_neural_engine_compilation() {
    let base_timeout = Duration::from_secs(60);
    let started_at = Instant::now();
    let mut budget = ModelLoadBudget::start(started_at, base_timeout);

    let entered_at = started_at + Duration::from_secs(5);
    budget.observe_model_load_in_flight(
        entered_at,
        &ModelLoadInFlight::for_model("ane/model")
            .with_stage(ModelLoadStage::CompilingNeuralEngine)
            .with_progress(0, 6, 5_000),
    );

    let expected_stall_deadline =
        entered_at + base_timeout * NEURAL_ENGINE_COMPILE_STALL_MULTIPLIER;
    assert_eq!(budget.next_deadline(), expected_stall_deadline);
    assert_eq!(budget.effective_timeout_millis(), 185_000);

    // Negative: repeating the same stage and unit count must not extend again.
    budget.observe_model_load_in_flight(
        entered_at + Duration::from_secs(50),
        &ModelLoadInFlight::for_model("ane/model")
            .with_stage(ModelLoadStage::CompilingNeuralEngine)
            .with_progress(0, 6, 55_000),
    );
    assert_eq!(budget.next_deadline(), expected_stall_deadline);
}

#[tokio::test(start_paused = true)]
async fn should_advance_deadline_with_completed_units_and_clamp_at_hard_cap() {
    let base_timeout = Duration::from_secs(60);
    let started_at = Instant::now();
    let hard_cap_deadline = started_at + base_timeout * MAXIMUM_MODEL_LOAD_MULTIPLIER;
    let mut budget = ModelLoadBudget::start(started_at, base_timeout);

    let first_chunk_at = started_at + Duration::from_secs(20);
    budget.observe_model_load_in_flight(
        first_chunk_at,
        &ModelLoadInFlight::for_model("ane/model")
            .with_stage(ModelLoadStage::CompilingNeuralEngine)
            .with_progress(1, 6, 20_000),
    );
    assert_eq!(
        budget.next_deadline(),
        first_chunk_at + base_timeout * NEURAL_ENGINE_COMPILE_STALL_MULTIPLIER
    );

    // Boundary: advancing further near the end of the hard cap must never pass
    // `started_at + base_timeout * MAXIMUM_MODEL_LOAD_MULTIPLIER`.
    let late_chunk_at = started_at + Duration::from_secs(250);
    budget.observe_model_load_in_flight(
        late_chunk_at,
        &ModelLoadInFlight::for_model("ane/model")
            .with_stage(ModelLoadStage::CompilingNeuralEngine)
            .with_progress(5, 6, 250_000),
    );
    assert_eq!(budget.next_deadline(), hard_cap_deadline);
    assert_eq!(budget.effective_timeout_millis(), 300_000);
}

#[tokio::test(start_paused = true)]
async fn should_advance_non_ane_loads_by_base_timeout_only_when_units_increase() {
    let base_timeout = Duration::from_secs(60);
    let started_at = Instant::now();
    let mut budget = ModelLoadBudget::start(started_at, base_timeout);

    let step_one_at = started_at + Duration::from_secs(25);
    budget.observe_model_load_in_flight(
        step_one_at,
        &ModelLoadInFlight::for_model("gpu/large-model").with_progress(1, 4, 25_000),
    );
    assert_eq!(budget.next_deadline(), step_one_at + base_timeout);

    // Negative: regressive or duplicate unit reports must not move the deadline.
    budget.observe_model_load_in_flight(
        step_one_at + Duration::from_secs(10),
        &ModelLoadInFlight::for_model("gpu/large-model").with_progress(1, 4, 35_000),
    );
    budget.observe_model_load_in_flight(
        step_one_at + Duration::from_secs(20),
        &ModelLoadInFlight::for_model("gpu/large-model").with_progress(0, 4, 45_000),
    );
    assert_eq!(budget.next_deadline(), step_one_at + base_timeout);
}

#[tokio::test(start_paused = true)]
async fn should_handle_zero_base_timeout_without_extending_or_panicking() {
    let started_at = Instant::now();
    let mut budget = ModelLoadBudget::start(started_at, Duration::ZERO);

    budget.observe_model_load_in_flight(
        started_at,
        &ModelLoadInFlight::for_model("ane/model")
            .with_stage(ModelLoadStage::CompilingNeuralEngine)
            .with_progress(1, 2, 0),
    );

    assert_eq!(budget.next_deadline(), started_at);
    assert_eq!(budget.effective_timeout_millis(), 0);
}

#[tokio::test(start_paused = true)]
async fn should_apply_compile_multiplier_when_entering_after_prior_units_and_revert_when_leaving() {
    let base_timeout = Duration::from_secs(60);
    let started_at = Instant::now();
    let mut budget = ModelLoadBudget::start(started_at, base_timeout);

    // Step 1: non-ANE progress advances by 1x base timeout.
    let step_one_at = started_at + Duration::from_secs(10);
    budget.observe_model_load_in_flight(
        step_one_at,
        &ModelLoadInFlight::for_model("ane/model").with_progress(1, 4, 10_000),
    );
    assert_eq!(budget.next_deadline(), step_one_at + base_timeout);

    // Step 2: entering CompilingNeuralEngine grants the 3x compile stall window
    // even before the next discrete unit completes.
    let compile_enter_at = started_at + Duration::from_secs(20);
    budget.observe_model_load_in_flight(
        compile_enter_at,
        &ModelLoadInFlight::for_model("ane/model")
            .with_stage(ModelLoadStage::CompilingNeuralEngine)
            .with_progress(1, 4, 20_000),
    );
    let expected_compile_deadline =
        compile_enter_at + base_timeout * NEURAL_ENGINE_COMPILE_STALL_MULTIPLIER;
    assert_eq!(budget.next_deadline(), expected_compile_deadline);

    // Step 3: leaving CompilingNeuralEngine back to stage=None uses the 1x base
    // window on subsequent unit progress (never shrinking an existing deadline).
    let post_compile_at = started_at + Duration::from_secs(180);
    budget.observe_model_load_in_flight(
        post_compile_at,
        &ModelLoadInFlight::for_model("ane/model").with_progress(2, 4, 180_000),
    );
    assert_eq!(budget.next_deadline(), post_compile_at + base_timeout);
}

#[tokio::test(start_paused = true)]
async fn should_clamp_huge_base_timeout_forward_instead_of_expiring_immediately() {
    let started_at = Instant::now();
    let budget = ModelLoadBudget::start(started_at, Duration::MAX);

    assert!(budget.next_deadline() > started_at + Duration::from_secs(86_400));
    assert!(budget.effective_timeout_millis() > 86_400_000);
}
