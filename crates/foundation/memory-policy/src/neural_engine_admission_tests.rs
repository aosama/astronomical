use super::{
    NeuralEnginePrefillAdmission, NeuralEnginePrefillMemoryRequirements,
    TieredNeuralEngineReclamationInputs, TieredNeuralEngineReclamationPlan,
    chunk_fits_beside_programs, plan_tiered_neural_engine_reclamation,
};

const GIBIBYTE: u64 = 1024 * 1024 * 1024;
const MODEL_STATE_AND_PROGRAMS: u64 = (5 + 1 + 13) * GIBIBYTE;

fn requirements(active_memory_ceiling_bytes: u64) -> NeuralEnginePrefillMemoryRequirements {
    NeuralEnginePrefillMemoryRequirements {
        resident_model_payload_bytes: 5 * GIBIBYTE,
        one_chunk_state_bytes: GIBIBYTE,
        program_bytes: 13 * GIBIBYTE,
        active_memory_ceiling_bytes,
    }
}

#[test]
fn should_admit_programs_that_fit_beside_the_model() {
    assert_eq!(
        requirements(32 * GIBIBYTE).decide(),
        NeuralEnginePrefillAdmission::Admitted
    );
}

#[test]
fn should_admit_at_exactly_the_ceiling() {
    assert_eq!(
        requirements(MODEL_STATE_AND_PROGRAMS).decide(),
        NeuralEnginePrefillAdmission::Admitted
    );
}

#[test]
fn should_refuse_one_byte_below_the_ceiling() {
    assert_eq!(
        requirements(MODEL_STATE_AND_PROGRAMS - 1).decide(),
        NeuralEnginePrefillAdmission::Refused {
            required_bytes: MODEL_STATE_AND_PROGRAMS,
        }
    );
}

#[test]
fn should_refuse_instead_of_wrapping_when_the_inputs_overflow() {
    let overflowing = NeuralEnginePrefillMemoryRequirements {
        resident_model_payload_bytes: u64::MAX,
        one_chunk_state_bytes: u64::MAX,
        program_bytes: u64::MAX,
        active_memory_ceiling_bytes: u64::MAX - 1,
    };

    assert!(matches!(
        overflowing.decide(),
        NeuralEnginePrefillAdmission::Refused { .. }
    ));
}

#[test]
fn should_let_a_chunk_that_fits_use_the_programs() {
    assert!(chunk_fits_beside_programs(
        10 * GIBIBYTE,
        13 * GIBIBYTE,
        32 * GIBIBYTE
    ));
}

#[test]
fn should_let_a_chunk_reach_exactly_the_ceiling() {
    assert!(chunk_fits_beside_programs(
        19 * GIBIBYTE,
        13 * GIBIBYTE,
        32 * GIBIBYTE
    ));
}

#[test]
fn should_keep_a_chunk_one_byte_past_the_ceiling_on_the_gpu() {
    assert!(!chunk_fits_beside_programs(
        19 * GIBIBYTE + 1,
        13 * GIBIBYTE,
        32 * GIBIBYTE
    ));
}

#[test]
fn should_keep_a_chunk_on_the_gpu_instead_of_wrapping() {
    assert!(!chunk_fits_beside_programs(
        u64::MAX,
        u64::MAX,
        u64::MAX - 1
    ));
}

fn tiered_inputs(
    previous_ceiling_bytes: u64,
    new_ceiling_bytes: u64,
) -> TieredNeuralEngineReclamationInputs {
    TieredNeuralEngineReclamationInputs {
        previous_ceiling_bytes,
        new_ceiling_bytes,
        prefill_enabled_by_config: true,
        prefill_currently_attached: true,
        prefill_stood_down_for_memory_ceiling: false,
        resident_model_payload_bytes: 22 * GIBIBYTE,
        one_chunk_state_bytes: 0,
        prefill_program_bytes: GIBIBYTE,
    }
}

#[test]
fn should_run_only_tier1_trim_when_lowered_ceiling_still_admits_ane_prefill() {
    let plan = plan_tiered_neural_engine_reclamation(tiered_inputs(36 * GIBIBYTE, 24 * GIBIBYTE));
    assert_eq!(
        plan,
        TieredNeuralEngineReclamationPlan {
            release_idle_vision_and_slab_pools: true,
            release_prefill_handles_to_gpu: None,
            readmit_prefill_from_cache: false,
        }
    );
}

#[test]
fn should_run_tier1_and_tier2_release_when_lowered_ceiling_drops_below_admission_floor() {
    let plan = plan_tiered_neural_engine_reclamation(tiered_inputs(36 * GIBIBYTE, 22 * GIBIBYTE));
    assert_eq!(
        plan,
        TieredNeuralEngineReclamationPlan {
            release_idle_vision_and_slab_pools: true,
            release_prefill_handles_to_gpu: Some(23 * GIBIBYTE),
            readmit_prefill_from_cache: false,
        }
    );
}

#[test]
fn should_run_tier3_readmission_when_raised_ceiling_recovers_after_memory_stand_down() {
    let mut inputs = tiered_inputs(20 * GIBIBYTE, 32 * GIBIBYTE);
    inputs.prefill_currently_attached = false;
    inputs.prefill_stood_down_for_memory_ceiling = true;
    assert_eq!(
        plan_tiered_neural_engine_reclamation(inputs),
        TieredNeuralEngineReclamationPlan {
            release_idle_vision_and_slab_pools: false,
            release_prefill_handles_to_gpu: None,
            readmit_prefill_from_cache: true,
        }
    );

    // Negative: raising while config disables ANE prefill or without an earlier
    // memory stand-down must never re-admit unexpectedly.
    let mut disabled = inputs;
    disabled.prefill_enabled_by_config = false;
    assert!(!plan_tiered_neural_engine_reclamation(disabled).readmit_prefill_from_cache);

    let mut not_stood_down = inputs;
    not_stood_down.prefill_stood_down_for_memory_ceiling = false;
    assert!(!plan_tiered_neural_engine_reclamation(not_stood_down).readmit_prefill_from_cache);

    // Boundary: raising to 1 byte below admission must not re-admit yet.
    let mut one_byte_short = inputs;
    one_byte_short.new_ceiling_bytes = 23 * GIBIBYTE - 1;
    assert!(!plan_tiered_neural_engine_reclamation(one_byte_short).readmit_prefill_from_cache);
}
