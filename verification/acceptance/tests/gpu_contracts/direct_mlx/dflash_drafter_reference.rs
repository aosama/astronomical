//! The Rust DFlash drafters, both generations, against z-lab's own MLX
//! reference.
//!
//! `fixtures/dflash_reference` holds, per generation, a tiny drafter with
//! random weights run through the reference `dflash/model_mlx.py` for two
//! rounds (the generator sits beside them). The second round appends context
//! past the 8-row sliding window and starts at position 12, so the window cut,
//! absolute RoPE positions and context growth are all exercised; the DFlash
//! fixture adds a full-attention layer that keeps every context row and sees
//! the block both ways, beside a sliding layer whose block is causal. Both run
//! in float32 on the CPU, where float32 products are exact, so the hidden
//! rows and logits must agree to float32 rounding, and for DFlash2 the
//! greedy path and kept candidates must agree exactly. A served drafter is
//! bf16; this fixture stays float32 so the comparison is not a bf16 rounding.

use std::fs::File;
use std::path::PathBuf;

use mlx_bridge::{MlxArray, MlxDtype};
use model_serving::speculative_decoding::dflash_drafter::drafter_linear::DrafterLinear;
use model_serving::speculative_decoding::dflash_drafter::drafter_weights::{
    CandidateSelectorWeights, DrafterLayerWeights, GroupedConvolutionWeights,
    LayerConvolutionWeights,
};
use model_serving::speculative_decoding::dflash_drafter::{
    DFlashDraftTarget, DFlashDrafterConfiguration, DFlashDrafterWeights, DrafterContextStates,
    DrafterGeneration, PathChoice, bind_drafter_weights, drafted_hidden_rows, select_path,
};
use runtime_integration::{MlxMemoryLimits, MlxRuntime, MlxRuntimeError, MlxSafetensors};
use serial_test::serial;

/// Float32 sums in a different order: a few units in the last place of
/// values around one, after five stacked layers.
const MAXIMUM_DIFFERENCE_OVER_LARGEST_VALUE: f32 = 1e-4;

fn fixture_directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dflash_reference")
}

/// The fixture's target: a plain embedding table and head.
struct FixtureTarget {
    embedding_table: MlxArray,
    transposed_head: MlxArray,
}

impl DFlashDraftTarget for FixtureTarget {
    fn embedded_rows(
        &self,
        runtime: &MlxRuntime,
        token_ids: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let row_count = token_ids.shape()[1];
        let flat_ids = runtime.reshape(token_ids, &[row_count])?;
        let rows = runtime.take_axis(&self.embedding_table, &flat_ids, 0)?;
        let hidden_size = self.embedding_table.shape()[1];
        Ok(runtime.reshape(&rows, &[1, row_count, hidden_size])?)
    }

    fn head_logits(
        &self,
        runtime: &MlxRuntime,
        hidden_rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        Ok(runtime.matmul(hidden_rows, &self.transposed_head)?)
    }
}

fn values(runtime: &MlxRuntime, array: &MlxArray) -> Vec<f32> {
    let single_precision = runtime
        .astype(array, MlxDtype::Float32)
        .expect("values convert");
    runtime
        .array_to_vec_f32(&single_precision)
        .expect("values read back")
}

fn assert_close(runtime: &MlxRuntime, candidate: &MlxArray, reference: &MlxArray, label: &str) {
    assert_eq!(candidate.shape(), reference.shape(), "{label} shape");
    let candidate_values = values(runtime, candidate);
    let reference_values = values(runtime, reference);
    let mut largest_reference = 0.0_f32;
    let mut largest_difference = 0.0_f32;
    for (candidate_value, reference_value) in candidate_values.iter().zip(&reference_values) {
        largest_reference = largest_reference.max(reference_value.abs());
        largest_difference = largest_difference.max((candidate_value - reference_value).abs());
    }
    let relative_difference = largest_difference / largest_reference;
    eprintln!(
        "[dflash-reference] {label}: largest difference {relative_difference:.2e} of the largest value"
    );
    assert!(
        relative_difference <= MAXIMUM_DIFFERENCE_OVER_LARGEST_VALUE,
        "{label}: differs by {relative_difference} of the largest value"
    );
}

/// The kept candidates per slot as sorted ids: argpartition's order within
/// the kept set is not part of the contract.
fn sorted_candidates_per_slot(runtime: &MlxRuntime, candidate_ids: &MlxArray) -> Vec<Vec<u32>> {
    let candidate_count = candidate_ids.shape()[2] as usize;
    let mut per_slot = Vec::new();
    for slot_values in values(runtime, candidate_ids).chunks(candidate_count) {
        let mut slot_ids: Vec<u32> = slot_values.iter().map(|value| *value as u32).collect();
        slot_ids.sort_unstable();
        per_slot.push(slot_ids);
    }
    per_slot
}

/// One generation's fixture, bound: its configuration, weights, oracle
/// tensors and stand-in target.
struct ReferenceFixture {
    configuration: DFlashDrafterConfiguration,
    weights: DFlashDrafterWeights,
    checkpoint: MlxSafetensors,
    target: FixtureTarget,
}

impl ReferenceFixture {
    fn load(runtime: &MlxRuntime, generation_name: &str) -> Self {
        let config_document: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(
                fixture_directory().join(format!("{generation_name}_reference_config.json")),
            )
            .expect("the config reads"),
        )
        .expect("the config parses");
        let configuration = DFlashDrafterConfiguration::from_config_document(&config_document)
            .expect("the configuration is accepted");
        let checkpoint: MlxSafetensors = runtime
            .load_safetensors(
                File::open(
                    fixture_directory().join(format!("{generation_name}_reference.safetensors")),
                )
                .expect("the fixture opens"),
                None,
            )
            .expect("the fixture loads");
        let weights = bind_drafter_weights(runtime, &checkpoint, &configuration)
            .expect("every drafter tensor binds");
        let target = FixtureTarget {
            embedding_table: checkpoint
                .tensor("target.embed_tokens")
                .expect("the fixture embedding exists"),
            transposed_head: runtime
                .transpose_axes(
                    &checkpoint
                        .tensor("target.lm_head")
                        .expect("the fixture head exists"),
                    &[1, 0],
                )
                .expect("the head transposes"),
        };
        Self {
            configuration,
            weights,
            checkpoint,
            target,
        }
    }

    fn oracle(&self, round_name: &str, output_name: &str) -> MlxArray {
        self.checkpoint
            .tensor(&format!("oracle.{round_name}.{output_name}"))
            .expect("the oracle tensor exists")
    }
}

fn initialized_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(1024 * 1024 * 1024, 256 * 1024 * 1024)
            .expect("memory limits are valid"),
    )
    .expect("the MLX runtime initializes")
}

/// Runs both rounds and checks the hidden rows and logits; returns each
/// round's drafted hidden rows and logits for the generation's own checks.
fn reproduce_two_rounds(
    runtime: &MlxRuntime,
    fixture: &ReferenceFixture,
) -> Vec<(&'static str, MlxArray, MlxArray)> {
    let mut context_states = DrafterContextStates::new(&fixture.configuration, 0);
    let mut drafted_rounds = Vec::new();
    for round_name in ["first_round", "second_round"] {
        let expected_position = values(
            runtime,
            &fixture.oracle(round_name, "context_position_before"),
        )[0] as i32;
        for layer_state in &context_states.layers {
            assert_eq!(
                layer_state.next_context_position(),
                expected_position,
                "{round_name} context position"
            );
        }
        let hidden_rows = drafted_hidden_rows(
            runtime,
            &fixture.weights,
            &fixture.configuration,
            &fixture.target,
            &mut context_states,
            &fixture.oracle(round_name, "block_ids"),
            &fixture.oracle(round_name, "context_rows"),
        )
        .expect("the drafter runs");
        assert_eq!(
            hidden_rows.dtype(),
            MlxDtype::Float32,
            "{round_name} stays in the fixture's float32 instead of rounding the entry to bf16"
        );
        assert_close(
            runtime,
            &hidden_rows,
            &fixture.oracle(round_name, "final_hidden"),
            &format!("{round_name} final hidden rows"),
        );
        let logits = fixture
            .target
            .head_logits(runtime, &hidden_rows)
            .expect("the head runs");
        assert_close(
            runtime,
            &logits,
            &fixture.oracle(round_name, "logits"),
            &format!("{round_name} logits"),
        );
        drafted_rounds.push((round_name, hidden_rows, logits));
    }
    drafted_rounds
}

#[test]
#[ignore = "runs MLX on the GPU"]
#[serial]
fn should_reproduce_z_labs_reference_dflash2_drafter_over_two_rounds() {
    let runtime = initialized_runtime();
    let fixture = ReferenceFixture::load(&runtime, "dflash2");
    assert_eq!(fixture.configuration.generation, DrafterGeneration::DFlash2);
    for (round_name, hidden_rows, logits) in reproduce_two_rounds(&runtime, &fixture) {
        let block_ids = fixture.oracle(round_name, "block_ids");
        let anchor = runtime
            .reshape(
                &runtime
                    .slice(&block_ids, &[0, 0], &[1, 1], &[1, 1])
                    .expect("the anchor slices"),
                &[1],
            )
            .expect("the anchor reshapes");
        let path = select_path(
            &runtime,
            fixture
                .weights
                .candidate_selector
                .as_ref()
                .expect("a DFlash2 drafter has a candidate selector"),
            &fixture.configuration,
            &hidden_rows,
            &logits,
            &anchor,
            &mut PathChoice::Greedy,
        )
        .expect("the selector runs");
        assert_eq!(
            values(&runtime, &path.token_ids),
            values(&runtime, &fixture.oracle(round_name, "greedy_path")),
            "{round_name} greedy path"
        );
        assert_eq!(
            sorted_candidates_per_slot(&runtime, &path.candidate_ids),
            sorted_candidates_per_slot(&runtime, &fixture.oracle(round_name, "candidates")),
            "{round_name} kept candidates"
        );
    }
}

#[test]
#[ignore = "runs MLX on the GPU"]
#[serial]
fn should_reproduce_z_labs_reference_dflash_drafter_over_two_rounds() {
    let runtime = initialized_runtime();
    let fixture = ReferenceFixture::load(&runtime, "dflash");
    assert_eq!(fixture.configuration.generation, DrafterGeneration::DFlash);
    assert!(fixture.weights.candidate_selector.is_none());
    assert_eq!(reproduce_two_rounds(&runtime, &fixture).len(), 2);
}

/// Float32 fixture weights must not be rounded to bf16 before the first
/// layer, and bf16 weights must not leave a float32 entry: the hidden rows'
/// dtype is the dtype the entry cast chose.
#[test]
#[ignore = "runs MLX on the GPU"]
#[serial]
fn should_run_the_drafter_entry_in_the_weights_dtype() {
    let runtime = initialized_runtime();
    let mut fixture = ReferenceFixture::load(&runtime, "dflash");
    let float32_rows = first_round_hidden_rows(&runtime, &fixture);
    assert_eq!(float32_rows.dtype(), MlxDtype::Float32);
    eprintln!(
        "[dflash-dtype] float32-weights hidden {:?}",
        float32_rows.dtype()
    );
    cast_fixture_weights_to_bfloat16(&runtime, &mut fixture);
    let bfloat16_rows = first_round_hidden_rows(&runtime, &fixture);
    assert_eq!(bfloat16_rows.dtype(), MlxDtype::BFloat16);
    eprintln!(
        "[dflash-dtype] bfloat16-weights hidden {:?}",
        bfloat16_rows.dtype()
    );
}

fn first_round_hidden_rows(runtime: &MlxRuntime, fixture: &ReferenceFixture) -> MlxArray {
    let mut context_states = DrafterContextStates::new(&fixture.configuration, 0);
    drafted_hidden_rows(
        runtime,
        &fixture.weights,
        &fixture.configuration,
        &fixture.target,
        &mut context_states,
        &fixture.oracle("first_round", "block_ids"),
        &fixture.oracle("first_round", "context_rows"),
    )
    .expect("the drafter runs")
}

fn cast_fixture_weights_to_bfloat16(runtime: &MlxRuntime, fixture: &mut ReferenceFixture) {
    cast_linear_to_bfloat16(runtime, &mut fixture.weights.tap_fusion);
    cast_array_to_bfloat16(runtime, &mut fixture.weights.tap_fusion_normalization);
    cast_array_to_bfloat16(runtime, &mut fixture.weights.final_normalization);
    for layer in &mut fixture.weights.layers {
        cast_layer_to_bfloat16(runtime, layer);
    }
    if let Some(selector) = fixture.weights.candidate_selector.as_mut() {
        cast_selector_to_bfloat16(runtime, selector);
    }
    cast_array_to_bfloat16(runtime, &mut fixture.target.embedding_table);
    cast_array_to_bfloat16(runtime, &mut fixture.target.transposed_head);
}

fn cast_layer_to_bfloat16(runtime: &MlxRuntime, layer: &mut DrafterLayerWeights) {
    cast_array_to_bfloat16(runtime, &mut layer.input_normalization);
    cast_array_to_bfloat16(runtime, &mut layer.post_attention_normalization);
    cast_array_to_bfloat16(runtime, &mut layer.query_head_normalization);
    cast_array_to_bfloat16(runtime, &mut layer.key_head_normalization);
    cast_linear_to_bfloat16(runtime, &mut layer.query_projection);
    cast_linear_to_bfloat16(runtime, &mut layer.key_projection);
    cast_linear_to_bfloat16(runtime, &mut layer.value_projection);
    cast_linear_to_bfloat16(runtime, &mut layer.output_projection);
    cast_linear_to_bfloat16(runtime, &mut layer.gate_projection);
    cast_linear_to_bfloat16(runtime, &mut layer.up_projection);
    cast_linear_to_bfloat16(runtime, &mut layer.down_projection);
    if let Some(convolutions) = layer.convolutions.as_mut() {
        cast_convolutions_to_bfloat16(runtime, convolutions);
    }
}

fn cast_convolutions_to_bfloat16(runtime: &MlxRuntime, convolutions: &mut LayerConvolutionWeights) {
    cast_grouped_convolution_to_bfloat16(runtime, &mut convolutions.attention);
    cast_grouped_convolution_to_bfloat16(runtime, &mut convolutions.mlp);
}

fn cast_grouped_convolution_to_bfloat16(
    runtime: &MlxRuntime,
    convolution: &mut GroupedConvolutionWeights,
) {
    cast_array_to_bfloat16(runtime, &mut convolution.base_kernel);
    cast_linear_to_bfloat16(runtime, &mut convolution.kernel_projection);
}

fn cast_selector_to_bfloat16(runtime: &MlxRuntime, selector: &mut CandidateSelectorWeights) {
    cast_linear_to_bfloat16(runtime, &mut selector.hidden_projection);
    cast_codebook_to_bfloat16(runtime, &mut selector.predecessor_codebook);
    cast_codebook_to_bfloat16(runtime, &mut selector.successor_codebook);
}

fn cast_codebook_to_bfloat16(
    runtime: &MlxRuntime,
    codebook: &mut model_serving::speculative_decoding::dflash_drafter::SelectorCodebook,
) {
    if let model_serving::speculative_decoding::dflash_drafter::SelectorCodebook::FullPrecision(
        array,
    ) = codebook
    {
        cast_array_to_bfloat16(runtime, array);
    }
}

fn cast_linear_to_bfloat16(runtime: &MlxRuntime, linear: &mut DrafterLinear) {
    if let DrafterLinear::FullPrecision { transposed_weight } = linear {
        cast_array_to_bfloat16(runtime, transposed_weight);
    }
}

fn cast_array_to_bfloat16(runtime: &MlxRuntime, array: &mut MlxArray) {
    *array = runtime
        .astype(array, MlxDtype::BFloat16)
        .expect("the weight casts to bf16");
}
