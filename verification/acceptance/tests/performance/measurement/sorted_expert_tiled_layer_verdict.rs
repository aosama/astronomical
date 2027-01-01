//! Whether a 35B-A3B expert layer's routed multiplies over a prompt chunk
//! take less GPU time through the tiled sorted-expert kernels than through
//! the route the engine takes without them, and whether they give the same
//! bits.
//!
//! Without them, 4-bit stacks take Astronomical's sorted-expert matmul for
//! gate and for up from the token rows, MLX's compiled SwiGLU, then MLX's
//! sorted `gather_qmm` for down; 6-bit stacks take MLX's own route: the
//! sorted copy of the rows, MLX's sorted `gather_qmm` for gate and for up,
//! its compiled SwiGLU and its sorted `gather_qmm` for down. Tiled: one
//! kernel for gate, up and their SwiGLU from the token rows (gate and up
//! never written), then the tiled kernel for down
//! (`model_primitives::sorted_expert_matmul::tiled_expert_projection`).
//!
//! Same shapes and routing as `sorted_expert_matmul_verdict`: 256 experts,
//! groups of 64, hidden 2,048, expert width 512, 8 distinct experts a token,
//! four layers a job, over 2,048-token and 8,192-token chunks. The first layer's down output
//! is compared element by element, and a mismatch fails the run after the
//! timing is printed; the two routes are timed as two jobs of the MLX
//! performance profiler, twelve rounds with the order flipped every round.
//!
//! Run with `cargo measure sorted-expert-tiled-layer-verdict` (both
//! widths, both chunk lengths). No model; under three minutes.

use std::path::Path;

use mlx_bridge::{MlxArray, MlxCompiledSwiGlu, MlxDtype};
use mlx_performance_profiler::{MeasuredJob, ReportLocation, compare_jobs};
use model_serving::sorted_expert_matmul::{
    DOWN_SCHEDULE, GATE_UP_SCHEDULE, SortedExpertMatmulKernels, TiledExpertKernels,
    TiledExpertSchedule, gate_up_schedule_for_average_rows_per_expert,
    sorted_expert_quantized_matmul_from_token_rows,
    sorted_expert_swiglu_from_token_rows_with_schedule, tiled_sorted_expert_matmul_with_schedule,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::sorted_expert_matmul_verdict::{EXPERTS_A_TOKEN, routed_expert_ids_for_topology};
use super::verdict_text::metric_text;
use crate::sorted_expert_fixtures::{
    QuantizedStack, mismatched_values, stack_of, standard_normal_rows, uploaded_stable_routing,
};

const EXPERT_COUNT: i32 = 256;
pub(super) const HIDDEN_WIDTH: i32 = 2_048;
pub(super) const EXPERT_WIDTH: i32 = 512;
const LAYER_COUNT: usize = 4;
const REPORT_SUBDIRECTORY: &str = "sorted-expert-tiled-layer-verdict";

/// One layer's routed expert stacks.
struct ExpertLayer {
    gate: QuantizedStack,
    up: QuantizedStack,
    down: QuantizedStack,
}

/// What both routes read.
struct LayerFixture<'fixture> {
    runtime: &'fixture MlxRuntime,
    todays_kernels: &'fixture SortedExpertMatmulKernels,
    tiled_kernels: &'fixture TiledExpertKernels,
    compiled_swiglu: MlxCompiledSwiGlu,
    layers: Vec<ExpertLayer>,
    token_rows: MlxArray,
    sorted_order: MlxArray,
    sorted_token_indices: MlxArray,
    sorted_expert_ids: MlxArray,
    weight_bits: i32,
    group_size: i32,
    experts_per_token: i32,
}

#[derive(Clone, Copy)]
pub(super) enum ExpertRoute {
    /// The 4-bit route before the tiled kernels.
    Today,
    /// MLX's own sorted route, which 6-bit stacks took before them.
    MlxSorted,
    /// The tiled kernels on one gate/up schedule and one down schedule.
    Tiled {
        gate_up: TiledExpertSchedule,
        down: TiledExpertSchedule,
    },
}

/// The 96-row gate/up and 64-row down pair these tile races use as a fixed
/// reference. It is what the served path picks below 96 average rows an
/// expert. At or above that, the served path widens gate and up to 128, so
/// this reference is the schedule the wide-gate race beat, not the one that
/// ships at a 4,096-token chunk.
const fn gate96_down64_tiles() -> ExpertRoute {
    ExpertRoute::Tiled {
        gate_up: GATE_UP_SCHEDULE,
        down: DOWN_SCHEDULE,
    }
}

/// The tile pair the served path picks for this fixture. It routes 8 of 256
/// experts, so the average rows an expert are `prompt_tokens * 8 / 256`, the
/// same division as `sorted_expert_swiglu_from_token_rows`.
fn production_tiled_route(
    prompt_tokens: i32,
    (expert_count, experts_per_token): (i32, i32),
) -> ExpertRoute {
    let average_rows_per_expert = prompt_tokens * experts_per_token / expert_count;
    ExpertRoute::Tiled {
        gate_up: gate_up_schedule_for_average_rows_per_expert(average_rows_per_expert),
        down: DOWN_SCHEDULE,
    }
}

struct ExpertLayerPass<'fixture> {
    name: &'static str,
    route: ExpertRoute,
    fixture: &'fixture LayerFixture<'fixture>,
}

impl MeasuredJob for ExpertLayerPass<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut down_outputs = Vec::with_capacity(self.fixture.layers.len());
        for layer in &self.fixture.layers {
            down_outputs.push(self.fixture.routed_outputs(self.route, layer)?);
        }
        Ok(down_outputs)
    }
}

impl LayerFixture<'_> {
    /// One layer's down outputs, `[assignments, 1, 2048]` in sorted order.
    fn routed_outputs(&self, route: ExpertRoute, layer: &ExpertLayer) -> Result<MlxArray, String> {
        let routing = (
            &self.token_rows,
            &self.sorted_order,
            &self.sorted_expert_ids,
        );
        let mlx_routing = (&self.sorted_expert_ids, self.weight_bits, self.group_size);
        match route {
            ExpertRoute::MlxSorted => {
                let sorted_rows = self
                    .runtime
                    .take_axis(&self.token_rows, &self.sorted_token_indices, 0)
                    .map_err(projection_failure_text)?;
                let gate = mlx_sorted_gather_qmm_group(
                    self.runtime,
                    &sorted_rows,
                    &layer.gate,
                    mlx_routing,
                );
                let up =
                    mlx_sorted_gather_qmm_group(self.runtime, &sorted_rows, &layer.up, mlx_routing);
                let activated = self
                    .runtime
                    .apply_compiled_swiglu(&self.compiled_swiglu, &gate, &up)
                    .map_err(projection_failure_text)?;
                Ok(mlx_sorted_gather_qmm_group(
                    self.runtime,
                    &activated,
                    &layer.down,
                    mlx_routing,
                ))
            }
            ExpertRoute::Today => {
                let gate = sorted_expert_quantized_matmul_from_token_rows(
                    self.runtime,
                    self.todays_kernels,
                    routing,
                    self.experts_per_token,
                    &stack_of(&layer.gate),
                )
                .map_err(projection_failure_text)?;
                let up = sorted_expert_quantized_matmul_from_token_rows(
                    self.runtime,
                    self.todays_kernels,
                    routing,
                    self.experts_per_token,
                    &stack_of(&layer.up),
                )
                .map_err(projection_failure_text)?;
                let activated = self
                    .runtime
                    .apply_compiled_swiglu(&self.compiled_swiglu, &gate, &up)
                    .map_err(projection_failure_text)?;
                Ok(mlx_sorted_gather_qmm_group(
                    self.runtime,
                    &activated,
                    &layer.down,
                    mlx_routing,
                ))
            }
            ExpertRoute::Tiled { gate_up, down } => self.tiled_down(layer, routing, gate_up, down),
        }
    }

    /// Gate, up and SwiGLU, then down, on the two schedules.
    fn tiled_down(
        &self,
        layer: &ExpertLayer,
        routing: (&MlxArray, &MlxArray, &MlxArray),
        gate_up: TiledExpertSchedule,
        down: TiledExpertSchedule,
    ) -> Result<MlxArray, String> {
        let activated = sorted_expert_swiglu_from_token_rows_with_schedule(
            self.runtime,
            self.tiled_kernels,
            routing,
            self.experts_per_token,
            (&stack_of(&layer.gate), &stack_of(&layer.up)),
            gate_up,
        )
        .map_err(projection_failure_text)?;
        tiled_sorted_expert_matmul_with_schedule(
            self.runtime,
            self.tiled_kernels,
            &activated,
            &stack_of(&layer.down),
            &self.sorted_expert_ids,
            down,
        )
        .map_err(projection_failure_text)
    }
}

/// One comparison: the route the tiled kernels replace for a width, the
/// width, the chunk length, and the layer's hidden and expert widths.
pub(super) struct TiledVerdictCase {
    pub(super) baseline_route: ExpertRoute,
    pub(super) baseline_name: &'static str,
    pub(super) weight_bits: i32,
    pub(super) prompt_tokens: i32,
    pub(super) seed: u64,
    pub(super) report_title: &'static str,
    pub(super) hidden_width: i32,
    pub(super) expert_width: i32,
}

const FOUR_BIT_AGAINST_TODAY: TiledVerdictCase = TiledVerdictCase {
    baseline_route: ExpertRoute::Today,
    baseline_name: "today",
    weight_bits: 4,
    prompt_tokens: 2_048,
    seed: 2_721,
    report_title: "Routed experts: tiled kernels against today's route",
    hidden_width: HIDDEN_WIDTH,
    expert_width: EXPERT_WIDTH,
};

const SIX_BIT_AGAINST_MLX: TiledVerdictCase = TiledVerdictCase {
    baseline_route: ExpertRoute::MlxSorted,
    baseline_name: "mlx",
    weight_bits: 6,
    prompt_tokens: 2_048,
    seed: 2_724,
    report_title: "6-bit routed experts: tiled kernels against MLX's sorted route",
    hidden_width: HIDDEN_WIDTH,
    expert_width: EXPERT_WIDTH,
};

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure sorted-expert-tiled-layer-verdict"]
#[serial]
fn should_give_a_verdict_on_the_tiled_routed_experts_against_todays_route() {
    run_tiled_verdict(&FOUR_BIT_AGAINST_TODAY);
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure sorted-expert-tiled-layer-verdict"]
#[serial]
fn should_give_a_verdict_on_the_6bit_tiled_routed_experts_against_mlxs_route() {
    run_tiled_verdict(&SIX_BIT_AGAINST_MLX);
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure sorted-expert-tiled-layer-verdict"]
#[serial]
fn should_give_a_verdict_on_the_tiled_routed_experts_against_todays_route_at_8192_tokens() {
    run_tiled_verdict(&TiledVerdictCase {
        prompt_tokens: 8_192,
        ..FOUR_BIT_AGAINST_TODAY
    });
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure ornith-122b-tiled-expert-verdict"]
#[serial]
fn should_give_a_verdict_on_the_ornith_122b_2bit_tiled_routed_experts_against_mlxs_route() {
    run_tiled_verdict(&ornith_122b_two_bit_case(
        "2-bit Ornith 122B routed experts: tiled kernels against MLX's sorted route",
    ));
}

/// Ornith 1.5 122B widths: hidden 3,072, expert width 1,024, 2 bits, 4,096 tokens.
fn ornith_122b_two_bit_case(report_title: &'static str) -> TiledVerdictCase {
    TiledVerdictCase {
        baseline_route: ExpertRoute::MlxSorted,
        baseline_name: "mlx",
        weight_bits: 2,
        prompt_tokens: 4_096,
        seed: 2_728,
        report_title,
        hidden_width: 3_072,
        expert_width: 1_024,
    }
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure flash-next-tiled-expert-verdict"]
#[serial]
fn should_give_a_verdict_on_the_flash_next_4bit_group_32_tiled_routed_experts_against_mlxs_route() {
    run_tiled_verdict_with_topology(
        &TiledVerdictCase {
            baseline_route: ExpertRoute::MlxSorted,
            baseline_name: "mlx",
            weight_bits: 4,
            prompt_tokens: 4_096,
            seed: 2_745,
            report_title: "4-bit group-32 Flash-Next 512E/10 routed experts: tiled kernels against MLX's sorted route",
            hidden_width: 2_560,
            expert_width: 640,
        },
        (512, 10, 32, 3),
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure sorted-expert-tiled-layer-verdict"]
#[serial]
fn should_give_a_verdict_on_the_6bit_tiled_routed_experts_against_mlxs_route_at_8192_tokens() {
    run_tiled_verdict(&TiledVerdictCase {
        prompt_tokens: 8_192,
        ..SIX_BIT_AGAINST_MLX
    });
}

/// Times the schedule the served path picks for `case.prompt_tokens` against
/// the case's baseline as two profiler jobs, then fails if the first layer's
/// down outputs differ in any bit. At 2,048 tokens that schedule is still
/// 96-row gate tiles. At 4,096 and 8,192 it is the 128-row gate tile, so a
/// re-run is today's path; the 23.3% and 10.2% figures were the 96-row gate
/// schedule.
fn run_tiled_verdict(case: &TiledVerdictCase) {
    run_tiled_verdict_with_topology(case, (EXPERT_COUNT, EXPERTS_A_TOKEN, 64, LAYER_COUNT));
}

fn run_tiled_verdict_with_topology(
    case: &TiledVerdictCase,
    (expert_count, experts_per_token, group_size, layer_count): (i32, i32, i32, usize),
) {
    let runtime = initialize_runtime();
    let random_key = runtime.random_key(case.seed).expect("a key builds");
    let todays_kernels = SortedExpertMatmulKernels::declare().expect("today's kernels declare");
    let tiled_kernels = TiledExpertKernels::declare().expect("the tiled kernels declare");
    let fixture = layer_fixture(
        &runtime,
        (&todays_kernels, &tiled_kernels),
        &random_key,
        case,
        (expert_count, experts_per_token, group_size, layer_count),
    );
    let tiled_route = production_tiled_route(case.prompt_tokens, (expert_count, experts_per_token));
    let mismatched_down_values = mismatched_values(
        &runtime,
        &fixture
            .routed_outputs(case.baseline_route, &fixture.layers[0])
            .expect("the baseline route runs"),
        &fixture
            .routed_outputs(tiled_route, &fixture.layers[0])
            .expect("the tiled route runs"),
    );
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(REPORT_SUBDIRECTORY)
        .join(format!(
            "{}bit-g{group_size}-{}tokens",
            case.weight_bits, case.prompt_tokens
        ));
    std::fs::create_dir_all(&report_directory).expect("the report directory is made");
    let comparison = compare_jobs(
        &mut ExpertLayerPass {
            name: case.baseline_name,
            route: case.baseline_route,
            fixture: &fixture,
        },
        &mut ExpertLayerPass {
            name: "tiled",
            route: tiled_route,
            fixture: &fixture,
        },
        ReportLocation {
            title: case.report_title,
            directory: &report_directory,
            file_base: "routed_experts",
        },
    )
    .expect("the two routes are compared");
    eprintln!(
        "[sorted-expert-tiled-layer-verdict] {}-bit (group {group_size}, {expert_count}E/{experts_per_token}) routed experts, {} tokens, {layer_count} layers: mismatched down values {mismatched_down_values} | job {} | GPU {} | pages {}",
        case.weight_bits,
        case.prompt_tokens,
        metric_text(&comparison.job_wall, "tiled"),
        metric_text(&comparison.gpu_span, "tiled"),
        report_directory.display()
    );
    assert_eq!(
        mismatched_down_values, 0,
        "the tiled route gave different bits from the {} route",
        case.baseline_name
    );
}

/// Times `candidate` against the fixed 96/64 reference on the same stacks.
/// Fails when the first layer's down outputs differ in any bit. At 4,096
/// tokens the served path is the 128-row gate schedule, so this baseline is
/// the reference that race beat, not the schedule a re-run of the layer
/// verdict would time.
pub(super) fn run_tile_row_verdict(
    case: &TiledVerdictCase,
    candidate: ExpertRoute,
    candidate_name: &'static str,
) {
    let runtime = initialize_runtime();
    let random_key = runtime.random_key(case.seed).expect("a key builds");
    let todays_kernels = SortedExpertMatmulKernels::declare().expect("today's kernels declare");
    let tiled_kernels = TiledExpertKernels::declare().expect("the tiled kernels declare");
    let fixture = layer_fixture(
        &runtime,
        (&todays_kernels, &tiled_kernels),
        &random_key,
        case,
        (EXPERT_COUNT, EXPERTS_A_TOKEN, 64, LAYER_COUNT),
    );
    let mismatched_down_values = mismatched_values(
        &runtime,
        &fixture
            .routed_outputs(gate96_down64_tiles(), &fixture.layers[0])
            .expect("the 96/64 reference tiles run"),
        &fixture
            .routed_outputs(candidate, &fixture.layers[0])
            .expect("the candidate tiles run"),
    );
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(REPORT_SUBDIRECTORY)
        .join(format!(
            "{}bit-{}tokens-{candidate_name}",
            case.weight_bits, case.prompt_tokens
        ));
    std::fs::create_dir_all(&report_directory).expect("the report directory is made");
    let comparison = compare_jobs(
        &mut ExpertLayerPass {
            name: "gate96-down64",
            route: gate96_down64_tiles(),
            fixture: &fixture,
        },
        &mut ExpertLayerPass {
            name: candidate_name,
            route: candidate,
            fixture: &fixture,
        },
        ReportLocation {
            title: case.report_title,
            directory: &report_directory,
            file_base: "tile_rows",
        },
    )
    .expect("the two tile schedules are compared");
    eprintln!(
        "[sorted-expert-tiled-layer-verdict] {}-bit tile rows, {} tokens, {LAYER_COUNT} layers: mismatched down values {mismatched_down_values} | job {} | GPU {} | pages {}",
        case.weight_bits,
        case.prompt_tokens,
        metric_text(&comparison.job_wall, candidate_name),
        metric_text(&comparison.gpu_span, candidate_name),
        report_directory.display()
    );
    assert_eq!(
        mismatched_down_values, 0,
        "{candidate_name} gave different bits from the 96/64 reference"
    );
}

fn layer_fixture<'fixture>(
    runtime: &'fixture MlxRuntime,
    (todays_kernels, tiled_kernels): (
        &'fixture SortedExpertMatmulKernels,
        &'fixture TiledExpertKernels,
    ),
    random_key: &MlxArray,
    case: &TiledVerdictCase,
    (expert_count, experts_per_token, group_size, layer_count): (i32, i32, i32, usize),
) -> LayerFixture<'fixture> {
    let weight_bits = case.weight_bits;
    let mut layers = Vec::with_capacity(layer_count);
    for _ in 0..layer_count {
        layers.push(ExpertLayer {
            gate: layer_stack(
                runtime,
                random_key,
                (expert_count, case.expert_width, case.hidden_width),
                (weight_bits, group_size),
            ),
            up: layer_stack(
                runtime,
                random_key,
                (expert_count, case.expert_width, case.hidden_width),
                (weight_bits, group_size),
            ),
            down: layer_stack(
                runtime,
                random_key,
                (expert_count, case.hidden_width, case.expert_width),
                (weight_bits, group_size),
            ),
        });
    }
    let token_rows =
        standard_normal_rows(runtime, random_key, (case.prompt_tokens, case.hidden_width));
    let (sorted_order, sorted_token_indices, sorted_expert_ids) = uploaded_stable_routing(
        runtime,
        &routed_expert_ids_for_topology(case.prompt_tokens, expert_count, experts_per_token),
        experts_per_token,
    );
    runtime
        .evaluate_arrays(&[
            &token_rows,
            &sorted_order,
            &sorted_token_indices,
            &sorted_expert_ids,
        ])
        .expect("the inputs evaluate");
    LayerFixture {
        runtime,
        todays_kernels,
        tiled_kernels,
        compiled_swiglu: MlxCompiledSwiGlu::new().expect("the SwiGLU compiles"),
        layers,
        token_rows,
        sorted_order,
        sorted_token_indices,
        sorted_expert_ids,
        weight_bits,
        group_size,
        experts_per_token,
    }
}

fn layer_stack(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    (expert_count, output_width, input_width): (i32, i32, i32),
    (weight_bits, group_size): (i32, i32),
) -> QuantizedStack {
    let raw = runtime
        .random_normal(
            &[expert_count, output_width, input_width],
            MlxDtype::BFloat16,
            0.0,
            0.02,
            random_key,
        )
        .expect("the weights are drawn");
    let quant = runtime
        .quantize_affine(&raw, group_size, weight_bits)
        .expect("the experts quantize");
    runtime
        .evaluate_arrays(&[&quant.0, &quant.1, &quant.2])
        .expect("the quantized experts evaluate");
    quant
}

fn mlx_sorted_gather_qmm_group(
    runtime: &MlxRuntime,
    sorted_rows: &MlxArray,
    experts: &QuantizedStack,
    (sorted_expert_ids, bits, group_size): (&MlxArray, i32, i32),
) -> MlxArray {
    runtime
        .gather_quantized_matmul_affine(
            sorted_rows,
            &experts.0,
            &experts.1,
            &experts.2,
            None,
            Some(sorted_expert_ids),
            true,
            group_size,
            bits,
            true,
        )
        .expect("MLX projects")
}

/// A failed multiply as the profiler's job reports it.
fn projection_failure_text(projection_failure: impl std::fmt::Display) -> String {
    projection_failure.to_string()
}
