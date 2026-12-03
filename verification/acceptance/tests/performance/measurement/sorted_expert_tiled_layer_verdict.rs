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
//! Run with `cargo measure-sorted-expert-tiled-layer-verdict` (both
//! widths, both chunk lengths). No model; under three minutes.

use std::path::Path;

use mlx_bridge::{MlxArray, MlxCompiledSwiGlu};
use mlx_performance_profiler::{MeasuredJob, ReportLocation, compare_jobs};
use model_serving::sorted_expert_matmul::{
    DOWN_SCHEDULE, GATE_UP_SCHEDULE, SortedExpertMatmulKernels, TiledExpertKernels,
    TiledExpertSchedule, WIDE_GATE_UP_SCHEDULE, gate_up_schedule_for_average_rows_per_expert,
    sorted_expert_quantized_matmul_from_token_rows,
    sorted_expert_swiglu_from_token_rows_with_schedule, tiled_sorted_expert_matmul_with_schedule,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::sorted_expert_matmul_verdict::{EXPERTS_A_TOKEN, routed_expert_ids_for};
use super::verdict_text::metric_text;
use crate::sorted_expert_fixtures::{
    QuantizedStack, mismatched_values, mlx_sorted_gather_qmm, quantized_expert_stack, stack_of,
    standard_normal_rows, uploaded_stable_routing,
};

const EXPERT_COUNT: i32 = 256;
const HIDDEN_WIDTH: i32 = 2_048;
const EXPERT_WIDTH: i32 = 512;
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
}

#[derive(Clone, Copy)]
enum ExpertRoute {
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
fn production_tiled_route(prompt_tokens: i32) -> ExpertRoute {
    let average_rows_per_expert = prompt_tokens * EXPERTS_A_TOKEN / EXPERT_COUNT;
    ExpertRoute::Tiled {
        gate_up: gate_up_schedule_for_average_rows_per_expert(average_rows_per_expert),
        down: DOWN_SCHEDULE,
    }
}

/// 128-row tiles for both multiplies. At 4,096 tokens this model averages
/// 128 rows an expert, outside the 48-95 band the 96-row gate tile was chosen for.
const WIDE_ROW_TILE: TiledExpertSchedule = TiledExpertSchedule {
    rows_per_tile: 128,
    tiles_per_grid_group: 32,
};

const fn wide_row_tiles() -> ExpertRoute {
    ExpertRoute::Tiled {
        gate_up: WIDE_ROW_TILE,
        down: WIDE_ROW_TILE,
    }
}

/// 64-row tiles for both multiplies. The served down tile is already 64;
/// this asks whether the gate and up tile should match it at these widths.
const NARROW_ROW_TILE: TiledExpertSchedule = TiledExpertSchedule {
    rows_per_tile: 64,
    tiles_per_grid_group: 32,
};

const fn narrow_row_tiles() -> ExpertRoute {
    ExpertRoute::Tiled {
        gate_up: NARROW_ROW_TILE,
        down: NARROW_ROW_TILE,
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
        let mlx_routing = (&self.sorted_expert_ids, self.weight_bits);
        match route {
            ExpertRoute::MlxSorted => {
                let sorted_rows = self
                    .runtime
                    .take_axis(&self.token_rows, &self.sorted_token_indices, 0)
                    .map_err(projection_failure_text)?;
                let gate =
                    mlx_sorted_gather_qmm(self.runtime, &sorted_rows, &layer.gate, mlx_routing);
                let up = mlx_sorted_gather_qmm(self.runtime, &sorted_rows, &layer.up, mlx_routing);
                let activated = self
                    .runtime
                    .apply_compiled_swiglu(&self.compiled_swiglu, &gate, &up)
                    .map_err(projection_failure_text)?;
                Ok(mlx_sorted_gather_qmm(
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
                    EXPERTS_A_TOKEN,
                    &stack_of(&layer.gate),
                )
                .map_err(projection_failure_text)?;
                let up = sorted_expert_quantized_matmul_from_token_rows(
                    self.runtime,
                    self.todays_kernels,
                    routing,
                    EXPERTS_A_TOKEN,
                    &stack_of(&layer.up),
                )
                .map_err(projection_failure_text)?;
                let activated = self
                    .runtime
                    .apply_compiled_swiglu(&self.compiled_swiglu, &gate, &up)
                    .map_err(projection_failure_text)?;
                Ok(mlx_sorted_gather_qmm(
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
            EXPERTS_A_TOKEN,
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
struct TiledVerdictCase {
    baseline_route: ExpertRoute,
    baseline_name: &'static str,
    weight_bits: i32,
    prompt_tokens: i32,
    seed: u64,
    report_title: &'static str,
    hidden_width: i32,
    expert_width: i32,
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
#[ignore = "performance measurement on the GPU; run through cargo measure-sorted-expert-tiled-layer-verdict"]
#[serial]
fn should_give_a_verdict_on_the_tiled_routed_experts_against_todays_route() {
    run_tiled_verdict(&FOUR_BIT_AGAINST_TODAY);
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-sorted-expert-tiled-layer-verdict"]
#[serial]
fn should_give_a_verdict_on_the_6bit_tiled_routed_experts_against_mlxs_route() {
    run_tiled_verdict(&SIX_BIT_AGAINST_MLX);
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-sorted-expert-tiled-layer-verdict"]
#[serial]
fn should_give_a_verdict_on_the_tiled_routed_experts_against_todays_route_at_8192_tokens() {
    run_tiled_verdict(&TiledVerdictCase {
        prompt_tokens: 8_192,
        ..FOUR_BIT_AGAINST_TODAY
    });
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-ornith-122b-tiled-expert-verdict"]
#[serial]
fn should_give_a_verdict_on_the_ornith_122b_2bit_tiled_routed_experts_against_mlxs_route() {
    run_tiled_verdict(&ornith_122b_two_bit_case(
        "2-bit Ornith 122B routed experts: tiled kernels against MLX's sorted route",
    ));
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-ornith-122b-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_ornith_122b_2bit_tile_rows_at_4096_tokens() {
    run_tile_row_verdict(
        &ornith_122b_two_bit_case(
            "2-bit Ornith 122B routed experts: 128-row tiles against the 96/64 reference tiles",
        ),
        wide_row_tiles(),
        "rows128",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-ornith-122b-tile-rows-64"]
#[serial]
fn should_give_a_verdict_on_the_ornith_122b_2bit_tile_rows_of_64_at_4096_tokens() {
    run_tile_row_verdict(
        &ornith_122b_two_bit_case(
            "2-bit Ornith 122B routed experts: 64-row tiles against the 96/64 reference tiles",
        ),
        narrow_row_tiles(),
        "rows64",
    );
}

/// 6-bit 35B-A3B (Tiel oQ6e shapes): race tile schedules against the fixed
/// 96/64 reference. Prefill breakdown on Tiel put gate/up and down well below
/// both ceilings (`limited_by: neither`), so schedule races are the first
/// lever before writing new Metal.
#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_tile_rows_of_64_at_2048_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            2_048,
            "6-bit 35B-A3B routed experts: 64-row tiles against the 96/64 reference at 2048 tokens",
        ),
        narrow_row_tiles(),
        "rows64",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_tile_rows_of_128_at_2048_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            2_048,
            "6-bit 35B-A3B routed experts: 128-row tiles against the 96/64 reference at 2048 tokens",
        ),
        wide_row_tiles(),
        "rows128",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_tile_rows_of_64_at_4096_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            4_096,
            "6-bit 35B-A3B routed experts: 64-row tiles against the 96/64 reference at 4096 tokens",
        ),
        narrow_row_tiles(),
        "rows64",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_tile_rows_of_128_at_4096_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            4_096,
            "6-bit 35B-A3B routed experts: 128-row tiles against the 96/64 reference at 4096 tokens",
        ),
        wide_row_tiles(),
        "rows128",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_tile_grid_group_16_at_2048_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            2_048,
            "6-bit 35B-A3B routed experts: tiles_per_grid_group 16 against served 32 at 2048 tokens",
        ),
        ExpertRoute::Tiled {
            gate_up: TiledExpertSchedule {
                rows_per_tile: 96,
                tiles_per_grid_group: 16,
            },
            down: TiledExpertSchedule {
                rows_per_tile: 64,
                tiles_per_grid_group: 16,
            },
        },
        "grid16",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_tile_grid_group_64_at_2048_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            2_048,
            "6-bit 35B-A3B routed experts: tiles_per_grid_group 64 against served 32 at 2048 tokens",
        ),
        ExpertRoute::Tiled {
            gate_up: TiledExpertSchedule {
                rows_per_tile: 96,
                tiles_per_grid_group: 64,
            },
            down: TiledExpertSchedule {
                rows_per_tile: 64,
                tiles_per_grid_group: 64,
            },
        },
        "grid64",
    );
}

fn six_bit_35b_case(prompt_tokens: i32, report_title: &'static str) -> TiledVerdictCase {
    TiledVerdictCase {
        baseline_route: ExpertRoute::MlxSorted,
        baseline_name: "mlx",
        weight_bits: 6,
        prompt_tokens,
        seed: 2_730,
        report_title,
        hidden_width: HIDDEN_WIDTH,
        expert_width: EXPERT_WIDTH,
    }
}

/// Gate and up at 128 rows (fills at 4,096 tokens / 128 rows an expert) with
/// the served 64-row down tile kept — the schedule
/// `gate_up_schedule_for_average_rows_per_expert` selects from 96 rows up.
const fn wide_gate_served_down() -> ExpertRoute {
    ExpertRoute::Tiled {
        gate_up: WIDE_GATE_UP_SCHEDULE,
        down: DOWN_SCHEDULE,
    }
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_wide_gate_served_down_at_4096_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            4_096,
            "6-bit 35B-A3B: 128-row gate/up with served 64-row down at 4096 tokens",
        ),
        wide_gate_served_down(),
        "gate128_down64",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_wide_gate_served_down_at_2048_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            2_048,
            "6-bit 35B-A3B: 128-row gate/up with served 64-row down at 2048 tokens",
        ),
        wide_gate_served_down(),
        "gate128_down64",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_wide_gate_served_down_at_8192_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            8_192,
            "6-bit 35B-A3B: 128-row gate/up with served 64-row down at 8192 tokens",
        ),
        wide_gate_served_down(),
        "gate128_down64",
    );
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
#[ignore = "performance measurement on the GPU; run through cargo measure-sorted-expert-tiled-layer-verdict"]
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
    let runtime = initialize_runtime();
    let random_key = runtime.random_key(case.seed).expect("a key builds");
    let todays_kernels = SortedExpertMatmulKernels::declare().expect("today's kernels declare");
    let tiled_kernels = TiledExpertKernels::declare().expect("the tiled kernels declare");
    let fixture = layer_fixture(
        &runtime,
        (&todays_kernels, &tiled_kernels),
        &random_key,
        case,
    );
    let mismatched_down_values = mismatched_values(
        &runtime,
        &fixture
            .routed_outputs(case.baseline_route, &fixture.layers[0])
            .expect("the baseline route runs"),
        &fixture
            .routed_outputs(
                production_tiled_route(case.prompt_tokens),
                &fixture.layers[0],
            )
            .expect("the tiled route runs"),
    );
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(REPORT_SUBDIRECTORY)
        .join(format!(
            "{}bit-{}tokens",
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
            route: production_tiled_route(case.prompt_tokens),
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
        "[sorted-expert-tiled-layer-verdict] {}-bit routed experts, {} tokens, {LAYER_COUNT} layers: mismatched down values {mismatched_down_values} | job {} | GPU {} | pages {}",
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
fn run_tile_row_verdict(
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
) -> LayerFixture<'fixture> {
    let weight_bits = case.weight_bits;
    let mut layers = Vec::with_capacity(LAYER_COUNT);
    for _ in 0..LAYER_COUNT {
        layers.push(ExpertLayer {
            gate: layer_stack(
                runtime,
                random_key,
                (case.expert_width, case.hidden_width),
                weight_bits,
            ),
            up: layer_stack(
                runtime,
                random_key,
                (case.expert_width, case.hidden_width),
                weight_bits,
            ),
            down: layer_stack(
                runtime,
                random_key,
                (case.hidden_width, case.expert_width),
                weight_bits,
            ),
        });
    }
    let token_rows =
        standard_normal_rows(runtime, random_key, (case.prompt_tokens, case.hidden_width));
    let (sorted_order, sorted_token_indices, sorted_expert_ids) = uploaded_stable_routing(
        runtime,
        &routed_expert_ids_for(case.prompt_tokens),
        EXPERTS_A_TOKEN,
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
    }
}

/// One `(output, input)` expert stack of the layer at `weight_bits`.
fn layer_stack(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    (output_width, input_width): (i32, i32),
    weight_bits: i32,
) -> QuantizedStack {
    quantized_expert_stack(
        runtime,
        random_key,
        (EXPERT_COUNT, output_width, input_width),
        weight_bits,
    )
}

/// A failed multiply as the profiler's job reports it.
fn projection_failure_text(projection_failure: impl std::fmt::Display) -> String {
    projection_failure.to_string()
}
