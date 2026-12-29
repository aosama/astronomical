//! Shared CoreML8 W8A8 / FP16 MIL 1x1 convolution stage and SwiGLU graph
//! builders used across the W8A8 sweep, Qwen4 dense benchmark, and Phase 0
//! real-checkpoint parity audit.

use mlx_bridge::{MlxArray, MlxCompiledSwiGlu, MlxDtype};
use neural_engine::documents::decoder_layer::accurate_activations::accurate_silu;
use neural_engine::documents::mil_graph::{GraphValue, MilGraph};
use neural_engine::documents::mil_graph_operations::{BinaryOperation, Reduction, UnaryOperation};
use neural_engine::documents::mil_graph_quantization::SymmetricInt8Weights;
use neural_engine::graph_interface::GraphFeature;
use neural_engine::program_shape::ProgramShape;
use neural_engine::weights::half_precision::f32_to_f16_bits;
use neural_engine::weights::walsh_hadamard::walsh_hadamard_in_place;
use runtime_integration::MlxRuntime;

use crate::support::mlx_projection::{
    build_projection, slice_and_apply_swiglu, token_major, upload,
};
use crate::support::projection_fixture::ProjectionFixture;
use crate::support::quantized_operation::{quantize_and_round_trip, quantized_form};

const CONTRACTION_PART_WIDTH: usize = 2048;
/// Fixed symmetric int8 quantization scale for inputs normalized to `[-1, 1]`.
const UNIT_INT8_SCALE: f32 = 1.0 / 127.0;
/// Exact fp16 power-of-two floor well above smallest normal fp16 (`6.1e-5`).
const PEAK_FLOOR: f32 = 1.0 / 1024.0;

/// Quantization / precision mode for a linear 1x1 convolution stage on ANE.
#[derive(Clone, Copy, Debug)]
pub(super) enum LinearStageMode {
    /// Dynamic per-token peak rescaling into `[-1, 1]` before `W8A8` int8 conv,
    /// followed by exact peak multiplication (immune to outlier/magnitude drift).
    DynamicW8A8,
    /// Static symmetric `W8A8` quantization assuming activations in `[-static_max, static_max]`.
    StaticW8A8 { static_max: f32 },
    /// Plain FP16 weight-blob 1x1 convolution (no int8 quantization).
    Fp16Dense,
}

impl LinearStageMode {
    pub(super) fn w8a8(is_dynamic: bool, static_max: f32) -> Self {
        if is_dynamic {
            Self::DynamicW8A8
        } else {
            Self::StaticW8A8 { static_max }
        }
    }
}

/// Emits one linear projection stage (`[1, in_c, 1, T] -> [1, out_c, 1, T]`)
/// splitting the contraction axis into `<= 2048`-channel parts so wide
/// projections stay inside ANE's compiler limits.
pub(super) fn emit_linear_conv_stage(
    graph: &mut MilGraph,
    activations: &GraphValue,
    row_major_weights: &[f32],
    output_channels: usize,
    input_channels: usize,
    mode: LinearStageMode,
) -> GraphValue {
    let (stage_input, dynamic_peak) = prepare_stage_input(graph, activations, mode);
    let use_fp16_weights = matches!(mode, LinearStageMode::Fp16Dense);
    let part_width = CONTRACTION_PART_WIDTH.min(input_channels);
    let part_count = input_channels / part_width;
    let mut accumulated: Option<GraphValue> = None;

    for part_index in 0..part_count {
        let col_start = part_index * part_width;
        let part_input = if part_count == 1 {
            stage_input.clone()
        } else {
            graph
                .slice_axis(&stage_input, 1, col_start, part_width)
                .expect("slice contraction part")
        };
        let part_weights = slice_weight_columns(
            row_major_weights,
            output_channels,
            input_channels,
            col_start,
            part_width,
        );
        let mil_weight = if use_fp16_weights {
            let fp16_bits: Vec<u16> = part_weights.iter().map(|&v| f32_to_f16_bits(v)).collect();
            graph
                .fp16_weight_blob(&[output_channels, part_width, 1, 1], &fp16_bits)
                .expect("fp16 weight blob")
        } else {
            let quantized_weights = SymmetricInt8Weights::quantize_per_channel(
                &part_weights,
                output_channels,
                part_width,
            )
            .expect("quantize int8 weights");
            graph.affine_dequantize_int8_weight(&quantized_weights)
        };
        let part_output = graph
            .convolution(&part_input, &mil_weight, [0, 0, 0, 0], 1)
            .expect("1x1 conv");
        accumulated = Some(match accumulated {
            None => part_output,
            Some(prior) => graph
                .binary(BinaryOperation::Add, &prior, &part_output)
                .expect("sum contraction parts"),
        });
    }

    let projected = accumulated.expect("at least one contraction part");
    match dynamic_peak {
        Some(peak) => graph
            .binary(BinaryOperation::Multiply, &projected, &peak)
            .expect("restore dynamic peak"),
        None => projected,
    }
}

fn prepare_stage_input(
    graph: &mut MilGraph,
    activations: &GraphValue,
    mode: LinearStageMode,
) -> (GraphValue, Option<GraphValue>) {
    match mode {
        LinearStageMode::Fp16Dense => (activations.clone(), None),
        LinearStageMode::StaticW8A8 { static_max } => {
            let quantized = graph
                .quantize_dequantize_int8(activations, static_max.max(1e-3) / 127.0)
                .expect("static w8a8 quantize_dequantize");
            (quantized, None)
        }
        LinearStageMode::DynamicW8A8 => {
            let abs_x = graph.unary(UnaryOperation::Abs, activations).expect("abs");
            let raw_peak = graph
                .reduce(Reduction::Max, &abs_x, &[1])
                .expect("per-token peak");
            let floor_scalar = graph.fp16_scalar(PEAK_FLOOR);
            let safe_peak = graph
                .binary(BinaryOperation::Maximum, &raw_peak, &floor_scalar)
                .expect("safe peak");
            // Multiply by reciprocal(peak) rather than dividing every channel by peak.
            let one_scalar = graph.fp16_scalar(1.0);
            let inv_peak = graph
                .binary(BinaryOperation::Divide, &one_scalar, &safe_peak)
                .expect("inv peak");
            let normalized = graph
                .binary(BinaryOperation::Multiply, activations, &inv_peak)
                .expect("normalize to [-1, 1]");
            let quantized = graph
                .quantize_dequantize_int8(&normalized, UNIT_INT8_SCALE)
                .expect("dynamic w8a8 quantize_dequantize");
            (quantized, Some(safe_peak))
        }
    }
}

fn slice_weight_columns(
    row_major_weights: &[f32],
    output_channels: usize,
    input_channels: usize,
    col_start: usize,
    part_width: usize,
) -> Vec<f32> {
    if col_start == 0 && part_width == input_channels {
        return row_major_weights.to_vec();
    }
    let mut part_weights = Vec::with_capacity(output_channels * part_width);
    for row_weights in row_major_weights.chunks_exact(input_channels) {
        part_weights.extend_from_slice(&row_weights[col_start..col_start + part_width]);
    }
    part_weights
}

/// Builds a single-projection (`"x"` -> `"y"`) MIL graph using `mode`.
pub(super) fn build_linear_projection_graph(
    input_channels: usize,
    output_channels: usize,
    token_count: usize,
    row_major_weights: &[f32],
    mode: LinearStageMode,
) -> MilGraph {
    let mut graph = MilGraph::new();
    let x_in = graph.input(GraphFeature::new("x", input_channels, token_count).expect("x"));
    let y_out = emit_linear_conv_stage(
        &mut graph,
        &x_in,
        row_major_weights,
        output_channels,
        input_channels,
        mode,
    );
    graph.output("y", &y_out).expect("y");
    graph
}

/// Builds a fused `gate+up -> accurate_silu * up -> down` SwiGLU MLP graph.
pub(super) fn build_swiglu_mlp_graph(
    hidden_channels: usize,
    intermediate_channels: usize,
    token_count: usize,
    gate_up_weights: &[f32],
    down_weights: &[f32],
    mode: LinearStageMode,
) -> MilGraph {
    let mut graph = MilGraph::new();
    let x_in = graph.input(GraphFeature::new("x", hidden_channels, token_count).expect("x"));
    let gate_and_up = emit_linear_conv_stage(
        &mut graph,
        &x_in,
        gate_up_weights,
        2 * intermediate_channels,
        hidden_channels,
        mode,
    );
    let gate = graph
        .slice_axis(&gate_and_up, 1, 0, intermediate_channels)
        .expect("slice gate");
    let up = graph
        .slice_axis(
            &gate_and_up,
            1,
            intermediate_channels,
            intermediate_channels,
        )
        .expect("slice up");
    let silu_gate = accurate_silu(&mut graph, &gate).expect("accurate silu");
    let gated = graph
        .binary(BinaryOperation::Multiply, &silu_gate, &up)
        .expect("swiglu mul");
    let down_out = emit_linear_conv_stage(
        &mut graph,
        &gated,
        down_weights,
        hidden_channels,
        intermediate_channels,
        mode,
    );
    graph.output("y", &down_out).expect("y");
    graph
}

/// Uploads a `ProjectionFixture`'s token-major fp16 activations to MLX.
pub(super) fn upload_projection_fixture(
    runtime: &MlxRuntime,
    shape: ProgramShape,
    fp16_weights: Vec<u16>,
) -> (ProjectionFixture, MlxArray) {
    let fixture = ProjectionFixture::with_fp16_weights(shape, fp16_weights);
    let token_major_in = upload(
        runtime,
        &token_major(&fixture),
        &[1, shape.token_count() as i32, shape.input_channels() as i32],
        MlxDtype::Float16,
    );
    (fixture, token_major_in)
}

/// Packed 4-bit MLX affine weights and dequantized fp16 copies for a SwiGLU MLP.
pub(super) struct Quantized4BitMlpFixture {
    pub(super) gate_up_packed: MlxArray,
    pub(super) gate_up_scales: MlxArray,
    pub(super) gate_up_biases: MlxArray,
    pub(super) gate_up_fp16: Vec<u16>,
    pub(super) down_packed: MlxArray,
    pub(super) down_scales: MlxArray,
    pub(super) down_biases: MlxArray,
    pub(super) down_fp16: Vec<u16>,
    pub(super) intermediate_channels: usize,
    pub(super) token_count: usize,
}

impl Quantized4BitMlpFixture {
    pub(super) fn generate(
        runtime: &MlxRuntime,
        hidden_channels: usize,
        intermediate_channels: usize,
        token_count: usize,
    ) -> Self {
        let gate_up_shape =
            ProgramShape::new(hidden_channels, 2 * intermediate_channels, token_count)
                .expect("gate_up shape");
        let down_shape = ProgramShape::new(intermediate_channels, hidden_channels, token_count)
            .expect("down shape");
        let (gate_up_packed, gate_up_scales, gate_up_biases, gate_up_fp16) =
            quantize_and_round_trip(runtime, gate_up_shape);
        let (down_packed, down_scales, down_biases, down_fp16) =
            quantize_and_round_trip(runtime, down_shape);
        Self {
            gate_up_packed,
            gate_up_scales,
            gate_up_biases,
            gate_up_fp16,
            down_packed,
            down_scales,
            down_biases,
            down_fp16,
            intermediate_channels,
            token_count,
        }
    }

    pub(super) fn run_gpu(
        &self,
        runtime: &MlxRuntime,
        compiled_swiglu: &MlxCompiledSwiGlu,
        token_major_in: &MlxArray,
    ) -> MlxArray {
        let gate_up = build_projection(
            runtime,
            &quantized_form(
                token_major_in,
                &self.gate_up_packed,
                &self.gate_up_scales,
                &self.gate_up_biases,
            ),
        );
        let gated = slice_and_apply_swiglu(
            runtime,
            compiled_swiglu,
            &gate_up,
            self.token_count as i32,
            self.intermediate_channels as i32,
        );
        build_projection(
            runtime,
            &quantized_form(
                &gated,
                &self.down_packed,
                &self.down_scales,
                &self.down_biases,
            ),
        )
    }
}

const HADAMARD_BLOCK_SIZE: usize = 128;

/// Applies an orthonormal block-128 Walsh-Hadamard transform to every row.
pub(super) fn rotate_weight_rows_hadamard(weights: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let norm = 1.0 / (HADAMARD_BLOCK_SIZE as f32).sqrt();
    let mut rotated = weights.to_vec();
    for row_index in 0..rows {
        let row_slice = &mut rotated[row_index * cols..(row_index + 1) * cols];
        for block in row_slice.as_chunks_mut::<HADAMARD_BLOCK_SIZE>().0 {
            walsh_hadamard_in_place(block);
            for value in block.iter_mut() {
                *value *= norm;
            }
        }
    }
    rotated
}

/// Applies the matching block-128 Walsh-Hadamard rotation to an MLX bf16 tensor.
pub(super) fn apply_block_hadamard_mlx(
    runtime: &MlxRuntime,
    input: &MlxArray,
    cols: usize,
) -> MlxArray {
    let raw = super::parity_harness::read_mlx_reference_f32(runtime, input);
    let rows = raw.len() / cols;
    let rotated = rotate_weight_rows_hadamard(&raw, rows, cols);
    let array_f32 = runtime
        .array_from_f32(&rotated, &input.shape())
        .expect("upload rotated input");
    let array_bf16 = runtime
        .astype(&array_f32, MlxDtype::BFloat16)
        .expect("cast rotated bf16");
    runtime
        .evaluate_arrays(&[&array_bf16])
        .expect("eval rotated bf16");
    array_bf16
}
