//! Shared plan types, output specs, and kernel launch helpers for scalar and
//! M5 NAX hyper-connection decode kernels.

use mlx_bridge::{
    MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument,
};
use model_primitives::metal_kernel_template::{dtype as dtype_arg, integer as int_arg};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::hyper_connection::LaneRead;

/// Optional pending residual write-back from the preceding block to fold into
/// Launch 1 (`write_norm_down` or `hc_prefill_write_norm`).
#[derive(Clone, Copy)]
pub struct PendingLaneWriteBack<'a> {
    pub block_output: &'a MlxArray,
    pub write_back_weights: &'a MlxArray,
}

/// Output of one fused HC decode read (plus updated and normalized lanes for
/// callers that reuse either tensor).
pub struct FusedHcDecodeOutput {
    pub lanes: MlxArray,
    pub normalized_lanes: MlxArray,
    pub block_input: MlxArray,
    pub write_back_weights: MlxArray,
}

impl FusedHcDecodeOutput {
    /// Converts into the `LaneRead` expected by decoder layer blocks.
    pub fn into_lane_read(self) -> LaneRead {
        LaneRead {
            block_input: self.block_input,
            lanes: self.lanes,
            write_back_weights: self.write_back_weights,
            pre_prepared_ane_tiles: None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct QuantizedHcLinear<'a> {
    pub(super) packed_weight: &'a MlxArray,
    pub(super) scales: &'a MlxArray,
    pub(super) biases: &'a MlxArray,
    pub(super) bits: i32,
    pub(super) group_size: i32,
    pub(super) output_rows: i32,
}

pub(super) struct HcDecodePlan<'a> {
    pub(super) dtype: MlxDtype,
    pub(super) row_count: i32,
    pub(super) up_row_tile: i32,
    pub(super) hidden_width: i32,
    pub(super) lane_count: i32,
    pub(super) total_width: i32,
    pub(super) lowrank_width: i32,
    pub(super) has_inject: bool,
    pub(super) inject_row_offset: i32,
    pub(super) down_rows_per_simdgroup: i32,
    pub(super) up_outputs_per_threadgroup: i32,
    pub(super) up_threads: i32,
    pub(super) down: QuantizedHcLinear<'a>,
    pub(super) inject: QuantizedHcLinear<'a>,
    pub(super) up: QuantizedHcLinear<'a>,
}

impl<'a> HcDecodePlan<'a> {
    pub(super) fn lanes_output_spec(&self) -> MlxMetalKernelOutput {
        MlxMetalKernelOutput::new(vec![1, self.row_count, self.total_width], self.dtype)
    }

    pub(super) fn partials_output_spec(&self, slice_count: i32) -> MlxMetalKernelOutput {
        MlxMetalKernelOutput::new(
            vec![
                self.row_count,
                slice_count,
                self.lowrank_width + self.lane_count,
            ],
            MlxDtype::Float32,
        )
    }

    pub(super) fn down_weight_inputs(&self) -> [&'a MlxArray; 6] {
        [
            self.down.packed_weight,
            self.down.scales,
            self.down.biases,
            self.inject.packed_weight,
            self.inject.scales,
            self.inject.biases,
        ]
    }

    pub(super) fn down_common_template(&self) -> Vec<MlxMetalKernelTemplateArgument> {
        vec![
            dtype_arg("T", self.dtype),
            int_arg("BITS_D", self.down.bits),
            int_arg("BITS_I", self.inject.bits),
            int_arg("GS_D", self.down.group_size),
            int_arg("GS_I", self.inject.group_size),
            int_arg("K", self.total_width),
            int_arg("R", self.lowrank_width),
            int_arg("HC", self.lane_count),
            int_arg("INJ", i32::from(self.has_inject)),
            int_arg("INJ_ROW_OFFSET", self.inject_row_offset),
        ]
    }

    pub(super) fn up_mix_inputs<'b>(
        &self,
        normalized_lanes: &'b MlxArray,
        partials: &'b MlxArray,
    ) -> [&'b MlxArray; 5]
    where
        'a: 'b,
    {
        [
            normalized_lanes,
            partials,
            self.up.packed_weight,
            self.up.scales,
            self.up.biases,
        ]
    }

    pub(super) fn up_mix_outputs(&self) -> [MlxMetalKernelOutput; 2] {
        [
            MlxMetalKernelOutput::new(vec![1, self.row_count, self.hidden_width], self.dtype),
            MlxMetalKernelOutput::new(vec![1, self.row_count, self.lane_count], self.dtype),
        ]
    }

    pub(super) fn up_common_template(&self) -> Vec<MlxMetalKernelTemplateArgument> {
        vec![
            dtype_arg("T", self.dtype),
            int_arg("BITS_U", self.up.bits),
            int_arg("GS_U", self.up.group_size),
            int_arg("K", self.total_width),
            int_arg("R", self.lowrank_width),
            int_arg("HC", self.lane_count),
            int_arg("H", self.hidden_width),
            int_arg("INJ", i32::from(self.has_inject)),
        ]
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_up_mix_kernel(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    normalized_lanes: &MlxArray,
    partials: &MlxArray,
    plan: &HcDecodePlan<'_>,
    grid: [i32; 3],
    threadgroup: [i32; 3],
    extra_template_args: &[MlxMetalKernelTemplateArgument],
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let mut template = plan.up_common_template();
    template.extend(extra_template_args.iter().cloned());
    let mut outputs = runtime.apply_metal_kernel(
        kernel,
        &plan.up_mix_inputs(normalized_lanes, partials),
        &plan.up_mix_outputs(),
        grid,
        threadgroup,
        &template,
    )?;
    let write_back_weights = pop_output(&mut outputs, "missing inj output")?;
    let block_input = pop_output(&mut outputs, "missing mixed output")?;
    Ok((block_input, write_back_weights))
}

pub(super) fn pop_output(
    outputs: &mut Vec<MlxArray>,
    missing_message: &'static str,
) -> Result<MlxArray, MlxRuntimeError> {
    outputs.pop().ok_or_else(|| hc_error(missing_message))
}

pub(super) fn hc_error(description: &'static str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "apply fused hyper-connection decode kernel",
        description: description.to_owned(),
    }
}
