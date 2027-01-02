//! Seam that lets an external accelerator (such as Apple Neural Engine
//! Thermal Offload Mode, issue #3661) execute a decoder layer's `Mixer OUT`
//! projection (`linear_attn.out_proj` or `self_attn.o_proj`) during multi-token
//! prompt prefill while leaving single-token decode, draft-tree verification,
//! and short tails on the GPU.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::model::base::Qwen3_5ModelBase;
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;

/// Live session telemetry shared across Apple Neural Engine text-prefill
/// engines (`Mixer OUT`, `Shared Expert`, `Attention-IN`, and `in_proj_z`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AnePrefillEngineTelemetry {
    pub tile_token_count: usize,
    pub layer_count: usize,
    pub loaded_layer_count: usize,
    pub offloaded_layer_invocations: u64,
    pub offloaded_tokens: u64,
    pub total_gpu_eval_microseconds: u64,
    pub total_cb1_wait_microseconds: u64,
    pub total_write_input_microseconds: u64,
    pub total_ane_predict_microseconds: u64,
    pub total_read_output_microseconds: u64,
    pub total_join_wait_microseconds: u64,
    pub total_handoff_microseconds: u64,
}

/// Live session telemetry for `Mixer OUT` offload on the Apple Neural Engine.
pub type MixerOutOffloadTelemetry = AnePrefillEngineTelemetry;

/// Already-dispatched background ANE job (from Cross-Span Lookahead or a
/// unified pre-MoE single-barrier dispatch) ready to join into the GPU graph.
pub struct InFlightAneOverlapJob {
    pub pending: Box<dyn PendingAneOverlapOutput>,
    pub offloaded_tokens: i32,
    pub token_count: i32,
    pub is_fail_closed: bool,
}

impl std::fmt::Debug for InFlightAneOverlapJob {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "InFlightAneOverlapJob(offloaded={}, total={}, fail_closed={})",
            self.offloaded_tokens, self.token_count, self.is_fail_closed
        )
    }
}

/// In-flight background ANE overlap job joined back into the GPU graph
/// (`Shared Expert`, `Attention-IN`, or GDN `in_proj_z`, issue #3662).
pub trait PendingAneOverlapOutput {
    /// Blocks until ANE finishes and returns lazy token-major
    /// `[1, tile_count * tile_token_count, output_channels]` in `result_dtype`.
    fn join_output(
        self: Box<Self>,
        runtime: &MlxRuntime,
        result_dtype: MlxDtype,
    ) -> Result<MlxArray, String>;

    /// Blocks until ANE finishes and returns `residual + ane_output` in
    /// `result_dtype`, fusing the addition into the channel-major -> token-major
    /// Metal transpose kernel whenever geometry matches.
    fn join_output_adding_residual(
        self: Box<Self>,
        runtime: &MlxRuntime,
        residual: &MlxArray,
        result_dtype: MlxDtype,
    ) -> Result<MlxArray, String> {
        let ane_output = self.join_output(runtime, result_dtype)?;
        runtime
            .add(residual, &ane_output)
            .map_err(|error| error.to_string())
    }
}

/// Prepared channel-major fp16 tiles (and optional `PreScaledW8A8` peaks)
/// ready for Metal evaluation and asynchronous background ANE dispatch.
pub trait PreparedAneOverlapTiles {
    /// Appends the prepared GPU arrays (`channel_major_fp16` and optional
    /// `token_peaks`) to `arrays` so callers co-scheduling multiple ANE jobs
    /// can evaluate all of them in a single Metal `evaluate_arrays` barrier.
    fn append_evaluation_arrays<'a>(&'a self, arrays: &mut Vec<&'a MlxArray>);

    /// Dispatches already-evaluated tiles onto the background ANE worker thread
    /// without issuing another `evaluate_arrays` barrier, attributing
    /// `cb1_wait_microseconds` to telemetry.
    fn dispatch_evaluated_tiles(
        self: Box<Self>,
        cb1_wait_microseconds: u64,
    ) -> Result<Box<dyn PendingAneOverlapOutput>, String>;

    /// Waits only on `CB1` and dispatches tiles onto the background ANE worker
    /// thread while concurrent GPU work (`CB2`) runs.
    fn dispatch_after_gpu_enqueue(
        self: Box<Self>,
        runtime: &MlxRuntime,
    ) -> Result<Box<dyn PendingAneOverlapOutput>, String>;
}

/// Parameters for one `Mixer OUT` multi-tile projection on an external accelerator.
pub struct MixerOutTileRequest<'a> {
    pub layer_index: usize,
    pub input: &'a MlxArray,
    pub tile_count: usize,
    pub is_channel_major_fp16: bool,
    pub result_dtype: MlxDtype,
}

/// Parameters describing channel-major FP16 ANE tiles to emit directly from
/// a fused hyper-connection `lane_mixing_read` Metal kernel (#3688).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AneTileEmissionSpec {
    pub tile_token_count: usize,
    pub compute_unit_scale: bool,
}

/// Pre-prepared channel-major FP16 tiles (and optional `PreScaledW8A8` per-token
/// peaks) emitted directly from a fused `lane_mixing_read` Metal kernel (#3688)
/// so `AsyncOverlapCore::prepare_and_flush_cb1` skips the standalone transpose
/// and peak-reduction dispatch.
#[derive(Debug)]
pub struct PrePreparedAneInputTiles {
    pub channel_major_fp16: MlxArray,
    pub token_peaks: Option<MlxArray>,
    pub tile_count: usize,
    pub tile_token_count: usize,
    pub compute_unit_scale: bool,
}

/// Parameters for preparing one asynchronous ANE overlap (`CB1`) tile batch
/// (`Shared Expert` or GDN `in_proj_z`).
pub struct AneOverlapTileRequest<'a> {
    pub runtime: &'a MlxRuntime,
    pub layer_index: usize,
    pub hidden_states: &'a MlxArray,
    pub tile_count: usize,
    pub pre_prepared_tiles: Option<&'a PrePreparedAneInputTiles>,
}

/// Hardware-agnostic seam for offloading `Mixer OUT` (`4,096 -> 2,048`) tiles
/// during prompt prefill without leaking Core ML types into model math.
pub trait MixerOutEngine: std::fmt::Debug {
    /// Fixed spatial tile width (`512` or `1,024`) compiled into the ANE package.
    fn tile_token_count(&self) -> usize;

    /// Whether `token_count` contains at least one full ANE tile and offload is
    /// currently permitted (active, unpaused, and healthy).
    fn handles(&self, token_count: i32) -> bool;

    /// Whether failures must abort the forward pass instead of falling back to GPU
    /// (true in hardware parity contracts, false during live serving).
    fn is_fail_closed(&self) -> bool;

    /// Projects `tile_count` consecutive tiles for `layer_index`, returning a
    /// lazy `[1, tile_count * tile_token_count, output_channels]` array in
    /// `result_dtype`.
    ///
    /// When `is_channel_major_fp16` is `true`, `input` is already evaluated or
    /// lazily constructed as row-contiguous `[tile_count, input_channels, tile_width]`
    /// `Float16` (for example from a fused Metal kernel); otherwise `input` is
    /// token-major `[1, tile_count * tile_width, input_channels]`.
    fn project_mixer_out_tiles(
        &self,
        runtime: &MlxRuntime,
        request: MixerOutTileRequest<'_>,
    ) -> Result<MlxArray, String>;

    /// Drops resident Core ML layer handles so idle sessions or tight memory
    /// ceilings release wired Neural Engine surfaces immediately.
    fn release_loaded_layers(&self) -> usize;

    /// Releases idle pooled `PageAlignedFp16Pool` output slabs without unloading
    /// compiled Core ML layer handles (Tier 1 memory reclamation, #3002).
    fn clear_output_slab_pool(&self) {}

    /// Pauses or resumes ANE offload on one loaded model for A-B-A measurements.
    fn set_paused(&self, is_paused: bool);

    /// Whether an unrecoverable ANE execution error disabled offload.
    fn has_failed(&self) -> bool;

    /// Snapshot of cumulative offload counts and timings since model load.
    fn telemetry_snapshot(&self) -> MixerOutOffloadTelemetry;
}

impl Qwen3_5ModelBase {
    /// Returns `(tile_token_count, tile_count)` when an active `MixerOutEngine`
    /// can offload the entire `token_count` with zero remainder tail.
    #[must_use]
    pub fn active_exact_mixer_out_tiles(&self, token_count: i32) -> Option<(usize, usize)> {
        let engine = self.optional_accelerators.mixer_out_engine.as_deref()?;
        if !engine.handles(token_count) {
            return None;
        }
        let tile_width = engine.tile_token_count();
        let positive_tokens = usize::try_from(token_count).ok()?;
        if tile_width == 0 || !positive_tokens.is_multiple_of(tile_width) {
            return None;
        }
        Some((tile_width, positive_tokens / tile_width))
    }

    /// Projects pre-formatted channel-major `[tile_count, input_channels, tile_width]`
    /// fp16 tiles directly through the active `MixerOutEngine`, avoiding any
    /// intermediate GPU transpose launch.
    pub fn project_mixer_out_channel_major_fp16(
        &self,
        layer_index: usize,
        channel_major_fp16: &MlxArray,
        tile_count: usize,
        result_dtype: MlxDtype,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let Some(engine) = self.optional_accelerators.mixer_out_engine.as_deref() else {
            return Ok(None);
        };
        match engine.project_mixer_out_tiles(
            &self.runtime,
            MixerOutTileRequest {
                layer_index,
                input: channel_major_fp16,
                tile_count,
                is_channel_major_fp16: true,
                result_dtype,
            },
        ) {
            Ok(projected) => Ok(Some(projected)),
            Err(error) if engine.is_fail_closed() => Err(TextExecutionError::TextModelForward {
                description: format!(
                    "fail-closed ANE Mixer OUT failed at layer {layer_index}: {error}"
                ),
            }),
            Err(error) => {
                tracing::warn!(
                    layer_index,
                    error = %error,
                    "ANE Mixer OUT channel-major offload failed; falling back to GPU"
                );
                Ok(None)
            }
        }
    }

    /// Runs fused GDN per-head RMSNorm + output gate directly into channel-major
    /// fp16 tiles and projects them through the active `MixerOutEngine` when
    /// `token_count` is an exact multiple of the ANE tile width.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_core::model) fn try_project_linear_attention_mixer_out_channel_major(
        &self,
        kernels: &crate::qwen3_5_core::model_math::fused_norm_rope_and_gate::FusedNormRopeAndGateKernels,
        recurrent_output: &MlxArray,
        output_gate: &MlxArray,
        fused_gate_source: Option<(&MlxArray, i32)>,
        token_count: i32,
        decoder_layer_index: Option<usize>,
        norm_weight: &MlxArray,
        gates_with_sigmoid: bool,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let (Some(layer_index), Some((tile_width, tile_count))) = (
            decoder_layer_index,
            self.active_exact_mixer_out_tiles(token_count),
        ) else {
            return Ok(None);
        };
        let Some(channel_major_kernels) = kernels.mixer_out_channel_major_kernels() else {
            return Ok(None);
        };
        let (gate_tensor, gate_column_offset) = match fused_gate_source {
            Some((combined, offset)) => (combined, offset),
            None => (output_gate, 0),
        };
        let gate_request =
            crate::qwen3_5_core::model_math::mixer_out_channel_major_kernels::GdnRmsNormGateRequest {
                recurrent_output,
                output_gate: gate_tensor,
                norm_weight,
                uses_sigmoid_gate: gates_with_sigmoid,
                gate_column_offset,
            };
        let Some(channel_major_fp16) = channel_major_kernels
            .try_rms_norm_gated_output_channel_major_fp16(
                &self.runtime,
                kernels.rms_norm_epsilon_param(),
                &gate_request,
                tile_width as i32,
            )?
        else {
            return Ok(None);
        };
        self.project_mixer_out_channel_major_fp16(
            layer_index,
            &channel_major_fp16,
            tile_count,
            recurrent_output.dtype(),
        )
    }

    /// Applies full-attention head merge (`[1, H, T, D] -> [1, T, H * D]`),
    /// Qwen's sigmoid output gate, and `o_proj` (`Mixer OUT`).
    ///
    /// When ANE `Mixer OUT` Thermal Offload Mode is active and `query_count`
    /// equals an exact multiple of the ANE tile width, uses the fused
    /// channel-major fp16 Metal kernel to emit `[tile_count, H * D, tile_width]`
    /// fp16 directly, bypassing intermediate BF16 buffers and GPU transposes.
    pub fn gate_attended_and_project_mixer_out(
        &self,
        layer_index: Option<usize>,
        attended: &MlxArray,
        query_count: i32,
        output_gate: &MlxArray,
        output_projection: &Qwen3_5DenseProjection,
    ) -> Result<MlxArray, TextExecutionError> {
        if let (Some(layer_index), Some((tile_width, tile_count))) =
            (layer_index, self.active_exact_mixer_out_tiles(query_count))
            && let Some(kernels) = self.fused_norm_rope_and_gate_kernels.as_ref()
            && let Some(channel_major_kernels) = kernels.mixer_out_channel_major_kernels()
            && let Some(channel_major_fp16) = channel_major_kernels
                .try_attention_gate_channel_major_fp16(
                    &self.runtime,
                    attended,
                    output_gate,
                    tile_width as i32,
                )?
            && let Some(projected) = self.project_mixer_out_channel_major_fp16(
                layer_index,
                &channel_major_fp16,
                tile_count,
                attended.dtype(),
            )?
        {
            return Ok(projected);
        }
        let merged_heads = self.runtime.reshape(
            &self.runtime.transpose_axes(attended, &[0, 2, 1, 3])?,
            &[1, query_count, output_gate.shape()[2]],
        )?;
        let gated = if query_count > 1 {
            self.runtime.apply_compiled_attention_output_gate(
                &self.compiled_elementwise_graphs,
                &merged_heads,
                output_gate,
            )?
        } else {
            self.runtime
                .multiply(&merged_heads, &self.runtime.sigmoid(output_gate)?)?
        };
        self.project_mixer_out_or_gpu(layer_index, &gated, output_projection)
    }

    /// Projects token-major `[1, token_count, input_channels]` mixer output
    /// through the Apple Neural Engine for all full `tile_token_count` tiles
    /// when `MixerOutEngine` is active, executing any trailing remainder
    /// (`token_count % tile_token_count`) or short span directly on the GPU.
    pub fn project_mixer_out_or_gpu(
        &self,
        layer_index: Option<usize>,
        gated_output: &MlxArray,
        output_projection: &Qwen3_5DenseProjection,
    ) -> Result<MlxArray, TextExecutionError> {
        let Some((layer_index, engine, tile_count, offloaded_tokens)) =
            self.eligible_mixer_out_tile_plan(layer_index, gated_output)
        else {
            return self.quantized_linear(gated_output, output_projection);
        };
        let shape = gated_output.shape();
        let token_count = shape[1];
        let Some(ane_output) = self.project_mixer_out_tiled_head(
            layer_index,
            engine,
            gated_output,
            tile_count,
            offloaded_tokens,
            token_count,
        )?
        else {
            return self.quantized_linear(gated_output, output_projection);
        };
        if offloaded_tokens == token_count {
            return Ok(ane_output);
        }
        let tail_input = self.runtime.slice(
            gated_output,
            &[0, offloaded_tokens, 0],
            &[1, token_count, shape[2]],
            &[1, 1, 1],
        )?;
        let tail_output = self.quantized_linear(&tail_input, output_projection)?;
        Ok(self
            .runtime
            .concatenate_axis(&[&ane_output, &tail_output], 1)?)
    }

    fn eligible_mixer_out_tile_plan(
        &self,
        layer_index: Option<usize>,
        gated_output: &MlxArray,
    ) -> Option<(usize, &dyn MixerOutEngine, usize, i32)> {
        let layer_index = layer_index?;
        let engine = self.optional_accelerators.mixer_out_engine.as_deref()?;
        let shape = gated_output.shape();
        if shape.len() != 3 || shape[0] != 1 {
            return None;
        }
        let token_count = shape[1];
        let tile_width = i32::try_from(engine.tile_token_count()).ok()?;
        if !engine.handles(token_count) || tile_width <= 0 || token_count < tile_width {
            return None;
        }
        let tile_count = (token_count / tile_width) as usize;
        let offloaded_tokens = (tile_count as i32) * tile_width;
        Some((layer_index, engine, tile_count, offloaded_tokens))
    }

    fn project_mixer_out_tiled_head(
        &self,
        layer_index: usize,
        engine: &dyn MixerOutEngine,
        gated_output: &MlxArray,
        tile_count: usize,
        offloaded_tokens: i32,
        token_count: i32,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let shape = gated_output.shape();
        let ane_input = if offloaded_tokens == token_count {
            gated_output.retain()?
        } else {
            self.runtime.slice(
                gated_output,
                &[0, 0, 0],
                &[1, offloaded_tokens, shape[2]],
                &[1, 1, 1],
            )?
        };
        match engine.project_mixer_out_tiles(
            &self.runtime,
            MixerOutTileRequest {
                layer_index,
                input: &ane_input,
                tile_count,
                is_channel_major_fp16: false,
                result_dtype: gated_output.dtype(),
            },
        ) {
            Ok(projected) => Ok(Some(projected)),
            Err(error) if engine.is_fail_closed() => Err(TextExecutionError::TextModelForward {
                description: format!(
                    "fail-closed ANE Mixer OUT failed at layer {layer_index}: {error}"
                ),
            }),
            Err(error) => {
                tracing::warn!(
                    layer_index,
                    error = %error,
                    "ANE Mixer OUT offload failed; falling back to GPU"
                );
                Ok(None)
            }
        }
    }
}
