//! Zero-copy fused QKV split + QK RMSNorm + head-first transpose + RoPE +
//! optional output-gate pack dispatch over interleaved, de-interleaved, and
//! ANE-omitted `combined_qkv` buffers (#3177, #3687).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_template::integer as int_arg;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::fused_norm_rope_and_gate::{
    QkNormRopeGeometry, are_qk_norm_rope_heads_valid, prepare_rope_positions,
    qk_norm_rope_template_args, short_kernel_return_error, validate_qk_norm_rope_dtypes,
};

/// Column layout of a contiguous `[1, T, TOTAL_COLS]` full-attention projection
/// buffer passed to `try_fused_qkv_norm_rope_gate`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FusedQkvGateLayout {
    /// Interleaved per-head layout `[H_Q * 2 * D (q, gate), H_KV * D, H_KV * D, ...]`.
    Interleaved,
    /// De-interleaved layout `[H_Q * D (queries), H_KV * D, H_KV * D, ...]` with
    /// contiguous `q_gate` (`H_Q * D` columns) starting at `gate_col_offset`.
    DeinterleavedAtOffset(i32),
    /// De-interleaved prefix `[H_Q * D (queries), H_KV * D, H_KV * D, ...]` with
    /// `q_gate` omitted because ANE computes it concurrently (#3687).
    OmittedForAsyncAneGate,
}

impl FusedQkvGateLayout {
    const fn template_gate_col_offset(self) -> i32 {
        match self {
            Self::Interleaved => 0,
            Self::DeinterleavedAtOffset(offset) => offset,
            Self::OmittedForAsyncAneGate => -1,
        }
    }
}

/// Bundled arguments for one zero-copy fused QKV split + QK-Norm + RoPE + gate launch.
pub struct FusedQkvNormRopeRequest<'a> {
    pub combined_qkv: &'a MlxArray,
    pub query_heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    pub query_norm_weight: &'a MlxArray,
    pub key_norm_weight: &'a MlxArray,
    pub token_position_offsets: Option<&'a MlxArray>,
    pub rotary_dimension: i32,
    pub rope_offset_tokens: i32,
    pub cast_back_to_input_dtype: bool,
    pub gate_layout: FusedQkvGateLayout,
}

/// Outputs from one zero-copy fused QKV split + QK RMSNorm + RoPE + optional
/// output-gate Metal launch.
pub struct FusedQkvNormRopeGateOutput {
    pub rotated_queries: MlxArray,
    pub rotated_keys: MlxArray,
    pub transposed_values: MlxArray,
    /// `[1, T, H_Q * D]` when `gate_layout` carries a gate, or `None` when
    /// `FusedQkvGateLayout::OmittedForAsyncAneGate` skipped gate emission.
    pub output_gate: Option<MlxArray>,
}

struct ValidatedFusedQkvGeometry {
    geometry: QkNormRopeGeometry,
    query_width: i32,
    grid_head_blocks: i32,
    gate_layout: FusedQkvGateLayout,
}

fn are_fused_qkv_columns_valid(
    gate_layout: FusedQkvGateLayout,
    total_cols: i32,
    query_width: i32,
    kv_total: i32,
) -> bool {
    match gate_layout {
        FusedQkvGateLayout::Interleaved => query_width
            .checked_mul(2)
            .and_then(|doubled| doubled.checked_add(kv_total))
            .is_some_and(|min_cols| total_cols >= min_cols),
        FusedQkvGateLayout::DeinterleavedAtOffset(offset) => {
            let Some(qkv_prefix) = query_width.checked_add(kv_total) else {
                return false;
            };
            offset >= qkv_prefix
                && offset
                    .checked_add(query_width)
                    .is_some_and(|end| end <= total_cols)
        }
        FusedQkvGateLayout::OmittedForAsyncAneGate => query_width
            .checked_add(kv_total)
            .is_some_and(|min_cols| total_cols >= min_cols),
    }
}

fn validate_fused_qkv_norm_rope_gate_geometry(
    req: &FusedQkvNormRopeRequest<'_>,
) -> Option<ValidatedFusedQkvGeometry> {
    let combined_shape = req.combined_qkv.shape();
    if combined_shape.len() != 3 || combined_shape[0] != 1 {
        return None;
    }
    let heads_valid = are_qk_norm_rope_heads_valid(
        combined_shape[1],
        req.query_heads,
        req.kv_heads,
        req.head_dim,
        req.rotary_dimension,
    );
    let dtypes_valid = validate_qk_norm_rope_dtypes(
        req.combined_qkv,
        req.combined_qkv,
        req.query_norm_weight,
        req.key_norm_weight,
        req.head_dim,
        req.cast_back_to_input_dtype,
    );
    if !heads_valid || !dtypes_valid {
        return None;
    }
    let query_width = req.query_heads.checked_mul(req.head_dim)?;
    let kv_total = req.kv_heads.checked_mul(2)?.checked_mul(req.head_dim)?;
    let grid_head_blocks = req.query_heads.checked_add(req.kv_heads.checked_mul(2)?)?;
    if !are_fused_qkv_columns_valid(req.gate_layout, combined_shape[2], query_width, kv_total) {
        return None;
    }
    Some(ValidatedFusedQkvGeometry {
        geometry: QkNormRopeGeometry {
            token_count: combined_shape[1],
            query_heads: req.query_heads,
            kv_heads: req.kv_heads,
            head_dim: req.head_dim,
        },
        query_width,
        grid_head_blocks,
        gate_layout: req.gate_layout,
    })
}

fn fused_qkv_output_specs(
    validated: &ValidatedFusedQkvGeometry,
    io_dtype: MlxDtype,
) -> [MlxMetalKernelOutput; 4] {
    let g = &validated.geometry;
    let gate_shape = match validated.gate_layout {
        FusedQkvGateLayout::OmittedForAsyncAneGate => vec![1],
        FusedQkvGateLayout::Interleaved | FusedQkvGateLayout::DeinterleavedAtOffset(_) => {
            vec![1, g.token_count, validated.query_width]
        }
    };
    [
        MlxMetalKernelOutput::new(vec![1, g.query_heads, g.token_count, g.head_dim], io_dtype),
        MlxMetalKernelOutput::new(vec![1, g.kv_heads, g.token_count, g.head_dim], io_dtype),
        MlxMetalKernelOutput::new(vec![1, g.kv_heads, g.token_count, g.head_dim], io_dtype),
        MlxMetalKernelOutput::new(gate_shape, io_dtype),
    ]
}

fn unpack_fused_qkv_outputs(
    outputs: Vec<MlxArray>,
    gate_layout: FusedQkvGateLayout,
) -> Result<Option<FusedQkvNormRopeGateOutput>, MlxRuntimeError> {
    let mut output_iter = outputs.into_iter();
    match (
        output_iter.next(),
        output_iter.next(),
        output_iter.next(),
        output_iter.next(),
    ) {
        (Some(rotated_queries), Some(rotated_keys), Some(transposed_values), Some(output_gate)) => {
            let output_gate = match gate_layout {
                FusedQkvGateLayout::OmittedForAsyncAneGate => None,
                FusedQkvGateLayout::Interleaved | FusedQkvGateLayout::DeinterleavedAtOffset(_) => {
                    Some(output_gate)
                }
            };
            Ok(Some(FusedQkvNormRopeGateOutput {
                rotated_queries,
                rotated_keys,
                transposed_values,
                output_gate,
            }))
        }
        _ => Err(short_kernel_return_error(
            "fused QKV split+Norm+RoPE+gate kernel",
            "kernel returned fewer than four output arrays",
        )),
    }
}

pub(super) fn dispatch_fused_qkv_norm_rope_gate(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    params: &MlxArray,
    req: &FusedQkvNormRopeRequest<'_>,
) -> Result<Option<FusedQkvNormRopeGateOutput>, MlxRuntimeError> {
    let Some(validated) = validate_fused_qkv_norm_rope_gate_geometry(req) else {
        return Ok(None);
    };
    let geometry = &validated.geometry;
    let Some((positions_array, use_positions)) = prepare_rope_positions(
        runtime,
        geometry.token_count,
        req.token_position_offsets,
        req.rope_offset_tokens,
    )?
    else {
        return Ok(None);
    };
    let io_dtype = req.combined_qkv.dtype();
    let [t, tw, hq, hkv, d, rot, up] = qk_norm_rope_template_args(
        io_dtype,
        req.query_norm_weight.dtype(),
        geometry,
        req.rotary_dimension,
        use_positions,
    );
    let template_args = [
        t,
        tw,
        hq,
        hkv,
        d,
        rot,
        up,
        int_arg(
            "GATE_COL_OFFSET",
            req.gate_layout.template_gate_col_offset(),
        ),
    ];
    let outputs = runtime.apply_metal_kernel(
        kernel,
        &[
            req.combined_qkv,
            req.query_norm_weight,
            req.key_norm_weight,
            &positions_array,
            params,
        ],
        &fused_qkv_output_specs(&validated, io_dtype),
        [32, geometry.token_count, validated.grid_head_blocks],
        [32, 1, 1],
        &template_args,
    )?;
    unpack_fused_qkv_outputs(outputs, req.gate_layout)
}
