//! First-class Metal kernels for Inkling-2 relative-distance-bias + learnable-sink
//! GQA flash SDPA (`GQA = 3`, `D = 128`):
//! - `astro_family_inkling2_relative_sink_sdpa_prefill_nax` (`Q > 16`, M5+ Metal 4
//!   NAX tensor cores, `WM = 3` GQA-in-TG, 0 B SRAM, 0 barriers, probed once)
//! - `astro_family_inkling2_relative_sink_sdpa_prefill` (`Q > 16`, SIMT fallback
//!   for pre-M5 Apple Silicon)
//! - `astro_family_inkling2_relative_sink_sdpa_decode` (`Q <= 16`, 8-way split-K
//!   cooperative online-softmax reduction in 4.1 KiB SRAM)

#[cfg(target_os = "macos")]
use std::cell::OnceCell;

use mlx_bridge::MlxArray;
#[cfg(target_os = "macos")]
use mlx_bridge::{MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
#[cfg(target_os = "macos")]
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
#[cfg(target_os = "macos")]
use model_primitives::metal_kernel_template::{
    dtype as dtype_template_argument, integer as integer_template_argument,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

#[cfg(target_os = "macos")]
use crate::metal_kernels::{
    ASTRO_FAMILY_INKLING2_RELATIVE_SINK_SDPA_DECODE,
    ASTRO_FAMILY_INKLING2_RELATIVE_SINK_SDPA_PREFILL,
    ASTRO_FAMILY_INKLING2_RELATIVE_SINK_SDPA_PREFILL_NAX,
};
use crate::request_memory::AttentionView;

use super::relative_scoring::AttentionQueries;

#[cfg(target_os = "macos")]
const REQUIRED_GQA_RATIO: i32 = 3;
#[cfg(target_os = "macos")]
const REQUIRED_HEAD_DIMENSION: i32 = 128;
#[cfg(target_os = "macos")]
const DECODE_MAX_QUERY_COUNT: i32 = 16;
#[cfg(target_os = "macos")]
const SIMD_WIDTH: i32 = 32;
#[cfg(target_os = "macos")]
const DECODE_SPLIT_K: i32 = 8;
#[cfg(target_os = "macos")]
const PREFILL_QUERIES_PER_TG: i32 = 4;
#[cfg(target_os = "macos")]
const NAX_PREFILL_Q_TILE: i32 = 16;

#[cfg(target_os = "macos")]
struct RelativeSinkSdpaKernels {
    prefill_nax: Option<MlxMetalKernel>,
    prefill_simt: MlxMetalKernel,
    decode: MlxMetalKernel,
}

#[cfg(target_os = "macos")]
thread_local! {
    static DECLARED_KERNELS: OnceCell<Option<RelativeSinkSdpaKernels>> = const { OnceCell::new() };
}

#[cfg(target_os = "macos")]
struct NaxProbeInputs {
    queries: MlxArray,
    keys_and_values: MlxArray,
    bias: MlxArray,
    sink: MlxArray,
    query_positions: MlxArray,
    key_positions: MlxArray,
    scale: MlxArray,
    window: MlxArray,
    monotonic: MlxArray,
}

#[cfg(target_os = "macos")]
fn make_bf16_probe_tensor(
    runtime: &MlxRuntime,
    values: &[f32],
    shape: &[i32],
) -> Result<MlxArray, MlxRuntimeError> {
    let float_tensor = runtime.array_from_f32(values, shape)?;
    Ok(runtime.astype(&float_tensor, MlxDtype::BFloat16)?)
}

#[cfg(target_os = "macos")]
fn build_nax_probe_inputs(runtime: &MlxRuntime) -> Result<NaxProbeInputs, MlxRuntimeError> {
    let positions: Vec<f32> = (0..16).map(|index| index as f32).collect();
    Ok(NaxProbeInputs {
        queries: make_bf16_probe_tensor(runtime, &vec![0.1_f32; 3 * 16 * 128], &[1, 3, 16, 128])?,
        keys_and_values: make_bf16_probe_tensor(
            runtime,
            &vec![0.1_f32; 16 * 128],
            &[1, 1, 16, 128],
        )?,
        bias: make_bf16_probe_tensor(runtime, &vec![0.0_f32; 16 * 3 * 16], &[1, 16, 3, 16])?,
        sink: make_bf16_probe_tensor(runtime, &[0.0_f32; 16 * 3], &[1, 16, 3])?,
        query_positions: runtime.array_from_f32(&positions, &[16])?,
        key_positions: runtime.array_from_f32(&positions, &[16])?,
        scale: runtime.array_from_f32(&[128.0_f32.powf(-0.5)], &[])?,
        window: runtime.array_from_i32(&[0], &[])?,
        monotonic: runtime.array_from_i32(&[1], &[])?,
    })
}

/// Probes `astro_family_inkling2_relative_sink_sdpa_prefill_nax` once on the
/// active Metal GPU so Metal 4 NAX Macs activate tensor-core prefill while
/// pre-M5 Macs fail closed cleanly to the SIMT prefill kernel.
#[cfg(target_os = "macos")]
pub(crate) fn prove_nax_prefill_kernel(runtime: &MlxRuntime) -> Option<MlxMetalKernel> {
    let kernel =
        declare_metal_kernel(&ASTRO_FAMILY_INKLING2_RELATIVE_SINK_SDPA_PREFILL_NAX, &[]).ok()?;
    let probe = build_nax_probe_inputs(runtime).ok()?;
    let outputs = runtime
        .apply_metal_kernel(
            &kernel,
            &[
                &probe.queries,
                &probe.keys_and_values,
                &probe.keys_and_values,
                &probe.bias,
                &probe.sink,
                &probe.query_positions,
                &probe.key_positions,
                &probe.scale,
                &probe.window,
                &probe.monotonic,
            ],
            &[MlxMetalKernelOutput::new(
                vec![1, 16, 3, 128],
                MlxDtype::BFloat16,
            )],
            [SIMD_WIDTH, REQUIRED_GQA_RATIO, 1],
            [SIMD_WIDTH, REQUIRED_GQA_RATIO, 1],
            &[dtype_template_argument("T", MlxDtype::BFloat16)],
        )
        .ok()?;
    let out = outputs.into_iter().next()?;
    let values = runtime
        .astype(&out, MlxDtype::Float32)
        .ok()?
        .to_vec_f32()
        .ok()?;
    values
        .iter()
        .all(|value| value.is_finite())
        .then_some(kernel)
}

#[cfg(target_os = "macos")]
fn with_declared_kernels<R>(
    runtime: &MlxRuntime,
    action: impl FnOnce(&RelativeSinkSdpaKernels) -> Result<Option<R>, MlxRuntimeError>,
) -> Result<Option<R>, MlxRuntimeError> {
    DECLARED_KERNELS.with(|cell| {
        let kernels = cell.get_or_init(|| {
            let prefill_simt =
                declare_metal_kernel(&ASTRO_FAMILY_INKLING2_RELATIVE_SINK_SDPA_PREFILL, &[])
                    .ok()?;
            let decode =
                declare_metal_kernel(&ASTRO_FAMILY_INKLING2_RELATIVE_SINK_SDPA_DECODE, &[]).ok()?;
            let prefill_nax = prove_nax_prefill_kernel(runtime);
            Some(RelativeSinkSdpaKernels {
                prefill_nax,
                prefill_simt,
                decode,
            })
        });
        match kernels.as_ref() {
            Some(kernels) => action(kernels),
            None => Ok(None),
        }
    })
}

#[cfg(target_os = "macos")]
struct ValidatedSdpaGeometry {
    dtype: MlxDtype,
    query_heads: i32,
    query_count: i32,
    kv_heads: i32,
    head_dim: i32,
}

#[cfg(target_os = "macos")]
fn matching_half_precision_dtype(
    attention_queries: &AttentionQueries<'_>,
    attention_view: &AttentionView,
) -> Option<MlxDtype> {
    let dtype = attention_queries.queries.dtype();
    let supported_half = matches!(dtype, MlxDtype::BFloat16 | MlxDtype::Float16);
    let all_match = [
        attention_view.contiguous_keys().dtype(),
        attention_view.contiguous_values().dtype(),
        attention_queries.distance_bias.dtype(),
        attention_queries.sink_logits.dtype(),
    ]
    .into_iter()
    .all(|tensor_dtype| tensor_dtype == dtype);
    (supported_half && all_match).then_some(dtype)
}

#[cfg(target_os = "macos")]
fn validate_sdpa_geometry(
    attention_queries: &AttentionQueries<'_>,
    attention_view: &AttentionView,
) -> Option<ValidatedSdpaGeometry> {
    let dtype = matching_half_precision_dtype(attention_queries, attention_view)?;
    let &[1, query_heads, query_count, head_dim] = attention_queries.queries.shape().as_slice()
    else {
        return None;
    };
    let &[1, kv_heads, key_capacity, key_dim] = attention_view.contiguous_keys().shape().as_slice()
    else {
        return None;
    };
    let &[key_count] = attention_view.key_positions.shape().as_slice() else {
        return None;
    };
    let values_match =
        attention_view.contiguous_values().shape() == attention_view.contiguous_keys().shape();
    let dimensions_valid = head_dim == REQUIRED_HEAD_DIMENSION
        && key_dim == REQUIRED_HEAD_DIMENSION
        && kv_heads > 0
        && query_heads == kv_heads * REQUIRED_GQA_RATIO
        && query_count > 0
        && key_count > 0
        && key_capacity >= key_count
        && values_match;
    dimensions_valid.then_some(ValidatedSdpaGeometry {
        dtype,
        query_heads,
        query_count,
        kv_heads,
        head_dim,
    })
}

/// Runs the fused Metal relative-distance-bias + learnable-sink GQA flash SDPA
/// kernel when shapes and dtypes match the proven Inkling-2 contract, or
/// returns `Ok(None)` so callers fall back transparently to composed MLX.
#[cfg(target_os = "macos")]
pub(super) fn try_attend_relative_sink_sdpa(
    runtime: &MlxRuntime,
    attention_queries: &AttentionQueries<'_>,
    attention_view: &AttentionView,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    let Some(geometry) = validate_sdpa_geometry(attention_queries, attention_view) else {
        return Ok(None);
    };
    with_declared_kernels(runtime, |kernels| {
        launch_relative_sink_sdpa(
            runtime,
            kernels,
            attention_queries,
            attention_view,
            &geometry,
        )
    })
}

#[cfg(target_os = "macos")]
fn launch_relative_sink_sdpa(
    runtime: &MlxRuntime,
    kernels: &RelativeSinkSdpaKernels,
    attention_queries: &AttentionQueries<'_>,
    attention_view: &AttentionView,
    geometry: &ValidatedSdpaGeometry,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    let score_scale = runtime.array_from_f32(&[attention_queries.score_scale], &[])?;
    let visible_window_value = attention_queries.visible_window_tokens.unwrap_or(0);
    let visible_window = runtime.array_from_i32(&[visible_window_value], &[])?;
    let output_spec = [MlxMetalKernelOutput::new(
        vec![
            1,
            geometry.query_count,
            geometry.query_heads,
            geometry.head_dim,
        ],
        geometry.dtype,
    )];

    let common_inputs = [
        attention_queries.queries,
        attention_view.contiguous_keys(),
        attention_view.contiguous_values(),
        attention_queries.distance_bias,
        attention_queries.sink_logits,
        attention_queries.query_positions,
        &attention_view.key_positions,
        &score_scale,
        &visible_window,
    ];

    if geometry.query_count <= DECODE_MAX_QUERY_COUNT {
        let outputs = runtime.apply_metal_kernel(
            &kernels.decode,
            &common_inputs,
            &output_spec,
            [
                SIMD_WIDTH,
                DECODE_SPLIT_K * geometry.kv_heads,
                geometry.query_count,
            ],
            [SIMD_WIDTH, DECODE_SPLIT_K, 1],
            &[
                dtype_template_argument("T", geometry.dtype),
                integer_template_argument("D", geometry.head_dim),
            ],
        )?;
        return Ok(outputs.into_iter().next());
    }

    let is_monotonic_causal = runtime.array_from_i32(
        &[i32::from(attention_queries.visible_window_tokens.is_none())],
        &[],
    )?;
    let mut prefill_inputs = Vec::with_capacity(common_inputs.len() + 1);
    prefill_inputs.extend_from_slice(&common_inputs);
    prefill_inputs.push(&is_monotonic_causal);
    if let Some(nax_kernel) = kernels.prefill_nax.as_ref() {
        let q_tiles = (geometry.query_count + NAX_PREFILL_Q_TILE - 1) / NAX_PREFILL_Q_TILE;
        let outputs = runtime.apply_metal_kernel(
            nax_kernel,
            &prefill_inputs,
            &output_spec,
            [SIMD_WIDTH, REQUIRED_GQA_RATIO * geometry.kv_heads, q_tiles],
            [SIMD_WIDTH, REQUIRED_GQA_RATIO, 1],
            &[dtype_template_argument("T", geometry.dtype)],
        )?;
        return Ok(outputs.into_iter().next());
    }
    let query_groups = (geometry.query_count + PREFILL_QUERIES_PER_TG - 1) / PREFILL_QUERIES_PER_TG;
    let outputs = runtime.apply_metal_kernel(
        &kernels.prefill_simt,
        &prefill_inputs,
        &output_spec,
        [
            SIMD_WIDTH,
            PREFILL_QUERIES_PER_TG * geometry.kv_heads,
            query_groups,
        ],
        [SIMD_WIDTH, PREFILL_QUERIES_PER_TG, 1],
        &[
            dtype_template_argument("T", geometry.dtype),
            integer_template_argument("D", geometry.head_dim),
        ],
    )?;
    Ok(outputs.into_iter().next())
}

#[cfg(not(target_os = "macos"))]
pub(super) fn try_attend_relative_sink_sdpa(
    _runtime: &MlxRuntime,
    _attention_queries: &AttentionQueries<'_>,
    _attention_view: &AttentionView,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    Ok(None)
}

#[cfg(test)]
#[path = "relative_sink_sdpa_kernels_tests.rs"]
pub(crate) mod relative_sink_sdpa_kernels_tests;
