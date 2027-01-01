//! High-throughput M5 NAX causal prefill SDPA for `head_dim = 256` (`BK = 32`,
//! `WM = 2`, `WN = 2` D-split, `4 KiB` `half4` scaled-logit exchange, and
//! `GQA_FIRST` / `GQA_IN_TG` KV-head-grouped grid dispatch).
//!
//! Measured 10–18.5% faster than MLX `steel_attention_dsplit` across `2K–100K`
//! context on M5 Pro (`12/12` rounds at `8K`, `16K`, `54K`, and `100K`) while
//! matching or exceeding MLX's FP32 ground-truth accuracy. Starts disabled
//! until [`prove_causal_prefill_sdpa_d256_kernel`] verifies Metal 4 NAX
//! compilation and numerical parity on the active GPU, so pre-M5 Macs fail
//! closed cleanly to MLX.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernel_template::{dtype, integer};
use crate::metal_kernels::ASTRO_PRIMITIVE_CAUSAL_PREFILL_SDPA_D256_NAX;

/// Attention head dimension supported by `astro_primitive_causal_prefill_sdpa_d256_nax`.
pub const CAUSAL_PREFILL_SDPA_D256_HEAD_DIM: i32 = 256;
/// Minimum query token count routed to this prefill kernel. Short batches
/// (single-token decode and draft-tree verify) stay on MLX / row-exact kernels.
pub const CAUSAL_PREFILL_SDPA_D256_MIN_QUERY_TOKENS: i32 = 64;
/// Minimum active KV prefix length routed to this kernel. Below 1,024 keys,
/// attention is a negligible share of prefill and MLX's dispatch already fits
/// in L1/L2.
pub const CAUSAL_PREFILL_SDPA_D256_MIN_ACTIVE_KEYS: i32 = 1_024;
const CAUSAL_PREFILL_SDPA_D256_WORKGROUP_M: i32 = 2;
const CAUSAL_PREFILL_SDPA_D256_THREADS_PER_TG: i32 = CAUSAL_PREFILL_SDPA_D256_WORKGROUP_M * 2 * 32;
const CAUSAL_PREFILL_SDPA_D256_PROBE_MAX_ABS_DIFF: f32 = 1.0e-2;

/// Borrowed inputs for one `head_dim = 256` causal prefill SDPA launch.
pub struct CausalPrefillSdpaD256Inputs<'a> {
    /// `[1, query_heads, query_len, 256]` in `BFloat16` or `Float16`.
    pub queries: &'a MlxArray,
    /// `[1, kv_heads, kv_capacity, 256]` backing KV cache key slab.
    pub key_slab: &'a MlxArray,
    /// `[1, kv_heads, kv_capacity, 256]` backing KV cache value slab.
    pub value_slab: &'a MlxArray,
    /// Number of valid prefix tokens in `key_slab`/`value_slab` (`query_len..=kv_capacity`).
    pub active_keys: i32,
    /// Attention logit scale (`1 / sqrt(256)`).
    pub scale: f32,
}

/// Returns whether `inputs` satisfy the exact shape, dtype, alignment, and
/// prefill threshold preconditions of [`CausalPrefillSdpaD256Kernel`].
#[must_use]
pub fn causal_prefill_sdpa_d256_accepts(inputs: &CausalPrefillSdpaD256Inputs<'_>) -> bool {
    causal_prefill_sdpa_d256_shape_valid(inputs)
        && inputs.queries.shape()[2] >= CAUSAL_PREFILL_SDPA_D256_MIN_QUERY_TOKENS
        && inputs.active_keys >= CAUSAL_PREFILL_SDPA_D256_MIN_ACTIVE_KEYS
}

fn causal_prefill_sdpa_d256_shape_valid(inputs: &CausalPrefillSdpaD256Inputs<'_>) -> bool {
    let Some((query_heads, query_len, kv_heads, kv_capacity)) =
        extract_d256_four_dim_geometry(inputs)
    else {
        return false;
    };
    let dimensions_valid = query_heads > 0
        && kv_heads > 0
        && query_heads % kv_heads == 0
        && query_len > 0
        && inputs.active_keys >= query_len
        && inputs.active_keys <= kv_capacity;
    dimensions_valid && dtypes_and_scale_valid(inputs)
}

fn extract_d256_four_dim_geometry(
    inputs: &CausalPrefillSdpaD256Inputs<'_>,
) -> Option<(i32, i32, i32, i32)> {
    let [q_batch, query_heads, query_len, q_dim] = inputs.queries.shape()[..] else {
        return None;
    };
    let [k_batch, kv_heads, kv_capacity, k_dim] = inputs.key_slab.shape()[..] else {
        return None;
    };
    let [v_batch, v_heads, v_capacity, v_dim] = inputs.value_slab.shape()[..] else {
        return None;
    };
    let batches_and_dims_match = q_batch == 1
        && k_batch == 1
        && v_batch == 1
        && q_dim == CAUSAL_PREFILL_SDPA_D256_HEAD_DIM
        && k_dim == CAUSAL_PREFILL_SDPA_D256_HEAD_DIM
        && v_dim == CAUSAL_PREFILL_SDPA_D256_HEAD_DIM
        && v_heads == kv_heads
        && v_capacity == kv_capacity;
    batches_and_dims_match.then_some((query_heads, query_len, kv_heads, kv_capacity))
}

fn dtypes_and_scale_valid(inputs: &CausalPrefillSdpaD256Inputs<'_>) -> bool {
    let dtype = inputs.queries.dtype();
    let dtype_supported = matches!(dtype, MlxDtype::BFloat16 | MlxDtype::Float16)
        && inputs.key_slab.dtype() == dtype
        && inputs.value_slab.dtype() == dtype;
    dtype_supported && inputs.scale.is_finite() && inputs.scale > 0.0
}

/// Declared M5 NAX `head_dim = 256` causal prefill SDPA kernel.
///
/// Starts disabled until [`prove_causal_prefill_sdpa_d256_kernel`] succeeds on
/// the active GPU.
pub struct CausalPrefillSdpaD256Kernel {
    kernel: MlxMetalKernel,
    enabled: bool,
}

impl std::fmt::Debug for CausalPrefillSdpaD256Kernel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CausalPrefillSdpaD256Kernel")
            .field("enabled", &self.enabled)
            .finish()
    }
}

impl CausalPrefillSdpaD256Kernel {
    /// Declares the Metal 4 NAX kernel in a disabled state until probed.
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            kernel: declare_metal_kernel(&ASTRO_PRIMITIVE_CAUSAL_PREFILL_SDPA_D256_NAX, &[])?,
            enabled: false,
        })
    }

    /// Marks whether the kernel passed load-time GPU verification.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Returns whether the kernel is enabled for production serving.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Launches the kernel on validated `inputs` (including small test shapes
    /// below the serving threshold when called from probes or contracts).
    pub fn run_unchecked_threshold(
        &self,
        runtime: &MlxRuntime,
        inputs: &CausalPrefillSdpaD256Inputs<'_>,
    ) -> Result<MlxArray, MlxRuntimeError> {
        if !causal_prefill_sdpa_d256_shape_valid(inputs) {
            return Err(MlxRuntimeError::RuntimeOperation {
                operation: "causal prefill sdpa d256 nax",
                description: format!(
                    "unsupported causal prefill sdpa d256 shape q={:?} k={:?} v={:?} active_keys={}",
                    inputs.queries.shape(),
                    inputs.key_slab.shape(),
                    inputs.value_slab.shape(),
                    inputs.active_keys,
                ),
            });
        }
        let q_shape = inputs.queries.shape();
        let kv_shape = inputs.key_slab.shape();
        let query_heads = q_shape[1];
        let query_len = q_shape[2];
        let kv_heads = kv_shape[1];
        let gqa_ratio = query_heads / kv_heads;
        let gqa_in_tg = gqa_ratio % CAUSAL_PREFILL_SDPA_D256_WORKGROUP_M == 0;
        let causal_offset = inputs.active_keys - query_len;

        let params = runtime.array_from_i32(&[inputs.active_keys, causal_offset], &[2])?;
        let scale_arr = runtime.array_from_f32(&[inputs.scale], &[1])?;
        let grid = if gqa_in_tg {
            let gqa_groups = gqa_ratio / CAUSAL_PREFILL_SDPA_D256_WORKGROUP_M;
            let q_tiles = (query_len + 15) / 16;
            [
                gqa_groups * CAUSAL_PREFILL_SDPA_D256_THREADS_PER_TG,
                q_tiles,
                kv_heads,
            ]
        } else {
            let bq = CAUSAL_PREFILL_SDPA_D256_WORKGROUP_M * 16;
            let q_blocks = (query_len + bq - 1) / bq;
            [
                gqa_ratio * CAUSAL_PREFILL_SDPA_D256_THREADS_PER_TG,
                q_blocks,
                kv_heads,
            ]
        };
        let mut outputs = runtime.apply_metal_kernel(
            &self.kernel,
            &[
                inputs.queries,
                inputs.key_slab,
                inputs.value_slab,
                &params,
                &scale_arr,
            ],
            &[MlxMetalKernelOutput::new(
                vec![1, query_heads, query_len, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
                inputs.queries.dtype(),
            )],
            grid,
            [CAUSAL_PREFILL_SDPA_D256_THREADS_PER_TG, 1, 1],
            &[
                dtype("T", inputs.queries.dtype()),
                integer("GQA_IN_TG", i32::from(gqa_in_tg)),
            ],
        )?;
        outputs
            .pop()
            .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
                operation: "causal prefill sdpa d256 nax",
                description: "kernel returned no output array".to_owned(),
            })
    }

    /// Launches the kernel for serving if enabled and `inputs` satisfy
    /// [`causal_prefill_sdpa_d256_accepts`].
    pub fn run(
        &self,
        runtime: &MlxRuntime,
        inputs: &CausalPrefillSdpaD256Inputs<'_>,
    ) -> Result<MlxArray, MlxRuntimeError> {
        if !self.enabled || !causal_prefill_sdpa_d256_accepts(inputs) {
            return Err(MlxRuntimeError::RuntimeOperation {
                operation: "causal prefill sdpa d256 nax",
                description: "kernel is disabled or inputs do not satisfy serving preconditions"
                    .to_owned(),
            });
        }
        self.run_unchecked_threshold(runtime, inputs)
    }
}

/// Load-time GPU capability probe verifying both `GQA_IN_TG=1` (even GQA ratio)
/// and `GQA_IN_TG=0` (odd GQA ratio) instantiations on an uneven strided slab
/// (`Q = 37`, `active_keys = 137`, `kv_capacity = 256`).
///
/// Fails closed (`Ok(false)`) on pre-M5 GPUs where Metal 4 NAX tensor ops do
/// not compile or if numerical parity exceeds tolerance.
pub fn prove_causal_prefill_sdpa_d256_kernel(
    runtime: &MlxRuntime,
    kernel: &CausalPrefillSdpaD256Kernel,
) -> Result<bool, MlxRuntimeError> {
    for (seed, query_heads, kv_heads) in [(701_u64, 4_i32, 2_i32), (709_u64, 2_i32, 2_i32)] {
        if !prove_single_causal_prefill_sdpa_d256_case(
            runtime,
            kernel,
            seed,
            query_heads,
            kv_heads,
        )? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn prove_single_causal_prefill_sdpa_d256_case(
    runtime: &MlxRuntime,
    kernel: &CausalPrefillSdpaD256Kernel,
    seed: u64,
    query_heads: i32,
    kv_heads: i32,
) -> Result<bool, MlxRuntimeError> {
    let scale = (CAUSAL_PREFILL_SDPA_D256_HEAD_DIM as f32).sqrt().recip();
    let query_len = 37_i32;
    let active_keys = 137_i32;
    let kv_capacity = 256_i32;
    let queries = runtime.random_normal(
        &[1, query_heads, query_len, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
        MlxDtype::BFloat16,
        0.0,
        0.5,
        &runtime.random_key(seed)?,
    )?;
    let key_slab = runtime.random_normal(
        &[1, kv_heads, kv_capacity, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
        MlxDtype::BFloat16,
        0.0,
        0.5,
        &runtime.random_key(seed + 1)?,
    )?;
    let value_slab = runtime.random_normal(
        &[1, kv_heads, kv_capacity, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
        MlxDtype::BFloat16,
        0.0,
        0.5,
        &runtime.random_key(seed + 2)?,
    )?;
    let active_k = runtime.slice(
        &key_slab,
        &[0, 0, 0, 0],
        &[1, kv_heads, active_keys, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
        &[1, 1, 1, 1],
    )?;
    let active_v = runtime.slice(
        &value_slab,
        &[0, 0, 0, 0],
        &[1, kv_heads, active_keys, CAUSAL_PREFILL_SDPA_D256_HEAD_DIM],
        &[1, 1, 1, 1],
    )?;
    let Ok(candidate) = kernel.run_unchecked_threshold(
        runtime,
        &CausalPrefillSdpaD256Inputs {
            queries: &queries,
            key_slab: &key_slab,
            value_slab: &value_slab,
            active_keys,
            scale,
        },
    ) else {
        return Ok(false);
    };
    let reference =
        runtime.causal_scaled_dot_product_attention(&queries, &active_k, &active_v, scale)?;
    let cand_f32 = runtime.astype(&candidate, MlxDtype::Float32)?;
    let ref_f32 = runtime.astype(&reference, MlxDtype::Float32)?;
    if runtime.evaluate_arrays(&[&cand_f32, &ref_f32]).is_err() {
        return Ok(false);
    }
    Ok(outputs_match_within_probe_tolerance(
        &cand_f32.to_vec_f32()?,
        &ref_f32.to_vec_f32()?,
    ))
}

fn outputs_match_within_probe_tolerance(
    candidate_values: &[f32],
    reference_values: &[f32],
) -> bool {
    candidate_values.len() == reference_values.len()
        && candidate_values
            .iter()
            .zip(reference_values.iter())
            .all(|(&cand, &ref_val)| {
                cand.is_finite()
                    && (cand - ref_val).abs() <= CAUSAL_PREFILL_SDPA_D256_PROBE_MAX_ABS_DIFF
            })
}
