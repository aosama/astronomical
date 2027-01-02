//! First-class Metal kernels for deduplicated grouped multi-row NVFP4 & MXFP8
//! Inkling-2 MoE decode and speculative verify (`T = 1..=32`).
//!
//! Why this exists: MLX `GatherQMM` falls into per-pair vector `fp_gather_qmv`
//! for `T = 1..32` (`B / E < 4`) AND misses MLX's `qmv_fast_k_alignment` on
//! Inkling-2 (`K = 2304 % 512 != 0`, `NI = 1152 % 512 != 0`), causing scalar
//! `qdot_safe` execution, duplicate weight re-reads across routed pairs
//! (`53.5 ms` at `T = 8`, `164.9 ms` at `T = 24`), and ~460 command-buffer
//! splits from `> 50 MiB` bound expert stacks (`7.4–9.8 ms` GPU idle gaps).
//!
//! These four kernels group `(token, slot)` pairs into 1..4-pair expert tiles
//! on the GPU, bind 1-expert offset-0 views to stay below MLX's 50 MiB split
//! cap, fuse `gate_up + softcapped_swiglu` in registers, and eliminate
//! `SortedPairs` double-`argsort` and post-gather reorders.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::expert_page::ExpertPage;
#[cfg(target_os = "macos")]
use super::packed_experts::PackedExperts;
use crate::pack::ExpertRouting;

#[cfg(target_os = "macos")]
mod macos_grouped_fp {
    use std::cell::OnceCell;

    use mlx_bridge::{MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
    use model_primitives::metal_kernel_declaration::declare_metal_kernel;
    use model_primitives::metal_kernel_template as kernel_template;

    use super::{ExpertPage, ExpertRouting, MlxArray, MlxRuntime, MlxRuntimeError, PackedExperts};

    const MAX_GROUPED_TOKENS: i32 = 32;
    const MAX_GROUPED_EXPERTS: i32 = 128;
    const MAX_PAIRS_PER_TILE: i32 = 4;
    const K_LANES: i32 = 8;
    const SIMDGROUPS_PER_TG: i32 = 4;
    const ROWS_PER_TG: i32 = (32 / K_LANES) * SIMDGROUPS_PER_TG;
    const WEIGHTED_SUM_THREADS_X: i32 = 256;

    struct GroupedFpMoeKernels {
        expert_tiles: MlxMetalKernel,
        gate_up_swiglu: MlxMetalKernel,
        down: MlxMetalKernel,
        weighted_sum: MlxMetalKernel,
    }

    thread_local! {
        static GROUPED_MOE_KERNELS: OnceCell<Option<GroupedFpMoeKernels>> =
            const { OnceCell::new() };
    }

    fn declare_grouped_kernels() -> Option<GroupedFpMoeKernels> {
        use crate::metal_kernels as mk;
        Some(GroupedFpMoeKernels {
            expert_tiles: declare_metal_kernel(&mk::ASTRO_FAMILY_INKLING2_MOE_EXPERT_TILES, &[])
                .ok()?,
            gate_up_swiglu: declare_metal_kernel(
                &mk::ASTRO_FAMILY_INKLING2_GROUPED_FP_GATE_UP_SWIGLU,
                &[],
            )
            .ok()?,
            down: declare_metal_kernel(&mk::ASTRO_FAMILY_INKLING2_GROUPED_FP_DOWN, &[]).ok()?,
            weighted_sum: declare_metal_kernel(&mk::ASTRO_FAMILY_INKLING2_MOE_WEIGHTED_SUM, &[])
                .ok()?,
        })
    }

    struct ValidatedProjection<'weights> {
        weight_binding: &'weights MlxArray,
        scales_binding: &'weights MlxArray,
        per_expert_scale: Option<&'weights MlxArray>,
        bits: i32,
        group_size: i32,
        has_global_scale: i32,
        expert_count: i32,
        output_rows: i32,
    }

    fn fp_template_args(
        dtype: MlxDtype,
        projection: &ValidatedProjection<'_>,
    ) -> [mlx_bridge::MlxMetalKernelTemplateArgument; 6] {
        [
            kernel_template::dtype("T", dtype),
            kernel_template::integer("BITS", projection.bits),
            kernel_template::integer("GS", projection.group_size),
            kernel_template::integer("HAS_GLOBAL_SCALE", projection.has_global_scale),
            kernel_template::integer("K_LANES", K_LANES),
            kernel_template::integer("NSG", SIMDGROUPS_PER_TG),
        ]
    }

    fn validate_fp_scale_tensors(
        stack: &runtime_integration::PackedExpertStack<'_>,
        expert_count: i32,
        output_rows: i32,
        k_groups: i32,
        k_words: i32,
        has_global_scale: i32,
    ) -> bool {
        let base_ok = stack.quantized_weights.shape() == [expert_count, output_rows, k_words]
            && stack.scales.shape() == [expert_count, output_rows, k_groups]
            && stack.quantized_weights.dtype() == MlxDtype::UInt32
            && stack.scales.dtype() == MlxDtype::UInt8;
        if !base_ok {
            return false;
        }
        has_global_scale == 0
            || stack.per_expert_scale.is_some_and(|gs| {
                gs.dtype() == MlxDtype::Float32 && gs.shape().first() == Some(&expert_count)
            })
    }

    fn validate_projection(
        packed: &PackedExperts,
        expected_in_width: i32,
    ) -> Option<ValidatedProjection<'_>> {
        let stack = packed.stack();
        let (bits, group_size, has_global_scale) = if stack.per_expert_scale.is_some() {
            (4, 16, 1)
        } else {
            (8, 32, 0)
        };
        let &[expert_count, output_rows, _] = stack.quantized_weights.shape().as_slice() else {
            return None;
        };
        if !(1..=MAX_GROUPED_EXPERTS).contains(&expert_count)
            || expected_in_width <= 0
            || expected_in_width % group_size != 0
        {
            return None;
        }
        let k_groups = expected_in_width / group_size;
        let pack_words_per_group = group_size / (32 / bits);
        if !validate_fp_scale_tensors(
            &stack,
            expert_count,
            output_rows,
            k_groups,
            k_groups * pack_words_per_group,
            has_global_scale,
        ) {
            return None;
        }
        let (weight_binding, scales_binding) = packed
            .one_expert_views()
            .unwrap_or((stack.quantized_weights, stack.scales));
        Some(ValidatedProjection {
            weight_binding,
            scales_binding,
            per_expert_scale: stack.per_expert_scale,
            bits,
            group_size,
            has_global_scale,
            expert_count,
            output_rows,
        })
    }

    struct GroupedLaunchSpec<'a> {
        dtype: MlxDtype,
        token_count: i32,
        hidden_size: i32,
        top_k: i32,
        intermediate_width: i32,
        gate_up: ValidatedProjection<'a>,
        down: ValidatedProjection<'a>,
    }

    fn validate_grouped_inputs<'a>(
        token_rows: &MlxArray,
        table_rows: &MlxArray,
        expert_weights: &MlxArray,
        page: &'a ExpertPage,
    ) -> Option<GroupedLaunchSpec<'a>> {
        let dtype = token_rows.dtype();
        let &[token_count, hidden_size] = token_rows.shape().as_slice() else {
            return None;
        };
        let &[route_tokens, top_k] = table_rows.shape().as_slice() else {
            return None;
        };
        let shapes_ok = matches!(dtype, MlxDtype::BFloat16 | MlxDtype::Float16)
            && (1..=MAX_GROUPED_TOKENS).contains(&token_count)
            && route_tokens == token_count
            && top_k > 0
            && token_count * top_k <= 256
            && table_rows.dtype() == MlxDtype::UInt32
            && expert_weights.dtype() == MlxDtype::Float32
            && expert_weights.shape() == [token_count, top_k];
        if !shapes_ok {
            return None;
        }
        let gate_up = validate_projection(&page.gate_and_up, hidden_size)?;
        if gate_up.output_rows <= 0 || gate_up.output_rows % 2 != 0 {
            return None;
        }
        let intermediate_width = gate_up.output_rows / 2;
        let down = validate_projection(&page.down, intermediate_width)?;
        if down.output_rows != hidden_size || down.expert_count != gate_up.expert_count {
            return None;
        }
        Some(GroupedLaunchSpec {
            dtype,
            token_count,
            hidden_size,
            top_k,
            intermediate_width,
            gate_up,
            down,
        })
    }

    fn launch_expert_tiles(
        runtime: &MlxRuntime,
        kernels: &GroupedFpMoeKernels,
        table_rows: &MlxArray,
        spec: &GroupedLaunchSpec<'_>,
    ) -> Result<(i32, MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
        let total_pairs = spec.token_count * spec.top_k;
        let max_tiles =
            total_pairs.min(spec.gate_up.expert_count + total_pairs / MAX_PAIRS_PER_TILE);
        let expert_count_scalar = runtime.array_from_i32(&[spec.gate_up.expert_count], &[])?;
        let [tile_meta, tile_pairs, active_tiles]: [MlxArray; 3] = runtime
            .apply_metal_kernel(
                &kernels.expert_tiles,
                &[table_rows, &expert_count_scalar],
                &[
                    MlxMetalKernelOutput::new(vec![max_tiles, 2], MlxDtype::UInt32),
                    MlxMetalKernelOutput::new(
                        vec![max_tiles, MAX_PAIRS_PER_TILE],
                        MlxDtype::UInt32,
                    ),
                    MlxMetalKernelOutput::new(vec![1], MlxDtype::UInt32),
                ],
                [MAX_GROUPED_EXPERTS, 1, 1],
                [MAX_GROUPED_EXPERTS, 1, 1],
                &[],
            )?
            .try_into()
            .map_err(|_| {
                crate::network::forward_error("expert tile kernel returned wrong count")
            })?;
        Ok((max_tiles, tile_meta, tile_pairs, active_tiles))
    }

    fn dispatch_grouped_pipeline(
        runtime: &MlxRuntime,
        kernels: &GroupedFpMoeKernels,
        token_rows: &MlxArray,
        table_rows: &MlxArray,
        expert_weights: &MlxArray,
        routing: &ExpertRouting,
        spec: &GroupedLaunchSpec<'_>,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let (max_tiles, tile_meta, tile_pairs, active_tiles) =
            launch_expert_tiles(runtime, kernels, table_rows, spec)?;

        let dummy_scale = runtime.array_from_f32(&[1.0], &[1])?;
        let gate_cap = runtime.array_from_f32(&[routing.gate_softcap], &[])?;
        let up_cap = runtime.array_from_f32(&[routing.up_softcap], &[])?;
        let top_k_scalar = runtime.array_from_i32(&[spec.top_k], &[])?;

        let gu_n_blocks = (spec.intermediate_width + ROWS_PER_TG - 1) / ROWS_PER_TG;
        let activated = runtime
            .apply_metal_kernel(
                &kernels.gate_up_swiglu,
                &[
                    token_rows,
                    spec.gate_up.weight_binding,
                    spec.gate_up.scales_binding,
                    spec.gate_up.per_expert_scale.unwrap_or(&dummy_scale),
                    &tile_meta,
                    &tile_pairs,
                    &active_tiles,
                    &gate_cap,
                    &up_cap,
                    &top_k_scalar,
                ],
                &[MlxMetalKernelOutput::new(
                    vec![spec.token_count, spec.top_k, spec.intermediate_width],
                    spec.dtype,
                )],
                [32 * SIMDGROUPS_PER_TG, gu_n_blocks, max_tiles],
                [32 * SIMDGROUPS_PER_TG, 1, 1],
                &fp_template_args(spec.dtype, &spec.gate_up),
            )?
            .into_iter()
            .next()
            .ok_or_else(|| {
                crate::network::forward_error("grouped gate_up_swiglu kernel returned no output")
            })?;

        let dn_n_blocks = (spec.hidden_size + ROWS_PER_TG - 1) / ROWS_PER_TG;
        let expert_outputs = runtime
            .apply_metal_kernel(
                &kernels.down,
                &[
                    &activated,
                    spec.down.weight_binding,
                    spec.down.scales_binding,
                    spec.down.per_expert_scale.unwrap_or(&dummy_scale),
                    &tile_meta,
                    &tile_pairs,
                    &active_tiles,
                ],
                &[MlxMetalKernelOutput::new(
                    vec![spec.token_count, spec.top_k, spec.hidden_size],
                    spec.dtype,
                )],
                [32 * SIMDGROUPS_PER_TG, dn_n_blocks, max_tiles],
                [32 * SIMDGROUPS_PER_TG, 1, 1],
                &fp_template_args(spec.dtype, &spec.down),
            )?
            .into_iter()
            .next()
            .ok_or_else(|| {
                crate::network::forward_error("grouped down kernel returned no output")
            })?;

        let sum_grid_x = ((spec.hidden_size + WEIGHTED_SUM_THREADS_X - 1) / WEIGHTED_SUM_THREADS_X)
            * WEIGHTED_SUM_THREADS_X;
        let sum_outputs = runtime.apply_metal_kernel(
            &kernels.weighted_sum,
            &[&expert_outputs, expert_weights],
            &[MlxMetalKernelOutput::new(
                vec![1, spec.token_count, spec.hidden_size],
                spec.dtype,
            )],
            [sum_grid_x, spec.token_count, 1],
            [WEIGHTED_SUM_THREADS_X, 1, 1],
            &[kernel_template::dtype("T", spec.dtype)],
        )?;
        Ok(sum_outputs.into_iter().next())
    }

    pub(super) fn run(
        runtime: &MlxRuntime,
        token_rows: &MlxArray,
        table_rows: &MlxArray,
        expert_weights: &MlxArray,
        page: &ExpertPage,
        routing: &ExpertRouting,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some(spec) = validate_grouped_inputs(token_rows, table_rows, expert_weights, page)
        else {
            return Ok(None);
        };
        GROUPED_MOE_KERNELS.with(|cell| {
            let Some(kernels) = cell.get_or_init(declare_grouped_kernels).as_ref() else {
                return Ok(None);
            };
            dispatch_grouped_pipeline(
                runtime,
                kernels,
                token_rows,
                table_rows,
                expert_weights,
                routing,
                &spec,
            )
        })
    }
}

/// Runs the full deduplicated grouped NVFP4/MXFP8 MoE forward for `T = 1..=32`:
/// expert bucketizing -> fused `gate_up + softcapped_swiglu` -> `down` ->
/// float32-accumulated weighted sum `[1, T, hidden]`.
///
/// Returns `Ok(None)` when shape, dtype, or expert count falls outside the
/// proven grouped contract so callers fall back transparently to MLX `GatherQMM`.
#[cfg(target_os = "macos")]
pub(super) fn try_grouped_fp_routed_expert_mixture(
    runtime: &MlxRuntime,
    token_rows: &MlxArray,
    table_rows: &MlxArray,
    expert_weights: &MlxArray,
    page: &ExpertPage,
    routing: &ExpertRouting,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    macos_grouped_fp::run(
        runtime,
        token_rows,
        table_rows,
        expert_weights,
        page,
        routing,
    )
}

#[cfg(not(target_os = "macos"))]
pub(super) fn try_grouped_fp_routed_expert_mixture(
    _runtime: &MlxRuntime,
    _token_rows: &MlxArray,
    _table_rows: &MlxArray,
    _expert_weights: &MlxArray,
    _page: &ExpertPage,
    _routing: &ExpertRouting,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    Ok(None)
}

#[cfg(test)]
#[path = "grouped_fp_moe_kernels_tests.rs"]
pub(crate) mod grouped_fp_moe_kernels_tests;
