//! Matrix-unit (`matmul2d`) prefix/tail partials launch and straddling-tree
//! stitching helpers for [`QuantizedKvAttentionKernels`] (issue #3176).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernelOutput};
use model_primitives::metal_kernel_template::{
    dtype as dtype_template_argument, integer as integer_template_argument,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen3_5_core::model_math::gated_delta_tree::UploadedTreeRowChains;
use crate::qwen3_5_core::model_math::quantized_kv_attention::{
    AttentionGeometry, QuantizedKvAttentionInputs, QuantizedKvAttentionKernels,
    QuantizedKvMergeInputs, quantized_kv_error, validate_attention_geometry,
};

struct PreparedTreePartials {
    geom: AttentionGeometry,
    kernel_dtype: MlxDtype,
    packed_queries: MlxArray,
    prefix_chunks: i32,
    tail_chunks: i32,
    context_len_arr: MlxArray,
    scale_arr: MlxArray,
    prefix_count_arr: MlxArray,
}

impl QuantizedKvAttentionKernels {
    pub(in crate::qwen3_5_core::model_math) fn attend_tree_with_chunk_width(
        &self,
        runtime: &MlxRuntime,
        inputs: &QuantizedKvAttentionInputs<'_>,
        row_chains: &UploadedTreeRowChains,
        chunk_width: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let prepared = self.prepare_tree_partials(runtime, inputs, row_chains, chunk_width)?;
        let prefix_partials = if prepared.prefix_chunks > 0 {
            Some(self.launch_prefix_partials(runtime, &prepared, inputs, chunk_width)?)
        } else {
            None
        };
        let tail_partials = if prepared.tail_chunks > 0 {
            Some(self.launch_tail_partials(runtime, &prepared, inputs, row_chains, chunk_width)?)
        } else {
            None
        };
        let [prefix_out, prefix_m, prefix_l] = prefix_partials
            .as_ref()
            .or(tail_partials.as_ref())
            .ok_or_else(|| quantized_kv_error("attention had zero chunks"))?;
        let [tail_out, tail_m, tail_l] = tail_partials
            .as_ref()
            .or(prefix_partials.as_ref())
            .ok_or_else(|| quantized_kv_error("attention had zero chunks"))?;
        self.merge_partials(
            runtime,
            &QuantizedKvMergeInputs {
                prefix_out,
                prefix_m,
                prefix_l,
                tail_out,
                tail_m,
                tail_l,
                context_length_input: &prepared.context_len_arr,
                chain_lengths: row_chains.chain_lengths(),
                prefix_chunk_count_input: &prepared.prefix_count_arr,
                kv_heads: prepared.geom.kv_heads,
                gqa_ratio: prepared.geom.gqa_ratio,
                query_count: prepared.geom.query_count,
                head_dim: prepared.geom.head_dim,
                chunk_width,
                output_dtype: inputs.queries.dtype(),
                inverse_hadamard: inputs.kv_format.uses_hadamard_rotation(),
            },
        )
    }

    fn prepare_tree_partials(
        &self,
        runtime: &MlxRuntime,
        inputs: &QuantizedKvAttentionInputs<'_>,
        row_chains: &UploadedTreeRowChains,
        chunk_width: i32,
    ) -> Result<PreparedTreePartials, MlxRuntimeError> {
        let geom = validate_attention_geometry(inputs)?;
        let max_slots = validate_tree_capacity(&geom, inputs.context_length, row_chains)?;
        let prepared_queries =
            self.maybe_rotate_queries(runtime, inputs.queries, inputs.kv_format)?;
        let (kernel_dtype, cast_queries) = cast_queries_for_matrix_unit(runtime, prepared_queries)?;
        let packed_queries = pack_queries_by_kv_head(runtime, &cast_queries, &geom)?;
        let total_chunks = ((max_slots + chunk_width - 1) / chunk_width).max(1);
        let prefix_chunks = (inputs.context_length / chunk_width).max(0);
        let tail_chunks = (total_chunks - prefix_chunks).max(0);
        Ok(PreparedTreePartials {
            geom,
            kernel_dtype,
            packed_queries,
            prefix_chunks,
            tail_chunks,
            context_len_arr: runtime.array_from_i32(&[inputs.context_length], &[1])?,
            scale_arr: runtime.array_from_f32(&[inputs.scale], &[1])?,
            prefix_count_arr: runtime.array_from_i32(&[prefix_chunks], &[1])?,
        })
    }

    fn launch_prefix_partials(
        &self,
        runtime: &MlxRuntime,
        prepared: &PreparedTreePartials,
        inputs: &QuantizedKvAttentionInputs<'_>,
        chunk_width: i32,
    ) -> Result<[MlxArray; 3], MlxRuntimeError> {
        let geom = &prepared.geom;
        let vector_count = geom.query_count * geom.gqa_ratio;
        let total_row_tiles = (vector_count + 15) / 16;
        let row_tiles = choose_prefix_row_tiles(total_row_tiles);
        let tile_groups = (total_row_tiles + row_tiles - 1) / row_tiles;
        let threads_per_tg = row_tiles * 64;
        let specs = partial_output_specs(
            geom.kv_heads,
            prepared.prefix_chunks,
            vector_count,
            geom.head_dim,
        );
        let outputs = runtime.apply_metal_kernel(
            self.prefix_attention_partials_kernel(),
            &[
                &prepared.packed_queries,
                inputs.key_slab,
                inputs.value_slab,
                &prepared.scale_arr,
                &prepared.prefix_count_arr,
            ],
            &specs,
            [
                geom.kv_heads * threads_per_tg,
                prepared.prefix_chunks,
                tile_groups,
            ],
            [threads_per_tg, 1, 1],
            &[
                dtype_template_argument("T", prepared.kernel_dtype),
                integer_template_argument("D", geom.head_dim),
                integer_template_argument("KV_FORMAT", inputs.kv_format.metal_format_id()),
                integer_template_argument("ROW_TILES", row_tiles),
                integer_template_argument("CHUNK_KEYS", chunk_width),
            ],
        )?;
        outputs
            .try_into()
            .map_err(|_| quantized_kv_error("expected 3 outputs from quantized prefix partials"))
    }

    fn launch_tail_partials(
        &self,
        runtime: &MlxRuntime,
        prepared: &PreparedTreePartials,
        inputs: &QuantizedKvAttentionInputs<'_>,
        row_chains: &UploadedTreeRowChains,
        chunk_width: i32,
    ) -> Result<[MlxArray; 3], MlxRuntimeError> {
        let geom = &prepared.geom;
        let vector_count = geom.query_count * geom.gqa_ratio;
        let start_chunk_arr = runtime.array_from_i32(&[prepared.prefix_chunks], &[1])?;
        let specs = partial_output_specs(
            geom.kv_heads,
            prepared.tail_chunks,
            vector_count,
            geom.head_dim,
        );
        let outputs = runtime.apply_metal_kernel(
            self.tree_attention_partials_kernel(),
            &[
                &prepared.packed_queries,
                inputs.key_slab,
                inputs.value_slab,
                row_chains.chain_lengths(),
                row_chains.row_chains(),
                &prepared.context_len_arr,
                &prepared.scale_arr,
                &start_chunk_arr,
            ],
            &specs,
            [geom.kv_heads * 64, prepared.tail_chunks, geom.query_count],
            [64, 1, 1],
            &[
                dtype_template_argument("T", prepared.kernel_dtype),
                integer_template_argument("QUERY_GROUP", geom.gqa_ratio),
                integer_template_argument("D", geom.head_dim),
                integer_template_argument("KV_FORMAT", inputs.kv_format.metal_format_id()),
                integer_template_argument("CHUNK_KEYS", chunk_width),
            ],
        )?;
        outputs
            .try_into()
            .map_err(|_| quantized_kv_error("expected 3 outputs from quantized tail partials"))
    }

    pub(in crate::qwen3_5_core::model_math) fn stitch_straddling_tree(
        &self,
        runtime: &MlxRuntime,
        inputs: &QuantizedKvAttentionInputs<'_>,
        row_chains: &UploadedTreeRowChains,
        widths: &[i32],
    ) -> Result<MlxArray, MlxRuntimeError> {
        let mut distinct_widths: Vec<i32> = widths.to_vec();
        distinct_widths.sort_unstable();
        distinct_widths.dedup();
        let mut outputs_by_width = Vec::with_capacity(distinct_widths.len());
        for width in distinct_widths {
            let output = self.attend_tree_with_chunk_width(runtime, inputs, row_chains, width)?;
            outputs_by_width.push((width, output));
        }
        let query_heads = inputs.queries.shape()[1];
        let head_dim = inputs.queries.shape()[3];
        let mut slices = Vec::with_capacity(widths.len());
        for (row_index, &width) in widths.iter().enumerate() {
            let source = outputs_by_width
                .iter()
                .find(|(candidate_width, _)| *candidate_width == width)
                .map(|(_, array)| array)
                .ok_or_else(|| quantized_kv_error("missing straddling width output"))?;
            let row = row_index as i32;
            slices.push(runtime.slice(
                source,
                &[0, 0, row, 0],
                &[1, query_heads, row + 1, head_dim],
                &[1, 1, 1, 1],
            )?);
        }
        let refs: Vec<&MlxArray> = slices.iter().collect();
        Ok(runtime.concatenate_axis(&refs, 2)?)
    }
}

fn pack_queries_by_kv_head(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    geom: &AttentionGeometry,
) -> Result<MlxArray, MlxRuntimeError> {
    let vector_count = geom.query_count * geom.gqa_ratio;
    if geom.query_count == 1 {
        return Ok(runtime.reshape(queries, &[geom.kv_heads, vector_count, geom.head_dim])?);
    }
    let grouped = runtime.reshape(
        queries,
        &[
            geom.kv_heads,
            geom.gqa_ratio,
            geom.query_count,
            geom.head_dim,
        ],
    )?;
    let transposed = runtime.transpose_axes(&grouped, &[0, 2, 1, 3])?;
    Ok(runtime.reshape(&transposed, &[geom.kv_heads, vector_count, geom.head_dim])?)
}

fn partial_output_specs(
    kv_heads: i32,
    chunk_count: i32,
    vector_count: i32,
    head_dim: i32,
) -> [MlxMetalKernelOutput; 3] {
    [
        MlxMetalKernelOutput::new(
            vec![kv_heads, chunk_count, vector_count, head_dim],
            MlxDtype::Float32,
        ),
        MlxMetalKernelOutput::new(vec![kv_heads, chunk_count, vector_count], MlxDtype::Float32),
        MlxMetalKernelOutput::new(vec![kv_heads, chunk_count, vector_count], MlxDtype::Float32),
    ]
}

fn choose_prefix_row_tiles(total_row_tiles: i32) -> i32 {
    match total_row_tiles {
        0 | 1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 | 6 => 6,
        _ => 8,
    }
}

fn validate_tree_capacity(
    geom: &AttentionGeometry,
    context_length: i32,
    row_chains: &UploadedTreeRowChains,
) -> Result<i32, MlxRuntimeError> {
    if geom.gqa_ratio > 16 {
        return Err(quantized_kv_error(
            "quantized matrix-unit tree attention supports GQA ratios up to 16",
        ));
    }
    let max_chain_len = row_chains
        .host_chain_lengths()
        .iter()
        .copied()
        .max()
        .unwrap_or(0);
    let max_slots = context_length + max_chain_len;
    if row_chains.row_count() != geom.query_count
        || context_length + geom.query_count > geom.slab_capacity
        || max_slots > geom.slab_capacity
    {
        return Err(quantized_kv_error(
            "quantized tree attention context + rows exceeds slab capacity",
        ));
    }
    Ok(max_slots)
}

fn cast_queries_for_matrix_unit(
    runtime: &MlxRuntime,
    queries: MlxArray,
) -> Result<(MlxDtype, MlxArray), MlxRuntimeError> {
    let kernel_dtype = match queries.dtype() {
        MlxDtype::BFloat16 => MlxDtype::BFloat16,
        MlxDtype::Float16 | MlxDtype::Float32 => MlxDtype::Float16,
        _ => MlxDtype::BFloat16,
    };
    let cast = if queries.dtype() == kernel_dtype {
        queries
    } else {
        runtime.astype(&queries, kernel_dtype)?
    };
    Ok((kernel_dtype, cast))
}
