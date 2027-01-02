//! Runs the experts a chunk routed to and sums them per token.
//!
//! Every chosen expert of every token runs in two gathers (gate-and-up,
//! then down). One gather per token and expert would build millions of
//! graph nodes for a prompt chunk.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError, gather_packed_expert_matmul};

use super::expert_store::ExpertStore;
use super::router::Router;
use crate::network::array_ops::{softcap, stride_last_axis};
use crate::network::precision::{narrowed, widened};
use crate::pack::ExpertRouting;

/// The experts of one layer as a chunk reaches them.
pub(crate) struct LayerExperts<'forward> {
    pub(crate) layer: usize,
    pub(crate) router: &'forward Router,
    pub(crate) store: &'forward dyn ExpertStore,
    pub(crate) routing: &'forward ExpertRouting,
}

/// `expert_input` is `[1, tokens, hidden]`; so is the mixture, in the same
/// type.
pub(crate) fn routed_expert_mixture(
    runtime: &MlxRuntime,
    expert_input: &MlxArray,
    experts: &LayerExperts<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    let token_count = expert_input.shape()[1];
    let hidden_size = expert_input.shape()[2];
    let token_rows = runtime.reshape(expert_input, &[token_count, hidden_size])?;
    let route = experts
        .router
        .route(runtime, &token_rows, experts.routing)?;
    let located = experts
        .store
        .locate(runtime, experts.layer, &route.expert_indices)?;
    routed_expert_mixture_from_located(
        runtime,
        &token_rows,
        &route,
        &located,
        experts.routing,
        expert_input.dtype(),
    )
}

fn routed_expert_mixture_from_located(
    runtime: &MlxRuntime,
    token_rows: &MlxArray,
    route: &super::router::ExpertRoute,
    located: &super::expert_store::LocatedExperts,
    routing: &ExpertRouting,
    output_dtype: mlx_bridge::MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    if let Some(fused) = super::grouped_fp_moe_kernels::try_grouped_fp_routed_expert_mixture(
        runtime,
        token_rows,
        &located.table_rows,
        &route.expert_weights,
        &located.page,
        routing,
    )? {
        return Ok(fused);
    }
    let token_count = token_rows.shape()[0];
    let hidden_size = token_rows.shape()[1];
    let expert_outputs = chosen_expert_outputs(
        runtime,
        token_rows,
        located,
        route.expert_indices.shape()[1],
        routing,
    )?;
    let weighted_outputs = runtime.multiply(
        &widened(runtime, &expert_outputs)?,
        &runtime.expand_dims(&route.expert_weights, -1)?,
    )?;
    let mixture = runtime.sum_axis(&weighted_outputs, -2, false)?;
    let mixture = narrowed(runtime, &mixture, output_dtype)?;
    Ok(runtime.reshape(&mixture, &[1, token_count, hidden_size])?)
}

/// Runs every chosen expert of every token; `[tokens, experts_per_token,
/// hidden]`.
///
/// The (token, expert) pairs are sorted by table row before the gathers, so
/// MLX runs each expert's tokens as one product, and put back after.
fn chosen_expert_outputs(
    runtime: &MlxRuntime,
    token_rows: &MlxArray,
    located: &super::expert_store::LocatedExperts,
    experts_per_token: i32,
    routing: &ExpertRouting,
) -> Result<MlxArray, MlxRuntimeError> {
    let token_count = located.table_rows.shape()[0];
    // For single-token decode (`T == 1`), all `top_k = 8` chosen experts are
    // distinct, so sorting adds two `argsort_axis` passes and reorder copies
    // with zero L2/SLC locality benefit (`-24%` GatherQMM time in profiler).
    // For `T >= 2` (multi-row DFlash2 verify and prefill), sorting groups
    // duplicate experts across tokens and saves ~7.7 ms at `T = 7`.
    if token_count == 1 {
        unsorted_single_token_expert_outputs(
            runtime,
            token_rows,
            located,
            experts_per_token,
            routing,
        )
    } else {
        sorted_batch_expert_outputs(
            runtime,
            token_rows,
            located,
            token_count,
            experts_per_token,
            routing,
        )
    }
}

fn unsorted_single_token_expert_outputs(
    runtime: &MlxRuntime,
    token_rows: &MlxArray,
    located: &super::expert_store::LocatedExperts,
    experts_per_token: i32,
    routing: &ExpertRouting,
) -> Result<MlxArray, MlxRuntimeError> {
    let hidden_size = token_rows.shape()[1];
    let unsorted_tokens = runtime.reshape(token_rows, &[1, 1, 1, hidden_size])?;
    let gate_and_up = gather_packed_expert_matmul(
        runtime,
        &unsorted_tokens,
        located.page.gate_and_up.stack(),
        &located.table_rows,
        false,
    )?;
    let gate_and_up_3d = runtime.reshape(&gate_and_up, &[experts_per_token, 1, -1])?;
    let activated = softcapped_swiglu(runtime, &gate_and_up_3d, routing)?;
    let activated_4d = runtime.reshape(&activated, &[1, experts_per_token, 1, -1])?;
    let outputs_4d = gather_packed_expert_matmul(
        runtime,
        &activated_4d,
        located.page.down.stack(),
        &located.table_rows,
        false,
    )?;
    Ok(runtime.reshape(&outputs_4d, &[1, experts_per_token, hidden_size])?)
}

fn sorted_batch_expert_outputs(
    runtime: &MlxRuntime,
    token_rows: &MlxArray,
    located: &super::expert_store::LocatedExperts,
    token_count: i32,
    experts_per_token: i32,
    routing: &ExpertRouting,
) -> Result<MlxArray, MlxRuntimeError> {
    let pair_count = token_count * experts_per_token;
    let sorted_pairs = SortedPairs::plan(runtime, token_rows, &located.table_rows)?;
    let gate_and_up = gather_packed_expert_matmul(
        runtime,
        &sorted_pairs.token_rows,
        located.page.gate_and_up.stack(),
        &sorted_pairs.table_rows,
        true,
    )?;
    let activated = softcapped_swiglu(runtime, &gate_and_up, routing)?;
    let sorted_outputs = gather_packed_expert_matmul(
        runtime,
        &activated,
        located.page.down.stack(),
        &sorted_pairs.table_rows,
        true,
    )?;
    let hidden_size = sorted_outputs.shape()[2];
    let sorted_outputs = runtime.reshape(&sorted_outputs, &[pair_count, hidden_size])?;
    let pair_outputs = runtime.take_axis(&sorted_outputs, &sorted_pairs.original_order, 0)?;
    Ok(runtime.reshape(
        &pair_outputs,
        &[token_count, experts_per_token, hidden_size],
    )?)
}

/// Every (token, expert) pair of a chunk, ordered by table row.
struct SortedPairs {
    /// `[pairs, 1, hidden]`: each pair's token row.
    token_rows: MlxArray,
    /// `[pairs]`, ascending.
    table_rows: MlxArray,
    /// Where each pair sat before sorting, to put the outputs back.
    original_order: MlxArray,
}

impl SortedPairs {
    fn plan(
        runtime: &MlxRuntime,
        token_rows: &MlxArray,
        table_rows: &MlxArray,
    ) -> Result<Self, MlxRuntimeError> {
        let experts_per_token = table_rows.shape()[1];
        let pair_count = table_rows.shape()[0] * experts_per_token;
        let pair_table_rows = runtime.reshape(table_rows, &[pair_count])?;
        let sorted_order = runtime.argsort_axis(&pair_table_rows, 0)?;
        let pairs_per_token = runtime.astype(
            &runtime.array_from_i32(&[experts_per_token], &[])?,
            sorted_order.dtype(),
        )?;
        // Pairs were laid out token by token, so a pair's place divided by
        // the experts per token is the token it belongs to.
        let sorted_tokens = runtime.floor_divide(&sorted_order, &pairs_per_token)?;
        Ok(Self {
            token_rows: runtime
                .expand_dims(&runtime.take_axis(token_rows, &sorted_tokens, 0)?, 1)?,
            table_rows: runtime.take_axis(&pair_table_rows, &sorted_order, 0)?,
            original_order: runtime.argsort_axis(&sorted_order, 0)?,
        })
    }
}

/// SwiGLU with both branches bounded by a tanh cap. The packed projection
/// interleaves gate and up rows, so they are the even and odd outputs.
fn softcapped_swiglu(
    runtime: &MlxRuntime,
    gate_and_up: &MlxArray,
    routing: &ExpertRouting,
) -> Result<MlxArray, MlxRuntimeError> {
    if let Some(fused) =
        super::softcapped_swiglu_kernel::try_softcapped_swiglu(runtime, gate_and_up, routing)?
    {
        return Ok(fused);
    }
    softcapped_swiglu_composed(runtime, gate_and_up, routing)
}

pub(super) fn softcapped_swiglu_composed(
    runtime: &MlxRuntime,
    gate_and_up: &MlxArray,
    routing: &ExpertRouting,
) -> Result<MlxArray, MlxRuntimeError> {
    let gate = widened(runtime, &stride_last_axis(runtime, gate_and_up, 0, 2)?)?;
    let up = widened(runtime, &stride_last_axis(runtime, gate_and_up, 1, 2)?)?;
    let capped_gate = softcap(runtime, &gate, routing.gate_softcap)?;
    let capped_up = softcap(runtime, &up, routing.up_softcap)?;
    let activated = runtime.multiply(
        &runtime.multiply(&capped_gate, &runtime.sigmoid(&gate)?)?,
        &capped_up,
    )?;
    narrowed(runtime, &activated, gate_and_up.dtype())
}
