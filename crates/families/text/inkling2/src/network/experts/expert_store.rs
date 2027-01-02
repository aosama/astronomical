//! Where a layer's experts are.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::expert_page::ExpertPage;

/// The experts a chunk routed to, located in a page of packed projections.
pub(crate) struct LocatedExperts {
    /// Handles on the page's arrays, so a table that changes after this
    /// chunk located its experts leaves what the chunk multiplies from.
    pub(crate) page: ExpertPage,
    /// For each chosen expert, its row in the page; same shape as the
    /// expert indices that were asked for.
    pub(crate) table_rows: MlxArray,
}

/// Holds the experts of every layer and locates the ones a chunk needs.
pub(crate) trait ExpertStore {
    /// Locates the experts `expert_indices` names in `layer`. A store that
    /// keeps every expert in memory answers without evaluating anything, so
    /// routing stays in the MLX graph and a reply token is one evaluation.
    fn locate(
        &self,
        runtime: &MlxRuntime,
        layer: usize,
        expert_indices: &MlxArray,
    ) -> Result<LocatedExperts, MlxRuntimeError>;

    /// The expert arrays held in memory for `layer` right now.
    fn held_arrays(&self, layer: usize) -> Vec<&MlxArray>;

    /// Evaluated 1-expert offset-0 views sharing the backing expert buffers
    /// (evaluated alongside weights at load time, not counted in payload bytes).
    fn held_view_arrays(&self, _layer: usize) -> Vec<&MlxArray> {
        Vec::new()
    }

    /// The bytes of every expert of the pack, held in memory or not.
    fn complete_payload_bytes(&self) -> u64;

    /// The bytes of the layer with the most expert bytes.
    fn largest_layer_payload_bytes(&self) -> u64;

    /// The expert bytes held in memory right now.
    fn held_payload_bytes(&self) -> u64;

    /// Lets go of held experts until at most `held_expert_bytes` remain,
    /// and holds no more than that from here on. A store that keeps every
    /// expert in memory has nothing it can let go of.
    fn hold_at_most(
        &self,
        runtime: &MlxRuntime,
        held_expert_bytes: u64,
    ) -> Result<(), MlxRuntimeError>;
}
