//! Where a layer's experts are.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError, PackedExpertStack};

/// The experts a chunk routed to, located in packed tables.
pub(crate) struct LocatedExperts<'store> {
    /// The projection that produces each expert's gate and up rows.
    pub(crate) gate_and_up: PackedExpertStack<'store>,
    /// The projection that brings the activated rows back to hidden size.
    pub(crate) down: PackedExpertStack<'store>,
    /// For each chosen expert, its row in both tables; same shape as the
    /// expert indices that were asked for.
    pub(crate) table_rows: MlxArray,
}

/// Holds the experts of every layer and locates the ones a chunk needs.
pub(crate) trait ExpertStore {
    /// Locates the experts `expert_indices` names in `layer`. A store that
    /// keeps every expert in memory answers without evaluating anything, so
    /// routing stays in the MLX graph and a reply token is one evaluation.
    fn locate<'store>(
        &'store self,
        runtime: &MlxRuntime,
        layer: usize,
        expert_indices: &MlxArray,
    ) -> Result<LocatedExperts<'store>, MlxRuntimeError>;

    /// The expert arrays held in memory for `layer` right now.
    fn held_arrays(&self, layer: usize) -> Vec<&MlxArray>;

    /// The bytes of every expert of the pack, held in memory or not.
    fn complete_payload_bytes(&self) -> u64;
}
