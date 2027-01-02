//! Every expert of every layer, kept in memory.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::expert_page::{DOWN_PROJECTION, ExpertPage, GATE_AND_UP_PROJECTION};
use super::expert_store::{ExpertStore, LocatedExperts};
use super::packed_experts::PackedExperts;
use crate::network::forward_error;
use crate::network::tensors::TensorScope;
use crate::network::weight_arrays::byte_count_of;

pub(crate) struct InMemoryExperts {
    layers: Vec<ExpertPage>,
}

impl InMemoryExperts {
    /// `layer_tensors` yields each layer's scope, in layer order.
    pub(crate) fn load(layer_tensors: &[TensorScope<'_, '_>]) -> Result<Self, MlxRuntimeError> {
        let mut layers = Vec::with_capacity(layer_tensors.len());
        for tensors in layer_tensors {
            let expert_tensors = tensors.scope("mlp.experts");
            layers.push(ExpertPage {
                gate_and_up: PackedExperts::load(&expert_tensors.scope(GATE_AND_UP_PROJECTION))?,
                down: PackedExperts::load(&expert_tensors.scope(DOWN_PROJECTION))?,
            });
        }
        Ok(Self { layers })
    }
}

impl ExpertStore for InMemoryExperts {
    fn locate(
        &self,
        _runtime: &MlxRuntime,
        layer: usize,
        expert_indices: &MlxArray,
    ) -> Result<LocatedExperts, MlxRuntimeError> {
        let layer_experts = self
            .layers
            .get(layer)
            .ok_or_else(|| forward_error("a layer has no experts in the store"))?;
        Ok(LocatedExperts {
            page: layer_experts.retained_with_views()?,
            // Every expert sits at its own index.
            table_rows: expert_indices.retain()?,
        })
    }

    fn held_arrays(&self, layer: usize) -> Vec<&MlxArray> {
        match self.layers.get(layer) {
            Some(layer_experts) => layer_experts.arrays(),
            None => Vec::new(),
        }
    }

    fn held_view_arrays(&self, layer: usize) -> Vec<&MlxArray> {
        match self.layers.get(layer) {
            Some(layer_experts) => layer_experts.view_arrays(),
            None => Vec::new(),
        }
    }

    fn complete_payload_bytes(&self) -> u64 {
        let mut payload_bytes = 0_u64;
        for layer in 0..self.layers.len() {
            payload_bytes = payload_bytes.saturating_add(byte_count_of(&self.held_arrays(layer)));
        }
        payload_bytes
    }

    fn largest_layer_payload_bytes(&self) -> u64 {
        let mut largest_layer_bytes = 0_u64;
        for layer in 0..self.layers.len() {
            largest_layer_bytes = largest_layer_bytes.max(byte_count_of(&self.held_arrays(layer)));
        }
        largest_layer_bytes
    }

    fn held_payload_bytes(&self) -> u64 {
        self.complete_payload_bytes()
    }

    fn hold_at_most(
        &self,
        _runtime: &MlxRuntime,
        _held_expert_bytes: u64,
    ) -> Result<(), MlxRuntimeError> {
        Ok(())
    }
}
