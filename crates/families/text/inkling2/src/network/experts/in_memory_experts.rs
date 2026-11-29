//! Every expert of every layer, kept in memory.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError, PackedExpertFormat, PackedExpertStack};

use super::expert_store::{ExpertStore, LocatedExperts};
use crate::network::forward_error;
use crate::network::tensors::TensorScope;
use crate::network::weight_arrays::byte_count_of;

/// One expert projection of a layer: all its experts in one packed tensor.
struct PackedExperts {
    quantized_weights: MlxArray,
    scales: MlxArray,
    per_expert_scale: Option<MlxArray>,
    format: PackedExpertFormat,
}

impl PackedExperts {
    /// A projection that stores one scale per expert is NVFP4 and one that
    /// stores none is MXFP8: the pack states the format by that tensor.
    fn load(tensors: &TensorScope<'_, '_>) -> Result<Self, MlxRuntimeError> {
        let per_expert_scale = tensors.optional("global_scale")?;
        let format = if per_expert_scale.is_some() {
            PackedExpertFormat::NVFP4
        } else {
            PackedExpertFormat::MXFP8
        };
        Ok(Self {
            quantized_weights: tensors.required("weight")?,
            scales: tensors.required("scales")?,
            per_expert_scale,
            format,
        })
    }

    fn stack(&self) -> PackedExpertStack<'_> {
        PackedExpertStack {
            quantized_weights: &self.quantized_weights,
            scales: &self.scales,
            per_expert_scale: self.per_expert_scale.as_ref(),
            format: self.format,
        }
    }

    fn append_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.extend([&self.quantized_weights, &self.scales]);
        arrays.extend(self.per_expert_scale.as_ref());
    }
}

struct StoredLayerExperts {
    gate_and_up: PackedExperts,
    down: PackedExperts,
}

pub(crate) struct InMemoryExperts {
    layers: Vec<StoredLayerExperts>,
}

impl InMemoryExperts {
    /// `layer_tensors` yields each layer's scope, in layer order.
    pub(crate) fn load(layer_tensors: &[TensorScope<'_, '_>]) -> Result<Self, MlxRuntimeError> {
        let mut layers = Vec::with_capacity(layer_tensors.len());
        for tensors in layer_tensors {
            let expert_tensors = tensors.scope("mlp.experts");
            layers.push(StoredLayerExperts {
                gate_and_up: PackedExperts::load(&expert_tensors.scope("gate_up_proj"))?,
                down: PackedExperts::load(&expert_tensors.scope("down_proj"))?,
            });
        }
        Ok(Self { layers })
    }
}

impl ExpertStore for InMemoryExperts {
    fn locate<'store>(
        &'store self,
        _runtime: &MlxRuntime,
        layer: usize,
        expert_indices: &MlxArray,
    ) -> Result<LocatedExperts<'store>, MlxRuntimeError> {
        let layer_experts = self
            .layers
            .get(layer)
            .ok_or_else(|| forward_error("a layer has no experts in the store"))?;
        Ok(LocatedExperts {
            gate_and_up: layer_experts.gate_and_up.stack(),
            down: layer_experts.down.stack(),
            // Every expert sits at its own index.
            table_rows: expert_indices.retain()?,
        })
    }

    fn held_arrays(&self, layer: usize) -> Vec<&MlxArray> {
        let mut arrays = Vec::new();
        if let Some(layer_experts) = self.layers.get(layer) {
            layer_experts.gate_and_up.append_arrays(&mut arrays);
            layer_experts.down.append_arrays(&mut arrays);
        }
        arrays
    }

    fn complete_payload_bytes(&self) -> u64 {
        let mut payload_bytes = 0_u64;
        for layer in 0..self.layers.len() {
            payload_bytes = payload_bytes.saturating_add(byte_count_of(&self.held_arrays(layer)));
        }
        payload_bytes
    }
}
