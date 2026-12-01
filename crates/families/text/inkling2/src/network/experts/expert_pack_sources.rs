//! Where each layer's experts are in the pack's weight files, read from the
//! files' headers alone, so experts can be read from the SSD a few at a
//! time without opening a whole tensor.

use std::collections::HashMap;
use std::path::Path;

use engine_core::expert_paging::{
    QuantizedExpertPageManifest, QuantizedTensorSource, build_source_manifests,
    load_quantized_expert_page,
};
use memory_policy::expert_paging::safetensors_header::{
    TensorHeaderEntry, parse_safetensors_header,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::expert_page::{DOWN_PROJECTION, ExpertPage, GATE_AND_UP_PROJECTION};
use super::packed_experts::{PER_EXPERT_SCALE_TENSOR, QUANTIZED_WEIGHTS_TENSOR, SCALES_TENSOR};
use crate::network::forward_error;

/// One layer's expert tensors in the pack.
pub(crate) struct LayerExpertSources {
    tensor_sources: Vec<QuantizedTensorSource>,
    /// How many experts the layer routes among.
    pub(super) expert_count: usize,
    /// The bytes of one expert across the layer's tensors.
    pub(super) bytes_per_expert: u64,
}

struct LocatedTensor {
    header_entry: TensorHeaderEntry,
    weight_file: std::path::PathBuf,
    weight_file_bytes: u64,
}

fn reading_error(description: String) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "read Inkling 2 experts from the SSD",
        description,
    }
}

/// Every tensor of the pack's weight files, by name.
fn located_tensors(
    model_directory: &Path,
    weight_file_names: &[String],
) -> Result<HashMap<String, LocatedTensor>, MlxRuntimeError> {
    let mut located_tensors = HashMap::new();
    for weight_file_name in weight_file_names {
        let weight_file = model_directory.join(weight_file_name);
        let header = parse_safetensors_header(&weight_file).map_err(|header_error| {
            reading_error(format!(
                "cannot read the header of {weight_file_name}: {header_error}"
            ))
        })?;
        for header_entry in header.tensor_entries {
            located_tensors.insert(
                header_entry.tensor_name.clone(),
                LocatedTensor {
                    header_entry,
                    weight_file: weight_file.clone(),
                    weight_file_bytes: header.total_file_size_bytes,
                },
            );
        }
    }
    Ok(located_tensors)
}

/// One tensor of a layer as the bounded reader takes it: the expert is the
/// first axis, and an expert's bytes are everything after it.
fn tensor_source(
    located_tensor: &LocatedTensor,
    tensor_name: &str,
    projection_name: &str,
    parameter_name: &str,
) -> Result<QuantizedTensorSource, MlxRuntimeError> {
    let header_entry = &located_tensor.header_entry;
    let Some((&expert_capacity, values_per_expert)) = header_entry.shape.split_first() else {
        return Err(reading_error(format!(
            "expert tensor {tensor_name} has no expert axis"
        )));
    };
    let mut bytes_per_expert = header_entry.dtype.byte_width();
    for dimension in values_per_expert {
        bytes_per_expert = bytes_per_expert.saturating_mul(*dimension);
    }
    if expert_capacity == 0 || bytes_per_expert == 0 {
        return Err(reading_error(format!(
            "expert tensor {tensor_name} is empty"
        )));
    }
    Ok(QuantizedTensorSource {
        tensor_name: tensor_name.to_owned(),
        projection_name: projection_name.to_owned(),
        parameter_name: parameter_name.to_owned(),
        // The reader copies bytes; what they encode is the forward's business.
        quantization_bits: 0,
        quantization_group_size: 0,
        source_file: located_tensor.weight_file.clone(),
        source_file_size_bytes: located_tensor.weight_file_bytes,
        dtype: header_entry.dtype,
        full_shape: header_entry.shape.clone(),
        tensor_payload_offset: header_entry.data_start_offset,
        bytes_per_expert,
        expert_stride_bytes: bytes_per_expert,
        expert_capacity,
    })
}

impl LayerExpertSources {
    /// Every layer's sources, in layer order. `layer_tensor_prefixes` names
    /// each layer's tensors in the pack.
    pub(crate) fn read_all(
        model_directory: &Path,
        weight_file_names: &[String],
        layer_tensor_prefixes: &[String],
    ) -> Result<Vec<Self>, MlxRuntimeError> {
        let located_tensors = located_tensors(model_directory, weight_file_names)?;
        let mut layers = Vec::with_capacity(layer_tensor_prefixes.len());
        for layer_tensor_prefix in layer_tensor_prefixes {
            layers.push(Self::of_layer(&located_tensors, layer_tensor_prefix)?);
        }
        Ok(layers)
    }

    fn of_layer(
        located_tensors: &HashMap<String, LocatedTensor>,
        layer_tensor_prefix: &str,
    ) -> Result<Self, MlxRuntimeError> {
        let mut tensor_sources = Vec::new();
        for projection_name in [GATE_AND_UP_PROJECTION, DOWN_PROJECTION] {
            for parameter_name in [
                QUANTIZED_WEIGHTS_TENSOR,
                SCALES_TENSOR,
                PER_EXPERT_SCALE_TENSOR,
            ] {
                let tensor_name =
                    format!("{layer_tensor_prefix}.mlp.experts.{projection_name}.{parameter_name}");
                match located_tensors.get(&tensor_name) {
                    Some(located_tensor) => tensor_sources.push(tensor_source(
                        located_tensor,
                        &tensor_name,
                        projection_name,
                        parameter_name,
                    )?),
                    // Only NVFP4 projections store a scale per expert.
                    None if parameter_name == PER_EXPERT_SCALE_TENSOR => {}
                    None => {
                        return Err(reading_error(format!(
                            "the pack has no tensor {tensor_name}"
                        )));
                    }
                }
            }
        }
        let expert_count = tensor_sources[0].expert_capacity;
        let mut bytes_per_expert = 0_u64;
        for tensor_source in &tensor_sources {
            if tensor_source.expert_capacity != expert_count {
                return Err(reading_error(format!(
                    "the expert tensors under {layer_tensor_prefix} disagree on the expert count"
                )));
            }
            bytes_per_expert =
                bytes_per_expert.saturating_add(tensor_source.bytes_per_expert as u64);
        }
        Ok(Self {
            tensor_sources,
            expert_count,
            bytes_per_expert,
        })
    }

    /// The bytes of every expert of the layer.
    pub(super) fn complete_payload_bytes(&self) -> u64 {
        self.bytes_per_expert
            .saturating_mul(self.expert_count as u64)
    }

    /// A page of the experts `ascending_expert_ids` names, in that order,
    /// read lazily: only those experts' bytes are read, when a forward
    /// evaluates them.
    pub(super) fn read_page(
        &self,
        runtime: &MlxRuntime,
        ascending_expert_ids: &[usize],
    ) -> Result<ExpertPage, MlxRuntimeError> {
        let page_manifest = self
            .page_manifest(ascending_expert_ids)
            .map_err(|manifest_error| reading_error(manifest_error.to_string()))?;
        let read_tensors = load_quantized_expert_page(runtime, &page_manifest, None)
            .map_err(|read_error| reading_error(read_error.to_string()))?;
        ExpertPage::from_read_tensors(read_tensors)
    }

    fn page_manifest(
        &self,
        ascending_expert_ids: &[usize],
    ) -> Result<QuantizedExpertPageManifest, engine_core::expert_paging::ExpertManifestError> {
        let source_manifests = build_source_manifests(&self.tensor_sources, ascending_expert_ids)?;
        let mut payload_byte_count = 0_u64;
        for source_manifest in &source_manifests {
            payload_byte_count =
                payload_byte_count.saturating_add(source_manifest.payload_byte_count);
        }
        // The reader needs only the sources; the slot of each expert is
        // filled in because the manifest states it.
        let mut page_slot_by_global_expert_id = vec![u32::MAX; self.expert_count];
        for (page_slot, &expert_id) in ascending_expert_ids.iter().enumerate() {
            if let Some(slot_of_expert) = page_slot_by_global_expert_id.get_mut(expert_id) {
                *slot_of_expert = u32::try_from(page_slot).unwrap_or(u32::MAX);
            }
        }
        Ok(QuantizedExpertPageManifest {
            expert_ids: ascending_expert_ids.to_vec(),
            page_slot_by_global_expert_id,
            source_manifests,
            payload_byte_count,
        })
    }
}

/// Used where a route names an expert the layer does not have.
pub(super) fn expert_beyond_layer() -> MlxRuntimeError {
    forward_error("a route names an expert the layer does not have")
}
