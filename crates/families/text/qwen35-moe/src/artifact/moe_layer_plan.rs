//! Builds `QuantizedExpertLayerPlan`s for both sharded safetensors and
//! Expert Atlas `qwen3_5_moe` checkpoints, reusing the shared geometry
//! validator from `qwen_format::artifacts::quantized_expert_layer_plan`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use engine_core::expert_paging::quantized_expert_manifest::{
    ExpertManifestError, QuantizedExpertLayerPlan,
};
use engine_core::expert_paging::safetensors_header::{
    SafetensorsHeader, TensorHeaderEntry, parse_dtype,
};
use expert_atlas::{AtlasExpertLayer, AtlasManifest};
use qwen_format::artifacts::{
    build_quantized_expert_layer_plan_with_stored_names_and_safetensors_header_cache,
    build_quantized_expert_layer_plans,
};
use qwen_format::configuration::Qwen3_5Config;

use super::ValidatedQwen35MoeArtifact;

const SWITCH_MLP_MARKER: &str = "switch_mlp.";

/// Derives every decoder layer's expert plan from a validated artifact.
pub fn expert_layer_plans_for_artifact(
    artifact: &ValidatedQwen35MoeArtifact,
    model_directory: &Path,
) -> Result<Vec<QuantizedExpertLayerPlan>, ExpertManifestError> {
    let weight_map: HashMap<String, String> = artifact
        .shard_index()
        .language_tensor_name_to_shard_file_name()
        .iter()
        .map(|(name, shard)| (name.clone(), shard.clone()))
        .collect();
    let stored_names: HashMap<String, String> = artifact
        .tensor_inventory()
        .locations()
        .map(|loc| {
            (
                loc.canonical_name().to_owned(),
                loc.stored_name().to_owned(),
            )
        })
        .collect();
    build_moe_expert_layer_plans(
        model_directory,
        artifact.expert_atlas(),
        &weight_map,
        &stored_names,
        artifact.config(),
    )
}

/// Builds every MoE layer plan from an Atlas manifest when present, else from
/// safetensors shard headers.
pub fn build_moe_expert_layer_plans(
    model_directory: &Path,
    atlas: Option<&AtlasManifest>,
    weight_map: &HashMap<String, String>,
    stored_names: &HashMap<String, String>,
    config: &Qwen3_5Config,
) -> Result<Vec<QuantizedExpertLayerPlan>, ExpertManifestError> {
    let layer_count = config.layer_count() as usize;
    match atlas {
        Some(manifest) => {
            build_atlas_plans(model_directory, manifest, weight_map, stored_names, config)
        }
        None => build_quantized_expert_layer_plans(
            model_directory,
            weight_map,
            stored_names,
            config,
            layer_count,
        ),
    }
}

fn build_atlas_plans(
    model_directory: &Path,
    manifest: &AtlasManifest,
    weight_map: &HashMap<String, String>,
    stored_names: &HashMap<String, String>,
    config: &Qwen3_5Config,
) -> Result<Vec<QuantizedExpertLayerPlan>, ExpertManifestError> {
    let mut atlas_weights = weight_map.clone();
    let mut atlas_stored = stored_names.clone();
    let mut headers = HashMap::new();
    let mut strides: HashMap<PathBuf, u64> = HashMap::new();
    for layer in &manifest.expert_layers {
        let layer_path = model_directory.join(&layer.file_name);
        let synth = synthesize_header(layer)?;
        for entry in &synth.tensor_entries {
            atlas_weights.insert(entry.tensor_name.clone(), layer.file_name.clone());
            atlas_stored.remove(&entry.tensor_name);
        }
        headers.insert(layer_path.clone(), synth);
        strides.insert(layer_path, layer.record_stride_bytes);
    }
    let layer_count = config.layer_count() as usize;
    let mut plans = Vec::with_capacity(layer_count);
    for layer_index in 0..layer_count {
        let prefix = format!("language_model.model.layers.{layer_index}.mlp");
        let mut plan =
            build_quantized_expert_layer_plan_with_stored_names_and_safetensors_header_cache(
                model_directory,
                &atlas_weights,
                &atlas_stored,
                &prefix,
                config,
                &mut headers,
            )?;
        for source in &mut plan.tensor_sources {
            if let Some(&stride) = strides.get(&source.source_file) {
                source.expert_stride_bytes =
                    usize::try_from(stride).map_err(|_| ExpertManifestError::ReaderError {
                        description: format!("Atlas record stride {stride} overflows usize"),
                    })?;
            }
        }
        plans.push(plan);
    }
    Ok(plans)
}

fn synthesize_header(layer: &AtlasExpertLayer) -> Result<SafetensorsHeader, ExpertManifestError> {
    let mut entries = Vec::with_capacity(layer.slots.len());
    for slot in &layer.slots {
        let (_, param_path) = slot
            .tensor_name
            .split_once(SWITCH_MLP_MARKER)
            .ok_or_else(|| ExpertManifestError::MissingTensorEntry {
                tensor_name: slot.tensor_name.clone(),
            })?;
        let canonical = format!(
            "language_model.model.layers.{}.mlp.{SWITCH_MLP_MARKER}{param_path}",
            layer.layer_index
        );
        let dtype = parse_dtype(&slot.dtype).ok_or_else(|| ExpertManifestError::ReaderError {
            description: format!("unknown Atlas dtype {} on {}", slot.dtype, slot.tensor_name),
        })?;
        let end_offset = slot
            .bytes_per_expert
            .checked_mul(layer.expert_count as u64)
            .and_then(|bytes| bytes.checked_add(slot.offset_in_record))
            .ok_or_else(|| ExpertManifestError::ReaderError {
                description: format!("Atlas slot {} overflows file bounds", slot.tensor_name),
            })?;
        entries.push(TensorHeaderEntry {
            tensor_name: canonical,
            dtype,
            shape: slot.shape.clone(),
            data_start_offset: slot.offset_in_record,
            data_end_offset: end_offset,
        });
    }
    Ok(SafetensorsHeader {
        tensor_entries: entries,
        payload_start_offset: 0,
        total_file_size_bytes: layer.file_byte_count(),
    })
}
