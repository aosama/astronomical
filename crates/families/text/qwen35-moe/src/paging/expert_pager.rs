//! Bounded expert streaming and pure-Rust direct slot fills for `qwen35-moe`.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::Arc;

use engine_core::expert_paging::{
    ExpertManifestError, ExpertSlotFiller, QuantizationMode, QuantizedExpertLayerPlan,
    QuantizedExpertPageManifest, build_quantized_expert_page_manifest_from_plan,
    load_quantized_expert_page_with_resident_overlay,
};
use mlx_bridge::MlxArray;
use runtime_integration::{
    MlxRuntime, MlxRuntimeError, PositionalFileReadMetrics, evaluated_array_storage_mut,
};
use thiserror::Error;

use super::expert_page::Qwen35MoeExpertPage;
use crate::weights::MoeAffineWeights;

/// Failures encountered while reading or streaming sparse expert pages.
#[derive(Debug, Error)]
pub enum ExpertPagingError {
    #[error("expert manifest error: {0}")]
    Manifest(#[from] ExpertManifestError),
    #[error("MLX runtime error while loading experts: {0}")]
    Runtime(#[from] MlxRuntimeError),
    #[error("layer index {layer_index} exceeds layer count {layer_count}")]
    LayerOutOfRange {
        layer_index: usize,
        layer_count: usize,
    },
    #[error("expert paging failure: {description}")]
    Paging { description: String },
}

impl From<ExpertPagingError> for text_generation::execution_error::TextExecutionError {
    fn from(error: ExpertPagingError) -> Self {
        match error {
            ExpertPagingError::Runtime(runtime_err) => Self::Runtime(runtime_err),
            other => Self::ExpertSourceFailure {
                description: other.to_string(),
            },
        }
    }
}

/// Immutable per-layer storage plans and positional read metrics for one model.
#[derive(Debug)]
pub struct Qwen35MoeExpertPager {
    layer_plans: Vec<QuantizedExpertLayerPlan>,
    read_metrics: Arc<PositionalFileReadMetrics>,
}

impl Qwen35MoeExpertPager {
    #[must_use]
    pub fn new(layer_plans: Vec<QuantizedExpertLayerPlan>) -> Self {
        Self {
            layer_plans,
            read_metrics: Arc::new(PositionalFileReadMetrics::default()),
        }
    }

    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layer_plans.len()
    }

    #[must_use]
    pub fn layer_plans(&self) -> &[QuantizedExpertLayerPlan] {
        &self.layer_plans
    }

    pub fn layer_plan(
        &self,
        layer_index: usize,
    ) -> Result<&QuantizedExpertLayerPlan, ExpertPagingError> {
        self.layer_plans
            .get(layer_index)
            .ok_or(ExpertPagingError::LayerOutOfRange {
                layer_index,
                layer_count: self.layer_plans.len(),
            })
    }

    pub fn complete_expert_payload_bytes(&self) -> Result<u64, ExpertPagingError> {
        let mut total = 0_u64;
        for plan in &self.layer_plans {
            total = total
                .checked_add(plan.complete_expert_payload_byte_count()?)
                .ok_or_else(|| ExpertPagingError::Paging {
                    description: "expert payload byte count overflowed u64".to_owned(),
                })?;
        }
        Ok(total)
    }

    /// Reads the requested `expert_ids` from shard or Atlas files into a new
    /// [`Qwen35MoeExpertPage`].
    pub fn stream_selected_experts(
        &self,
        runtime: &MlxRuntime,
        layer_index: usize,
        expert_ids: &[usize],
    ) -> Result<(Qwen35MoeExpertPage, QuantizedExpertPageManifest), ExpertPagingError> {
        let plan = self.layer_plan(layer_index)?;
        let manifest = build_quantized_expert_page_manifest_from_plan(plan, expert_ids)?;
        let (mut loaded, _) = load_quantized_expert_page_with_resident_overlay(
            runtime,
            &manifest,
            None,
            Some(Arc::clone(&self.read_metrics)),
        )?;
        let page = Qwen35MoeExpertPage::new(
            take_projection(&mut loaded, plan, "gate_proj")?,
            take_projection(&mut loaded, plan, "up_proj")?,
            take_projection(&mut loaded, plan, "down_proj")?,
        );
        Ok((page, manifest))
    }

    /// Reads every expert of `layer_index` into a complete resident page.
    pub fn load_complete_layer(
        &self,
        runtime: &MlxRuntime,
        layer_index: usize,
    ) -> Result<(Qwen35MoeExpertPage, QuantizedExpertPageManifest), ExpertPagingError> {
        let capacity = self.layer_plan(layer_index)?.expert_capacity;
        let all_ids: Vec<usize> = (0..capacity).collect();
        self.stream_selected_experts(runtime, layer_index, &all_ids)
    }
}

fn take_projection(
    loaded: &mut HashMap<String, MlxArray>,
    plan: &QuantizedExpertLayerPlan,
    projection_name: &str,
) -> Result<MoeAffineWeights, ExpertPagingError> {
    match plan.quantization_mode_for_projection(projection_name) {
        QuantizationMode::Unquantized => {
            let key = format!("{projection_name}.weight");
            let weight = loaded
                .remove(&key)
                .ok_or_else(|| ExpertPagingError::Paging {
                    description: format!("missing streamed expert tensor {key}"),
                })?;
            Ok(MoeAffineWeights::Unquantized { weight })
        }
        QuantizationMode::Affine => {
            let source = plan
                .tensor_sources
                .iter()
                .find(|s| s.projection_name == projection_name && s.parameter_name == "weight")
                .ok_or_else(|| ExpertPagingError::Paging {
                    description: format!("missing quantization metadata for {projection_name}"),
                })?;
            let packed_weight = take_named(loaded, projection_name, "weight")?;
            let quantization_scales = take_named(loaded, projection_name, "scales")?;
            let quantization_biases = take_named(loaded, projection_name, "biases")?;
            Ok(MoeAffineWeights::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                quantization_bits: source.quantization_bits,
                quantization_group_size: source.quantization_group_size,
            })
        }
    }
}

fn take_named(
    loaded: &mut HashMap<String, MlxArray>,
    projection_name: &str,
    parameter_name: &str,
) -> Result<MlxArray, ExpertPagingError> {
    let key = format!("{projection_name}.{parameter_name}");
    loaded
        .remove(&key)
        .ok_or_else(|| ExpertPagingError::Paging {
            description: format!("missing streamed expert tensor {key}"),
        })
}

/// Safe pure-Rust direct slot filler reading expert slices via
/// `FileExt::read_exact_at` straight into evaluated MLX table buffers.
pub struct Qwen35MoeSlotStorageFiller {
    files: Vec<File>,
    file_index_by_path: HashMap<PathBuf, usize>,
}

impl std::fmt::Debug for Qwen35MoeSlotStorageFiller {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Qwen35MoeSlotStorageFiller")
            .field("open_file_count", &self.files.len())
            .finish()
    }
}

impl Qwen35MoeSlotStorageFiller {
    pub fn open(plans: &[QuantizedExpertLayerPlan]) -> Result<Self, MlxRuntimeError> {
        let mut files = Vec::new();
        let mut file_index_by_path = HashMap::new();
        for plan in plans {
            for source in &plan.tensor_sources {
                if file_index_by_path.contains_key(&source.source_file) {
                    continue;
                }
                let file =
                    File::open(&source.source_file).map_err(|err| fill_err(err.to_string()))?;
                file_index_by_path.insert(source.source_file.clone(), files.len());
                files.push(file);
            }
        }
        Ok(Self {
            files,
            file_index_by_path,
        })
    }

    pub fn fill_slots(
        &self,
        plan: &QuantizedExpertLayerPlan,
        page: &mut Qwen35MoeExpertPage,
        expert_slots: &[(usize, usize)],
    ) -> Result<usize, MlxRuntimeError> {
        if expert_slots.is_empty() {
            return Ok(0);
        }
        let mut arrays = collect_quantized_table_arrays(page)?;
        let mut reads = 0_usize;
        for source in &plan.tensor_sources {
            let key = (
                source.projection_name.as_str(),
                source.parameter_name.as_str(),
            );
            let array = arrays
                .remove(&key)
                .ok_or_else(|| fill_err(format!("missing table array {}.{}", key.0, key.1)))?;
            let file_index = *self
                .file_index_by_path
                .get(&source.source_file)
                .ok_or_else(|| fill_err("expert source file was not opened".to_owned()))?;
            let file = &self.files[file_index];
            let storage = evaluated_array_storage_mut(array)?;
            let row_bytes = source.bytes_per_expert;
            for &(expert_id, slot) in expert_slots {
                let start = slot
                    .checked_mul(row_bytes)
                    .ok_or_else(|| fill_err("slot offset overflow".to_owned()))?;
                let dest = storage
                    .get_mut(start..start + row_bytes)
                    .ok_or_else(|| fill_err(format!("slot {slot} outside table buffer")))?;
                let file_offset = source.tensor_payload_offset
                    + expert_id as u64 * source.expert_stride_bytes as u64;
                file.read_exact_at(dest, file_offset)
                    .map_err(|err| fill_err(err.to_string()))?;
                reads += 1;
            }
        }
        Ok(reads)
    }
}

fn collect_quantized_table_arrays(
    page: &mut Qwen35MoeExpertPage,
) -> Result<HashMap<(&'static str, &'static str), &mut MlxArray>, MlxRuntimeError> {
    let mut arrays = HashMap::with_capacity(9);
    for (proj_name, proj) in [
        ("gate_proj", &mut page.gate_projection),
        ("up_proj", &mut page.up_projection),
        ("down_proj", &mut page.down_projection),
    ] {
        let MoeAffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            ..
        } = proj
        else {
            return Err(fill_err(format!("{proj_name} is not affine-quantized")));
        };
        arrays.insert((proj_name, "weight"), packed_weight);
        arrays.insert((proj_name, "scales"), quantization_scales);
        arrays.insert((proj_name, "biases"), quantization_biases);
    }
    Ok(arrays)
}

/// Per-layer adapter implementing `astro_expert_cache`'s [`ExpertSlotFiller`].
#[derive(Clone, Copy, Debug)]
pub struct LayerSlotStorageFiller<'filler> {
    pub slot_filler: &'filler Qwen35MoeSlotStorageFiller,
    pub layer_plan: &'filler QuantizedExpertLayerPlan,
}

impl ExpertSlotFiller<Qwen35MoeExpertPage> for LayerSlotStorageFiller<'_> {
    fn fill_slots(
        &self,
        table_page: &mut Qwen35MoeExpertPage,
        expert_slots: &[(usize, usize)],
    ) -> Result<usize, MlxRuntimeError> {
        self.slot_filler
            .fill_slots(self.layer_plan, table_page, expert_slots)
    }
}

fn fill_err(description: String) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "fill qwen35-moe expert table slots from storage",
        description,
    }
}
