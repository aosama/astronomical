//! Applies a folded ternary pack's Hadamard rotations and float16 auxiliary
//! narrowing to a bound model or a single streamed decoder layer.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;
use prism_hadamard::hadamard::HadamardContract;
use qwen_format::configuration::Qwen3_5Config;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use super::layer_weights::{
    PrismAttentionWeights, PrismDecoderLayerWeights, PrismModelWeights, layer_projections,
};
use super::projection::{
    HadamardRotatedWeights, PrismAffineWeights, PrismProjection, PrismProjectionStorage,
};
use crate::rotation::HadamardRotation;
use crate::rotation::prism_hadamard_probes::is_signed_rotation_supported;
use crate::rotation::signed_rotation_kernel::{SignedRotationKernels, is_signed_rotation_eligible};

const FOLDED_ACTIVATION_DTYPE: MlxDtype = MlxDtype::Float16;
const EMBEDDING_MODULE_NAME: &str = "language_model.model.embed_tokens";

/// Shared rotation table for one folded ternary pack.
#[derive(Debug)]
pub struct PrismFoldedRotations {
    rotations_by_width: BTreeMap<u32, Rc<HadamardRotation>>,
    rotated_weight_names: BTreeSet<String>,
    hidden_size: u32,
    embedding_is_inverse_rotated: bool,
    has_tied_output: bool,
    block_size: u32,
}

impl PrismFoldedRotations {
    pub fn from_contract(
        runtime: &MlxRuntime,
        hadamard_contract: &HadamardContract,
        config: &Qwen3_5Config,
    ) -> Result<Self, TextExecutionError> {
        let mut rotations_by_width = BTreeMap::new();
        for width in [
            config.hidden_size(),
            config.query_head_count() * config.head_dimension(),
            config.linear_value_head_count() * config.linear_value_head_dimension(),
            config.dense_intermediate_size(),
        ] {
            if rotations_by_width.contains_key(&width) {
                continue;
            }
            let sign_values = hadamard_contract.sign_vector(width).ok_or_else(|| {
                TextExecutionError::InvalidTensor {
                    tensor_name: format!("sign vector of width {width}"),
                    description: "the folded pack's sign table has no vector for this width",
                }
            })?;
            let rotation =
                HadamardRotation::new(runtime, width, hadamard_contract.block_size(), sign_values)?;
            rotations_by_width.insert(width, Rc::new(rotation));
        }
        Ok(Self {
            rotations_by_width,
            rotated_weight_names: hadamard_contract.rotated_tensor_names().clone(),
            hidden_size: config.hidden_size(),
            embedding_is_inverse_rotated: hadamard_contract
                .is_inverse(&format!("{EMBEDDING_MODULE_NAME}.weight")),
            has_tied_output: config.has_tied_embeddings(),
            block_size: hadamard_contract.block_size(),
        })
    }

    pub fn apply_to_model(
        &self,
        runtime: &MlxRuntime,
        weights: &mut PrismModelWeights,
    ) -> Result<(), TextExecutionError> {
        for layer in &mut weights.decoder_layer_weights {
            self.apply_to_layer(runtime, layer)?;
        }
        if self.has_tied_output && self.embedding_is_inverse_rotated {
            self.rotate_with_width(&mut weights.output_head, self.hidden_size)?;
        } else {
            self.rotate_projection(&mut weights.output_head)?;
        }
        weights.final_normalization_weight =
            narrowed(runtime, &weights.final_normalization_weight)?;
        if self.embedding_is_inverse_rotated {
            weights.embedding_rotation = Some(self.rotation_for_width(self.hidden_size)?);
        }
        Ok(())
    }

    pub fn apply_to_layer(
        &self,
        runtime: &MlxRuntime,
        layer: &mut PrismDecoderLayerWeights,
    ) -> Result<(), TextExecutionError> {
        layer.input_normalization_weight = narrowed(runtime, &layer.input_normalization_weight)?;
        layer.post_attention_normalization_weight =
            narrowed(runtime, &layer.post_attention_normalization_weight)?;
        match &mut layer.attention_weights {
            PrismAttentionWeights::Linear(linear) => {
                linear.convolution_weight = narrowed(runtime, &linear.convolution_weight)?;
                linear.decay_interval_bias = narrowed(runtime, &linear.decay_interval_bias)?;
                linear.decay_rate_logarithm = narrowed(runtime, &linear.decay_rate_logarithm)?;
                linear.normalization_weight = narrowed(runtime, &linear.normalization_weight)?;
                narrow_unquantized(runtime, &mut linear.update_rate_projection)?;
                narrow_unquantized(runtime, &mut linear.decay_interval_projection)?;
            }
            PrismAttentionWeights::Full(full) => {
                full.query_normalization_weight =
                    narrowed(runtime, &full.query_normalization_weight)?;
                full.key_normalization_weight = narrowed(runtime, &full.key_normalization_weight)?;
            }
        }
        for projection in layer_projections(layer) {
            self.rotate_projection(projection)?;
        }
        Ok(())
    }

    pub fn signed_rotation_kernel(
        &self,
        runtime: &MlxRuntime,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Option<SignedRotationKernels> {
        if !is_signed_rotation_supported(runtime, performance_attribution)
            || !is_signed_rotation_eligible(self.block_size)
        {
            tracing::info!("the signed Hadamard rotation stays on the composed MLX route");
            return None;
        }
        SignedRotationKernels::for_block_size(self.block_size)
            .inspect_err(|err| {
                tracing::warn!(%err, "signed Hadamard rotation kernels did not build; using composed route");
            })
            .ok()
    }

    fn rotate_projection(
        &self,
        projection: &mut PrismProjection,
    ) -> Result<(), TextExecutionError> {
        let weight_name = format!("{}.weight", projection.module_name);
        if !self.rotated_weight_names.contains(&weight_name) {
            return Ok(());
        }
        let Some(bound) = projection.bound() else {
            return Ok(());
        };
        let input_width =
            u32::try_from(bound.input_width()).map_err(|_| TextExecutionError::InvalidTensor {
                tensor_name: weight_name,
                description: "the rotated module's stored input width is negative",
            })?;
        self.rotate_with_width(projection, input_width)
    }

    fn rotate_with_width(
        &self,
        projection: &mut PrismProjection,
        input_width: u32,
    ) -> Result<(), TextExecutionError> {
        let Some(bound) = projection.bound() else {
            return Ok(());
        };
        let rotation = self.rotation_for_width(input_width)?;
        let weights = bound.retain_clone()?;
        projection.storage =
            PrismProjectionStorage::HadamardRotated(HadamardRotatedWeights { weights, rotation });
        Ok(())
    }

    fn rotation_for_width(&self, width: u32) -> Result<Rc<HadamardRotation>, TextExecutionError> {
        self.rotations_by_width
            .get(&width)
            .map(Rc::clone)
            .ok_or_else(|| TextExecutionError::InvalidTensor {
                tensor_name: format!("rotated module of width {width}"),
                description: "the folded pack's sign table has no rotation for this width",
            })
    }
}

fn narrow_unquantized(
    runtime: &MlxRuntime,
    projection: &mut PrismProjection,
) -> Result<(), TextExecutionError> {
    if let PrismProjectionStorage::Bound(PrismAffineWeights::Unquantized { weight }) =
        &mut projection.storage
    {
        *weight = narrowed(runtime, weight)?;
    }
    Ok(())
}

fn narrowed(runtime: &MlxRuntime, tensor: &MlxArray) -> Result<MlxArray, TextExecutionError> {
    if tensor.dtype() == FOLDED_ACTIVATION_DTYPE {
        return Ok(tensor.retain()?);
    }
    Ok(runtime.astype(tensor, FOLDED_ACTIVATION_DTYPE)?)
}
