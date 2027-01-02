//! From the last layer's stream to scores over the vocabulary.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::affine_projection::AffineProjection;
use super::array_ops::softcap;
use super::block_stream::BlockStream;
use super::depth_mixer::{DepthMixer, DepthSources};
use super::precision::{narrowed, unit_rms, widened};
use super::tensors::TensorScope;
use super::weight_arrays::WeightArrays;
use crate::pack::PackDescription;

pub(crate) struct OutputHead {
    final_mixer: DepthMixer,
    final_norm: MlxArray,
    vocabulary_projection: AffineProjection,
}

impl OutputHead {
    /// `model_tensors` is the language model's scope and `head_tensors` the
    /// vocabulary projection's, which the pack stores beside it.
    pub(crate) fn load(
        model_tensors: &TensorScope<'_, '_>,
        head_tensors: &TensorScope<'_, '_>,
        description: &PackDescription,
    ) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            final_mixer: DepthMixer::load(
                model_tensors,
                "final_input.query",
                description.hidden_size,
            )?,
            final_norm: model_tensors.required("norm.weight")?,
            vocabulary_projection: AffineProjection::load(head_tensors, description)?,
        })
    }

    /// The model's output rows, `[1, tokens, hidden]`: one more mixture
    /// over the finished blocks, then the final learned norm.
    pub(crate) fn final_rows(
        &self,
        runtime: &MlxRuntime,
        stream: &BlockStream,
        description: &PackDescription,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let epsilon = description.rms_norm_epsilon;
        let normed_partial = unit_rms(runtime, &stream.partial_block, epsilon)?;
        let mixture = self.final_mixer.mixture(
            runtime,
            &DepthSources {
                completed_blocks: stream.completed()?,
                normed_partial_block: &normed_partial,
            },
            0,
        )?;
        let normed = runtime.rms_norm(&mixture, &self.final_norm, epsilon)?;
        narrowed(runtime, &normed, stream.partial_block.dtype())
    }

    /// Raw un-softcapped scores of the trained vocabulary,
    /// `[1, tokens, scored_vocabulary]`, wide. Used directly by DFlash2's
    /// candidate selector (which applies softcap before or after edge
    /// correction according to `selector_softcap_mode`) and wrapped by
    /// [`Self::scored_logits`] for target verification/sampling.
    pub(crate) fn raw_scored_logits(
        &self,
        runtime: &MlxRuntime,
        final_rows: &MlxArray,
        description: &PackDescription,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let padded_logits = widened(
            runtime,
            &self.vocabulary_projection.project(runtime, final_rows)?,
        )?;
        // The embedding table may be padded past the trained vocabulary;
        // the padding rows are never scored.
        let mut scored_stops = padded_logits.shape();
        let last_axis = scored_stops.len() - 1;
        scored_stops[last_axis] = description
            .scored_vocabulary_size
            .min(scored_stops[last_axis]);
        Ok(runtime.slice(
            &padded_logits,
            &vec![0; scored_stops.len()],
            &scored_stops,
            &vec![1; scored_stops.len()],
        )?)
    }

    /// Softcapped scores of the vocabulary the model was trained to emit,
    /// `[1, tokens, scored_vocabulary]`, wide.
    pub(crate) fn scored_logits(
        &self,
        runtime: &MlxRuntime,
        final_rows: &MlxArray,
        description: &PackDescription,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let raw_logits = self.raw_scored_logits(runtime, final_rows, description)?;
        softcap(runtime, &raw_logits, description.final_logit_softcap)
    }

    pub(crate) fn vocabulary_projection(&self) -> &AffineProjection {
        &self.vocabulary_projection
    }
}

impl WeightArrays for OutputHead {
    fn append_weight_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        self.final_mixer.append_weight_arrays(arrays);
        arrays.push(&self.final_norm);
        self.vocabulary_projection.append_weight_arrays(arrays);
    }
}
