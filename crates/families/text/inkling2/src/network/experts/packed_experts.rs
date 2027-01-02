//! One expert projection of a layer: its experts in one packed tensor, an
//! expert a row.
//!
//! The in-memory store holds every expert of a layer this way, an
//! `astro_expert_cache` table holds the experts it keeps in its slots this
//! way, and a page read from the SSD holds the experts a chunk routed to
//! this way, so one forward multiplies from all three.

use std::collections::HashMap;

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntimeError, PackedExpertFormat, PackedExpertStack};

use crate::network::forward_error;
use crate::network::tensors::TensorScope;

/// The pack's names for a projection's three tensors.
pub(super) const QUANTIZED_WEIGHTS_TENSOR: &str = "weight";
pub(super) const SCALES_TENSOR: &str = "scales";
pub(super) const PER_EXPERT_SCALE_TENSOR: &str = "global_scale";

#[derive(Debug)]
pub(crate) struct PackedExperts {
    quantized_weights: MlxArray,
    scales: MlxArray,
    per_expert_scale: Option<MlxArray>,
    /// Evaluated `[1, N, K]` offset-0 views over the stacked `[E, N, K]`
    /// buffers so custom Metal kernels bind one expert's byte size and avoid
    /// MLX's 50 MiB command-buffer split cap per layer.
    one_expert_views: Option<(MlxArray, MlxArray)>,
}

impl PackedExperts {
    pub(super) fn load(tensors: &TensorScope<'_, '_>) -> Result<Self, MlxRuntimeError> {
        let quantized_weights = tensors.required(QUANTIZED_WEIGHTS_TENSOR)?;
        let scales = tensors.required(SCALES_TENSOR)?;
        let per_expert_scale = tensors.optional(PER_EXPERT_SCALE_TENSOR)?;
        Self::from_parts(
            tensors.runtime(),
            quantized_weights,
            scales,
            per_expert_scale,
            true,
        )
    }

    pub(crate) fn from_parts(
        runtime: &runtime_integration::MlxRuntime,
        quantized_weights: MlxArray,
        scales: MlxArray,
        per_expert_scale: Option<MlxArray>,
        build_one_expert_views: bool,
    ) -> Result<Self, MlxRuntimeError> {
        let one_expert_views = if build_one_expert_views {
            build_single_expert_slice_views(runtime, &quantized_weights, &scales)?
        } else {
            None
        };
        Ok(Self {
            quantized_weights,
            scales,
            per_expert_scale,
            one_expert_views,
        })
    }

    /// The projection `projection_name` out of tensors read from the SSD,
    /// which are named `<projection>.<tensor>`.
    pub(super) fn from_read_tensors(
        read_tensors: &mut HashMap<String, MlxArray>,
        projection_name: &str,
    ) -> Result<Self, MlxRuntimeError> {
        let mut take_tensor =
            |tensor_name: &str| read_tensors.remove(&format!("{projection_name}.{tensor_name}"));
        let (Some(quantized_weights), Some(scales)) = (
            take_tensor(QUANTIZED_WEIGHTS_TENSOR),
            take_tensor(SCALES_TENSOR),
        ) else {
            return Err(forward_error(
                "experts read from the SSD lack a projection's tensors",
            ));
        };
        Ok(Self {
            quantized_weights,
            scales,
            per_expert_scale: take_tensor(PER_EXPERT_SCALE_TENSOR),
            one_expert_views: None,
        })
    }

    /// A projection that stores one scale per expert is NVFP4 and one that
    /// stores none is MXFP8: the pack states the format by that tensor.
    fn format(&self) -> PackedExpertFormat {
        if self.per_expert_scale.is_some() {
            PackedExpertFormat::NVFP4
        } else {
            PackedExpertFormat::MXFP8
        }
    }

    pub(crate) fn stack(&self) -> PackedExpertStack<'_> {
        PackedExpertStack {
            quantized_weights: &self.quantized_weights,
            scales: &self.scales,
            per_expert_scale: self.per_expert_scale.as_ref(),
            format: self.format(),
        }
    }

    pub(crate) fn append_arrays<'weights>(&'weights self, arrays: &mut Vec<&'weights MlxArray>) {
        arrays.extend([&self.quantized_weights, &self.scales]);
        arrays.extend(self.per_expert_scale.as_ref());
    }

    pub(crate) fn append_one_expert_views<'weights>(
        &'weights self,
        arrays: &mut Vec<&'weights MlxArray>,
    ) {
        if let Some((w_view, s_view)) = &self.one_expert_views {
            arrays.push(w_view);
            arrays.push(s_view);
        }
    }

    /// Returns the evaluated 1-expert offset-0 views when both the stacked
    /// tensors and their views are row-contiguous in memory.
    pub(crate) fn one_expert_views(&self) -> Option<(&MlxArray, &MlxArray)> {
        let (w_view, s_view) = self.one_expert_views.as_ref()?;
        (self.quantized_weights.is_row_contiguous().unwrap_or(false)
            && self.scales.is_row_contiguous().unwrap_or(false)
            && w_view.is_row_contiguous().unwrap_or(false)
            && s_view.is_row_contiguous().unwrap_or(false))
        .then_some((w_view, s_view))
    }

    pub(crate) fn retained(&self) -> Result<Self, MlxRuntimeError> {
        let one_expert_views = match &self.one_expert_views {
            Some((w_view, s_view)) => Some((w_view.retain()?, s_view.retain()?)),
            None => None,
        };
        Ok(Self {
            quantized_weights: self.quantized_weights.retain()?,
            scales: self.scales.retain()?,
            per_expert_scale: self
                .per_expert_scale
                .as_ref()
                .map(MlxArray::retain)
                .transpose()?,
            one_expert_views,
        })
    }

    /// The same projection over the next arrays of `arrays`, taken in the
    /// order `append_arrays` lists them: a scale per expert only where this
    /// projection keeps one.
    pub(super) fn over_arrays(
        &self,
        arrays: &mut impl Iterator<Item = MlxArray>,
    ) -> Result<Self, MlxRuntimeError> {
        let (Some(quantized_weights), Some(scales)) = (arrays.next(), arrays.next()) else {
            return Err(forward_error(
                "an expert page was given fewer arrays than it holds",
            ));
        };
        let per_expert_scale = match &self.per_expert_scale {
            Some(_) => Some(arrays.next().ok_or_else(|| {
                forward_error("an expert page was given fewer arrays than it holds")
            })?),
            None => None,
        };
        Ok(Self {
            quantized_weights,
            scales,
            per_expert_scale,
            one_expert_views: None,
        })
    }
}

fn build_single_expert_slice_views(
    runtime: &runtime_integration::MlxRuntime,
    quantized_weights: &MlxArray,
    scales: &MlxArray,
) -> Result<Option<(MlxArray, MlxArray)>, MlxRuntimeError> {
    let w_shape = quantized_weights.shape();
    let s_shape = scales.shape();
    if w_shape.len() != 3 || s_shape.len() != 3 || w_shape[0] <= 1 || s_shape[0] != w_shape[0] {
        return Ok(None);
    }
    let w_view = runtime.slice(
        quantized_weights,
        &[0, 0, 0],
        &[1, w_shape[1], w_shape[2]],
        &[1, 1, 1],
    )?;
    let s_view = runtime.slice(scales, &[0, 0, 0], &[1, s_shape[1], s_shape[2]], &[1, 1, 1])?;
    Ok(Some((w_view, s_view)))
}
