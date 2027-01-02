//! Serving preparation helpers for candidate-selector and convolution weights.

use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::drafter_linear::DrafterLinear;
use super::drafter_weights::{
    CandidateSelectorWeights, DrafterLayerWeights, LayerConvolutionWeights,
};

impl CandidateSelectorWeights {
    /// Quantizes the hidden projection; the codebooks stay as bound.
    pub(super) fn quantize_projection(
        &mut self,
        runtime: &MlxRuntime,
        use_register_order: bool,
    ) -> Result<(), MlxRuntimeError> {
        self.hidden_projection
            .quantize_in_place(runtime, use_register_order)
    }

    /// Quantizes both the hidden projection and large selector codebooks (8-bit
    /// group-64 affine packing) for serving.
    pub(super) fn prepare_for_serving(
        &mut self,
        runtime: &MlxRuntime,
        use_register_order: bool,
    ) -> Result<(), MlxRuntimeError> {
        self.quantize_projection(runtime, use_register_order)?;
        self.predecessor_codebook
            .quantize_to_8bit_in_place(runtime)?;
        self.successor_codebook.quantize_to_8bit_in_place(runtime)
    }

    /// Moves both Q8 codebooks into host memory and drops their GPU arrays.
    pub(super) fn move_codebooks_to_host(
        &mut self,
        runtime: &MlxRuntime,
    ) -> Result<(), MlxRuntimeError> {
        self.predecessor_codebook
            .move_to_host_q8_in_place(runtime)?;
        self.successor_codebook.move_to_host_q8_in_place(runtime)
    }

    /// Returns `true` when both selector codebooks reside in host memory.
    #[must_use]
    pub fn uses_host_codebooks(&self) -> bool {
        self.predecessor_codebook.as_host_q8().is_some()
            && self.successor_codebook.as_host_q8().is_some()
    }
}

impl LayerConvolutionWeights {
    /// Quantizes both convolutions' kernel predictions; the fixed kernels
    /// stay as the checkpoint holds them.
    pub(super) fn quantize_kernel_projections(
        &mut self,
        runtime: &MlxRuntime,
        use_register_order: bool,
    ) -> Result<(), MlxRuntimeError> {
        self.attention
            .kernel_projection
            .quantize_in_place(runtime, use_register_order)?;
        self.mlp
            .kernel_projection
            .quantize_in_place(runtime, use_register_order)
    }
}

impl DrafterLayerWeights {
    pub(super) fn quantize_linears(
        &mut self,
        runtime: &MlxRuntime,
        use_register_order: bool,
    ) -> Result<(), MlxRuntimeError> {
        for linear in [
            &mut self.query_projection,
            &mut self.key_projection,
            &mut self.value_projection,
            &mut self.output_projection,
            &mut self.gate_projection,
            &mut self.up_projection,
            &mut self.down_projection,
        ] {
            linear.quantize_in_place(runtime, use_register_order)?;
        }
        if let Some(convolutions) = self.convolutions.as_mut() {
            convolutions.quantize_kernel_projections(runtime, use_register_order)?;
        }
        Ok(())
    }

    pub(super) fn prepare_for_serving(
        &mut self,
        runtime: &MlxRuntime,
        use_register_order: bool,
    ) -> Result<(), MlxRuntimeError> {
        if self.key_value_projection.is_none() {
            self.key_value_projection = DrafterLinear::fuse_siblings(
                runtime,
                &mut self.key_projection,
                &mut self.value_projection,
                use_register_order,
            )?;
        }
        if self.gate_up_projection.is_none() {
            self.gate_up_projection = DrafterLinear::fuse_siblings(
                runtime,
                &mut self.gate_projection,
                &mut self.up_projection,
                use_register_order,
            )?;
        }
        for linear in [
            &mut self.query_projection,
            &mut self.output_projection,
            &mut self.down_projection,
        ] {
            linear.quantize_in_place(runtime, use_register_order)?;
        }
        if self.key_value_projection.is_none() {
            self.key_projection
                .quantize_in_place(runtime, use_register_order)?;
            self.value_projection
                .quantize_in_place(runtime, use_register_order)?;
        }
        if self.gate_up_projection.is_none() {
            self.gate_projection
                .quantize_in_place(runtime, use_register_order)?;
            self.up_projection
                .quantize_in_place(runtime, use_register_order)?;
        }
        if let Some(convolutions) = self.convolutions.as_mut() {
            convolutions.quantize_kernel_projections(runtime, use_register_order)?;
        }
        Ok(())
    }
}
