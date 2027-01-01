//! Thin Qwen 3.5 adapter pairing `model-primitives`'s generic fused
//! QK-Norm+RoPE+gate kernels with Qwen4's ANE channel-major `Mixer OUT` kernels.

use std::ops::Deref;

use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen3_5_core::model_math::norms_and_rope::mixer_out_channel_major_kernels::MixerOutChannelMajorKernels;
pub use model_primitives::fused_norm_rope_gate::{
    FusedQkvGateLayout, FusedQkvNormRopeGateOutput, FusedQkvNormRopeRequest,
};

/// Pre-declared fused Metal kernels owned by `Qwen3_5ModelBase`.
///
/// Dereferences directly to `model_primitives`'s generic kernel bundle so
/// callers invoke the shared QK-Norm+RoPE+gate launchers without duplicated
/// forwarding wrappers.
#[derive(Debug)]
pub struct FusedNormRopeAndGateKernels {
    primitive: model_primitives::fused_norm_rope_gate::FusedNormRopeAndGateKernels,
    mixer_out_channel_major: MixerOutChannelMajorKernels,
}

impl Deref for FusedNormRopeAndGateKernels {
    type Target = model_primitives::fused_norm_rope_gate::FusedNormRopeAndGateKernels;

    fn deref(&self) -> &Self::Target {
        &self.primitive
    }
}

impl FusedNormRopeAndGateKernels {
    pub fn declare_with_mixer_out(
        runtime: &MlxRuntime,
        rms_norm_epsilon: f32,
        rope_base: f32,
    ) -> Result<Self, MlxRuntimeError> {
        let primitive =
            model_primitives::fused_norm_rope_gate::FusedNormRopeAndGateKernels::declare(
                runtime,
                rms_norm_epsilon,
                rope_base,
            )?;
        let mixer_out_channel_major = MixerOutChannelMajorKernels::declare(runtime)?;
        Ok(Self {
            primitive,
            mixer_out_channel_major,
        })
    }

    /// Exposes the pre-declared channel-major fp16 Metal kernels used by ANE
    /// `Mixer OUT` Thermal Offload Mode (#3661).
    pub fn mixer_out_channel_major_kernels(&self) -> Option<&MixerOutChannelMajorKernels> {
        self.primitive
            .is_metal_available()
            .then_some(&self.mixer_out_channel_major)
    }
}
