#[cfg(feature = "direct-mlx")]
pub mod hadamard_rotation;
#[cfg(feature = "direct-mlx")]
pub mod prism_hadamard_probes;
#[cfg(feature = "direct-mlx")]
pub mod signed_rotation_kernel;

#[cfg(feature = "direct-mlx")]
pub use hadamard_rotation::{HadamardRotation, RotatedActivations};
#[cfg(feature = "direct-mlx")]
pub use prism_hadamard_probes::{
    PRISM_HADAMARD_SIGNED_ROTATION, PrismHadamardSignedRotationProbe, capability_probes,
    worker_process_kernel_capabilities,
};
#[cfg(feature = "direct-mlx")]
pub use signed_rotation_kernel::{
    FusedRotationGroupSumLayout, SignedRotationKernels, apply_signed_rotation,
    apply_signed_rotation_with_group_sums, is_signed_rotation_eligible,
    is_signed_rotation_group_sum_eligible, signed_rotation_group_sum_kernel,
    signed_rotation_kernel,
};
