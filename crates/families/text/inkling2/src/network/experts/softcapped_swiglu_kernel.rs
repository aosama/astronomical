//! First-class Metal kernel for Inkling-2 interleaved softcapped SwiGLU
//! (`astro_family_inkling2_softcapped_swiglu`).

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::pack::ExpertRouting;

#[cfg(target_os = "macos")]
const SWIGLU_THREADS_PER_TG: i32 = 256;

#[cfg(target_os = "macos")]
thread_local! {
    static SWIGLU_KERNEL: std::cell::OnceCell<Option<mlx_bridge::MlxMetalKernel>> =
        const { std::cell::OnceCell::new() };
}

/// Runs single-pass coalesced `softcapped_swiglu` on `[pairs, 1, 2 * width]`
/// when dtype and shape match, returning `Ok(None)` otherwise.
#[cfg(target_os = "macos")]
pub(super) fn try_softcapped_swiglu(
    runtime: &MlxRuntime,
    gate_and_up: &MlxArray,
    routing: &ExpertRouting,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    use mlx_bridge::{MlxDtype, MlxMetalKernelOutput};
    use model_primitives::metal_kernel_template::dtype as dtype_template_argument;

    let dtype = gate_and_up.dtype();
    let shape = gate_and_up.shape();
    let is_supported = matches!(
        dtype,
        MlxDtype::BFloat16 | MlxDtype::Float16 | MlxDtype::Float32
    ) && shape.len() == 3
        && shape[2] > 0
        && shape[2] % 2 == 0;
    if !is_supported {
        return Ok(None);
    }
    let out_width = shape[2] / 2;
    let total_elements = shape[0].saturating_mul(shape[1]).saturating_mul(out_width);
    if total_elements <= 0 {
        return Ok(None);
    }
    crate::metal_kernels::with_cached_metal_kernel(
        &SWIGLU_KERNEL,
        &crate::metal_kernels::ASTRO_FAMILY_INKLING2_SOFTCAPPED_SWIGLU,
        |kernel| {
            let gate_cap = runtime.array_from_f32(&[routing.gate_softcap], &[])?;
            let up_cap = runtime.array_from_f32(&[routing.up_softcap], &[])?;
            let grid_x = ((total_elements + SWIGLU_THREADS_PER_TG - 1) / SWIGLU_THREADS_PER_TG)
                * SWIGLU_THREADS_PER_TG;
            let outputs = runtime.apply_metal_kernel(
                kernel,
                &[gate_and_up, &gate_cap, &up_cap],
                &[MlxMetalKernelOutput::new(
                    vec![shape[0], shape[1], out_width],
                    dtype,
                )],
                [grid_x, 1, 1],
                [SWIGLU_THREADS_PER_TG, 1, 1],
                &[dtype_template_argument("T", dtype)],
            )?;
            Ok(outputs.into_iter().next())
        },
    )
}

#[cfg(not(target_os = "macos"))]
pub(super) fn try_softcapped_swiglu(
    _runtime: &MlxRuntime,
    _gate_and_up: &MlxArray,
    _routing: &ExpertRouting,
) -> Result<Option<MlxArray>, MlxRuntimeError> {
    Ok(None)
}

#[cfg(test)]
#[path = "softcapped_swiglu_kernel_tests.rs"]
mod softcapped_swiglu_kernel_tests;
