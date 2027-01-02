//! Build-script-generated declarations and shared launcher helper for Metal
//! kernels owned by `inkling2`.

include!(concat!(env!("OUT_DIR"), "/metal_kernels.rs"));

#[cfg(target_os = "macos")]
use std::cell::OnceCell;
#[cfg(target_os = "macos")]
use std::thread::LocalKey;

#[cfg(target_os = "macos")]
use metal_kernel_declarations::MetalKernelSource;
#[cfg(target_os = "macos")]
use mlx_bridge::MlxMetalKernel;
#[cfg(target_os = "macos")]
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
#[cfg(target_os = "macos")]
use runtime_integration::MlxRuntimeError;

/// Runs `launch` with a thread-local cached [`MlxMetalKernel`], returning
/// `Ok(None)` if the Metal kernel cannot be declared on the active host.
#[cfg(target_os = "macos")]
pub(crate) fn with_cached_metal_kernel<R>(
    cache: &'static LocalKey<OnceCell<Option<MlxMetalKernel>>>,
    declaration: &MetalKernelSource,
    launch: impl FnOnce(&MlxMetalKernel) -> Result<Option<R>, MlxRuntimeError>,
) -> Result<Option<R>, MlxRuntimeError> {
    cache.with(|cell| {
        let Some(kernel) = cell
            .get_or_init(|| declare_metal_kernel(declaration, &[]).ok())
            .as_ref()
        else {
            return Ok(None);
        };
        launch(kernel)
    })
}
