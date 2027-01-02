//! Passing data between MLX and a loaded program: the activation reorder on
//! the GPU, the host copy into the input surface, and the output surface back
//! into MLX.
//!
//! This is the crate's only MLX-facing code, and it holds the raw MLX calls so
//! that serving, which denies unsafe code, can stay safe.

// Bridges MLX C array storage pointers and locked Core ML IOSurfaces.
#![allow(unsafe_code)]

use std::ffi::c_void;

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxCError, MlxDtype, raw};
use thiserror::Error;

use crate::core_ml::{CoreMlGraphProgram, CoreMlProgram, CoreMlProgramError, LockedOutputSurface};

#[derive(Debug, Error)]
pub enum MlxHandOffError {
    #[error(transparent)]
    Mlx(#[from] MlxCError),
    #[error(transparent)]
    Program(#[from] CoreMlProgramError),
    #[error("the prepared activations are not row-contiguous fp16")]
    PreparedActivationsNotContiguous,
    #[error("the output surface pads its rows, so it cannot be read as one array")]
    PaddedOutputSurface,
    #[error("MLX did not accept the output surface as an array")]
    SurfaceArrayRejected,
}

impl MlxHandOffError {
    /// Whether this came from MLX rather than the program. An allocation can fail near
    /// the memory ceiling with every program healthy.
    #[must_use]
    pub const fn is_from_mlx(&self) -> bool {
        matches!(self, Self::Mlx(_))
    }
}

/// How the output surface reaches MLX; the journeys compare the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputHandOff {
    ZeroCopySurface,
    CopiedSurface,
}

/// Which axis of `[1, tokens, channels]` the two engines divided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitAxis {
    Tokens,
    Channels,
}

impl SplitAxis {
    const fn merged_axis(self) -> i32 {
        match self {
            Self::Tokens => 1,
            Self::Channels => 2,
        }
    }
}

/// `[1, tokens, channels]` becomes lazy row-contiguous `[channels, tokens]`
/// fp16, the input surface's layout.
///
/// A transpose alone only changes strides, and neither `reshape` nor a cast
/// rewrites strided storage, so a host copy would read tokens in the wrong
/// order. Concatenating two halves is what forces MLX to allocate and fill
/// one row-contiguous buffer, on the GPU, where the reorder is cheapest.
pub fn channel_major_fp16(
    context: &MlxBindingsContext,
    token_major_activations: &MlxArray,
) -> Result<MlxArray, MlxCError> {
    let token_major_shape = token_major_activations.shape();
    let token_count = token_major_shape[1];
    let channel_count = token_major_shape[2];
    let half_precision = context.astype(token_major_activations, MlxDtype::Float16)?;
    let channels_first = context.transpose_axes(&half_precision, &[2, 0, 1])?;
    let strided = context.reshape(&channels_first, &[channel_count, token_count])?;
    let middle_channel = channel_count / 2;
    let first_half = context.slice(&strided, &[0, 0], &[middle_channel, token_count], &[1, 1])?;
    let second_half = context.slice(
        &strided,
        &[middle_channel, 0],
        &[channel_count, token_count],
        &[1, 1],
    )?;
    context.concatenate_axis(&[&first_half, &second_half], 0)
}

/// Strides are signed: a reversed view reports a negative stride (-1 on the last axis,
/// minus the row length on the first), so neither equality below holds and the view is
/// refused instead of being copied in the wrong order.
fn is_row_contiguous_fp16(prepared: &MlxArray) -> bool {
    let strides = prepared.strides();
    prepared.dtype() == MlxDtype::Float16
        && strides.len() == 2
        && strides[1] == 1
        && strides[0] == i64::from(prepared.shape()[1])
}

/// Copies evaluated [`channel_major_fp16`] activations into the input surface.
pub fn write_prepared_input(
    prepared: &MlxArray,
    program: &mut CoreMlProgram,
) -> Result<(), MlxHandOffError> {
    if !is_row_contiguous_fp16(prepared) {
        return Err(MlxHandOffError::PreparedActivationsNotContiguous);
    }
    // SAFETY: the check above and the caller's evaluation mean the storage holds
    // `element_count` fp16 values, alive and unchanged for this borrow.
    let fp16_activations =
        unsafe { std::slice::from_raw_parts(float16_storage(prepared), prepared.element_count()) };
    program.write_activations(fp16_activations)?;
    Ok(())
}

/// Copies an evaluated 2D row-contiguous fp16 MLX array (`[channels, width]`)
/// directly into the named input IOSurface of a multi-feature graph program.
pub fn write_graph_input_fp16(
    prepared: &MlxArray,
    program: &mut CoreMlGraphProgram,
    input_name: &str,
) -> Result<(), MlxHandOffError> {
    if !is_row_contiguous_fp16(prepared) {
        return Err(MlxHandOffError::PreparedActivationsNotContiguous);
    }
    // SAFETY: `is_row_contiguous_fp16` and caller evaluation guarantee the
    // buffer holds `element_count()` contiguous fp16 elements for this borrow.
    let fp16_values =
        unsafe { std::slice::from_raw_parts(float16_storage(prepared), prepared.element_count()) };
    program.write_input(input_name, fp16_values)?;
    Ok(())
}

/// Allocates a brand-new row-contiguous MLX buffer containing `source`'s values.
///
/// MLX's `Copy::eval` only shares the input buffer (`out.copy_shared_buffer`),
/// and `Contiguous::eval_gpu` also shares when the input is already contiguous.
/// Slicing along any axis of length >= 2 and concatenating forces `concatenate_gpu`
/// to call `allocator::malloc` and run a single concurrent GPU copy kernel.
/// Returns `Ok(None)` only for single-element arrays where no axis can be split.
fn copy_into_fresh_mlx_buffer(
    context: &MlxBindingsContext,
    source: &MlxArray,
) -> Result<Option<MlxArray>, MlxCError> {
    let shape = source.shape();
    let Some(split_axis) = shape.iter().position(|&extent| extent >= 2) else {
        return Ok(None);
    };
    let rank = shape.len();
    let mid = shape[split_axis] / 2;
    let strides = vec![1_i32; rank];
    let first_start = vec![0_i32; rank];
    let mut first_stop = shape.clone();
    first_stop[split_axis] = mid;
    let mut second_start = vec![0_i32; rank];
    second_start[split_axis] = mid;
    let first_half = context.slice(source, &first_start, &first_stop, &strides)?;
    let second_half = context.slice(source, &second_start, &shape, &strides)?;
    let copied = context.concatenate_axis(&[&first_half, &second_half], split_axis as i32)?;
    Ok(Some(copied))
}

/// Evaluates `borrowed` (derived from `surface_array`) into newly allocated
/// MLX storage in `result_dtype` while keeping `surface_array` alive across
/// evaluation so MLX cannot donate the borrowed IOSurface buffer.
fn materialize_owned_in_dtype(
    context: &MlxBindingsContext,
    surface: &LockedOutputSurface<'_>,
    surface_shape: [i32; 2],
    surface_array: MlxArray,
    borrowed: &MlxArray,
    result_dtype: MlxDtype,
) -> Result<MlxArray, MlxHandOffError> {
    let owned = if result_dtype == MlxDtype::Float16 {
        copy_or_host_fallback(context, surface, surface_shape, borrowed)?
    } else {
        // Different dtype allocates a fresh buffer on GPU in one pass provided
        // `surface_array` stays live across evaluation (preventing buffer
        // donation for same-width `BFloat16`).
        context.astype(borrowed, result_dtype)?
    };
    context.evaluate_arrays(&[&owned])?;
    drop(surface_array);
    Ok(owned)
}

fn copy_or_host_fallback(
    context: &MlxBindingsContext,
    surface: &LockedOutputSurface<'_>,
    surface_shape: [i32; 2],
    borrowed: &MlxArray,
) -> Result<MlxArray, MlxHandOffError> {
    if let Some(copied) = copy_into_fresh_mlx_buffer(context, borrowed)? {
        return Ok(copied);
    }
    // Single-element surface (every axis <= 1): copy via host buffer and keep
    // `borrowed`'s target shape.
    // SAFETY: `surface_shape` matches `surface` and `CopiedSurface` copies immediately.
    let host_copied =
        unsafe { surface_as_array(surface, surface_shape, OutputHandOff::CopiedSurface)? };
    Ok(context.reshape(&host_copied, &borrowed.shape())?)
}

/// Reads the named `[channels, width]` output IOSurface of a graph program into
/// an owned MLX array in `result_dtype`, releasing the surface lock before return.
pub fn graph_output_as_channel_major(
    context: &MlxBindingsContext,
    program: &CoreMlGraphProgram,
    output_name: &str,
    result_dtype: MlxDtype,
    output_hand_off: OutputHandOff,
) -> Result<MlxArray, MlxHandOffError> {
    let surface = program.lock_output_surface(output_name)?;
    let surface_shape = [surface.channel_count() as i32, surface.width() as i32];
    if result_dtype == MlxDtype::Float16 && output_hand_off == OutputHandOff::CopiedSurface {
        // SAFETY: `CopiedSurface` copies via `mlx_array_new_data` into fresh
        // MLX-owned storage immediately while `surface` is locked.
        return unsafe { surface_as_array(&surface, surface_shape, OutputHandOff::CopiedSurface) };
    }
    // SAFETY: `surface_shape` matches `surface`, and `materialize_owned_in_dtype`
    // evaluates into fresh MLX storage before `surface_array` and `surface` drop.
    let surface_array = unsafe { surface_as_array(&surface, surface_shape, output_hand_off)? };
    let borrowed = surface_array.retain()?;
    materialize_owned_in_dtype(
        context,
        &surface,
        surface_shape,
        surface_array,
        &borrowed,
        result_dtype,
    )
}

/// The address of an evaluated float16 array's storage, as raw 16-bit values.
///
/// MLX-C declares its float16 data accessor for ARM only. Elsewhere the
/// unsigned 16-bit accessor returns the same storage address without any
/// conversion, so both read exactly the bytes MLX holds.
///
/// # Safety
///
/// The array must be evaluated and hold float16 values.
unsafe fn float16_storage(float16_array: &MlxArray) -> *const u16 {
    // SAFETY: the caller guarantees an evaluated float16 array; the accessor
    // only returns the address of its storage.
    #[cfg(target_arch = "aarch64")]
    let storage_address = unsafe { raw::mlx_array_data_float16(float16_array.raw()).cast::<u16>() };
    // SAFETY: as above; `data<uint16_t>` reinterprets the same storage.
    #[cfg(not(target_arch = "aarch64"))]
    let storage_address = unsafe { raw::mlx_array_data_uint16(float16_array.raw()) };
    storage_address
}

/// The surface outlives the array, so MLX has nothing to free here.
unsafe extern "C" fn keep_surface_owned_by_program(_unused_payload: *mut c_void) {}

/// The locked output surface as a `surface_shape` fp16 MLX array.
///
/// # Safety
/// For [`OutputHandOff::ZeroCopySurface`] the array borrows the surface, so it
/// must be evaluated into other storage or dropped before `surface` drops, and
/// `surface_shape` must match the surface's `[channels, tokens]`.
pub unsafe fn surface_as_array(
    surface: &LockedOutputSurface<'_>,
    surface_shape: [i32; 2],
    output_hand_off: OutputHandOff,
) -> Result<MlxArray, MlxHandOffError> {
    let fp16_values = surface
        .contiguous_fp16_values()
        .ok_or(MlxHandOffError::PaddedOutputSurface)?;
    // SAFETY: the guard keeps the surface mapped, the caller vouches for the
    // shape, and the new handle moves into an owner below. MLX falls back to
    // copying if Metal refuses the mapping.
    unsafe {
        let new_handle = match output_hand_off {
            OutputHandOff::ZeroCopySurface => raw::mlx_array_new_data_managed_payload(
                fp16_values.cast_mut().cast(),
                surface_shape.as_ptr(),
                2,
                MlxDtype::Float16.to_raw(),
                std::ptr::null_mut(),
                Some(keep_surface_owned_by_program),
            ),
            OutputHandOff::CopiedSurface => raw::mlx_array_new_data(
                fp16_values.cast(),
                surface_shape.as_ptr(),
                2,
                MlxDtype::Float16.to_raw(),
            ),
        };
        let mut owned = MlxArray::from_bool(false);
        let set_status = raw::mlx_array_set(owned.raw_mut(), new_handle);
        raw::mlx_array_free(new_handle);
        if set_status != 0 {
            return Err(MlxHandOffError::SurfaceArrayRejected);
        }
        Ok(owned)
    }
}

/// The program's whole output as an evaluated `[1, tokens, channels]` array in
/// `result_dtype`. Evaluating into newly allocated storage is what frees the
/// surface for the next prediction, because `transpose`, `reshape`, same-dtype
/// `astype`, and MLX `copy` all share the input buffer without allocating.
pub fn surface_as_token_major(
    context: &MlxBindingsContext,
    program: &CoreMlProgram,
    result_dtype: MlxDtype,
    output_hand_off: OutputHandOff,
) -> Result<MlxArray, MlxHandOffError> {
    let token_count = program.token_count() as i32;
    let channel_count = program.output_channel_count() as i32;
    let surface = program.lock_output_surface()?;
    let surface_shape = [channel_count, token_count];
    // SAFETY: the shape is the program's own, and `materialize_owned_in_dtype`
    // evaluates into fresh storage before `surface_array` and `surface` drop.
    let surface_array = unsafe { surface_as_array(&surface, surface_shape, output_hand_off)? };
    let tokens_first = context.transpose_axes(&surface_array, &[1, 0])?;
    let batched = context.reshape(&tokens_first, &[1, token_count, channel_count])?;
    materialize_owned_in_dtype(
        context,
        &surface,
        surface_shape,
        surface_array,
        &batched,
        result_dtype,
    )
}

/// Joins the program's output before `gpu_slice` along `split_axis`, as an
/// evaluated `[1, tokens, channels]` array in `gpu_slice`'s dtype.
///
/// Evaluating here is what makes the surface free for the next prediction: the
/// concatenation fills its own storage, so the result borrows nothing.
pub fn merge_surface_with_gpu_slice(
    context: &MlxBindingsContext,
    program: &CoreMlProgram,
    gpu_slice: &MlxArray,
    split_axis: SplitAxis,
    output_hand_off: OutputHandOff,
) -> Result<MlxArray, MlxHandOffError> {
    let token_count = program.token_count() as i32;
    let channel_count = program.output_channel_count() as i32;
    let surface = program.lock_output_surface()?;
    // SAFETY: the shape is the program's own, and `merged` is evaluated into
    // its own storage below while `surface` is still alive; the borrowing array
    // and the lazy graph above it drop before the guard does.
    let surface_array =
        unsafe { surface_as_array(&surface, [channel_count, token_count], output_hand_off)? };
    let tokens_first = context.transpose_axes(&surface_array, &[1, 0])?;
    let batched = context.reshape(&tokens_first, &[1, token_count, channel_count])?;
    let converted = context.astype(&batched, gpu_slice.dtype())?;
    let merged = context.concatenate_axis(&[&converted, gpu_slice], split_axis.merged_axis())?;
    context.evaluate_arrays(&[&merged])?;
    Ok(merged)
}

/// Converts `[1, tile_count * tile_width, channels]` into lazy row-contiguous
/// `[tile_count, channels, tile_width]` fp16 so a single GPU evaluation feeds
/// `tile_count` consecutive ANE tiles via contiguous slice copies without
/// per-tile GPU barriers (issue #3661).
pub fn channel_major_tiles_fp16(
    context: &MlxBindingsContext,
    token_major_activations: &MlxArray,
    tile_width: i32,
) -> Result<MlxArray, MlxCError> {
    let shape = token_major_activations.shape();
    let token_count = shape[1];
    let channel_count = shape[2];
    let tile_count = token_count / tile_width;
    let half_precision = context.astype(token_major_activations, MlxDtype::Float16)?;
    let tiled = context.reshape(&half_precision, &[tile_count, tile_width, channel_count])?;
    let transposed = context.transpose_axes(&tiled, &[0, 2, 1])?;
    // Concatenating two halves along the channel axis materializes contiguous
    // `[tile_count, channel_count, tile_width]` fp16 storage on GPU in one pass.
    let middle_channel = channel_count / 2;
    let first_half = context.slice(
        &transposed,
        &[0, 0, 0],
        &[tile_count, middle_channel, tile_width],
        &[1, 1, 1],
    )?;
    let second_half = context.slice(
        &transposed,
        &[0, middle_channel, 0],
        &[tile_count, channel_count, tile_width],
        &[1, 1, 1],
    )?;
    context.concatenate_axis(&[&first_half, &second_half], 1)
}

/// Validates that `prepared_tiles` is evaluated row-contiguous fp16 holding at
/// least `tile_count` leading `[channels, tile_width]` tiles (`[available_tiles,
/// channels, tile_width]` with `available_tiles >= tile_count`, or
/// `[channels, tile_width]` when `tile_count == 1`) and returns its leading
/// `tile_count * channels * tile_width` contiguous `u16` prefix.
///
/// Allowing `available_tiles > tile_count` lets fused hyper-connection ANE tile
/// emission (`lane_mixing_read_ane_tiles`) produce all span tiles in one pass
/// while Roofline Token-Split hands only the leading `tile_count` tiles to ANE
/// without an extra GPU slice-copy launch.
pub fn evaluated_fp16_tile_slice(
    prepared_tiles: &MlxArray,
    tile_count: usize,
    channels: usize,
    tile_width: usize,
) -> Result<&[u16], MlxHandOffError> {
    let Some(prefix_element_count) =
        validated_fp16_tile_prefix_elements(prepared_tiles, tile_count, channels, tile_width)
    else {
        return Err(MlxHandOffError::PreparedActivationsNotContiguous);
    };
    // SAFETY: `validated_fp16_tile_prefix_elements` verified contiguous fp16
    // storage of at least `prefix_element_count` elements, and the caller
    // evaluated `prepared_tiles`.
    Ok(
        unsafe {
            std::slice::from_raw_parts(float16_storage(prepared_tiles), prefix_element_count)
        },
    )
}

fn validated_fp16_tile_prefix_elements(
    prepared: &MlxArray,
    requested_tile_count: usize,
    channels: usize,
    tile_width: usize,
) -> Option<usize> {
    if prepared.dtype() != MlxDtype::Float16 {
        return None;
    }
    let elements_per_tile = channels.checked_mul(tile_width)?;
    let requested_elements = requested_tile_count.checked_mul(elements_per_tile)?;
    if requested_elements == 0 || requested_elements > prepared.element_count() {
        return None;
    }
    let expected_channels = i32::try_from(channels).ok()?;
    let expected_width = i32::try_from(tile_width).ok()?;
    let shape = prepared.shape();
    let strides = prepared.strides();
    let is_valid_layout = match shape.len() {
        3 => is_contiguous_3d_tile_prefix(
            &shape,
            &strides,
            requested_tile_count,
            expected_channels,
            expected_width,
        ),
        2 => {
            requested_tile_count == 1
                && shape == [expected_channels, expected_width]
                && strides == [i64::from(expected_width), 1]
        }
        _ => false,
    };
    is_valid_layout.then_some(requested_elements)
}

fn is_contiguous_3d_tile_prefix(
    shape: &[i32],
    strides: &[i64],
    requested_tile_count: usize,
    expected_channels: i32,
    expected_width: i32,
) -> bool {
    let Ok(available_tiles) = usize::try_from(shape[0]) else {
        return false;
    };
    let tile_stride = i64::from(expected_channels) * i64::from(expected_width);
    available_tiles >= requested_tile_count
        && shape[1..] == [expected_channels, expected_width]
        && strides == [tile_stride, i64::from(expected_width), 1]
}

/// Uploads `[tile_count, channels, tile_width]` host fp16 tiles into ONE owned
/// MLX buffer and lazily transposes/casts to `[1, tile_count * tile_width, channels]`
/// in `result_dtype` with zero extra GPU synchronization barrier (issue #3661).
pub fn upload_channel_major_tiles_as_token_major(
    context: &MlxBindingsContext,
    channel_major_tiles_fp16: &[u16],
    tile_count: usize,
    channels: usize,
    tile_width: usize,
    result_dtype: MlxDtype,
) -> Result<MlxArray, MlxHandOffError> {
    let expected = tile_count
        .saturating_mul(channels)
        .saturating_mul(tile_width);
    if channel_major_tiles_fp16.len() != expected {
        return Err(MlxHandOffError::PreparedActivationsNotContiguous);
    }
    let shape = [tile_count as i32, channels as i32, tile_width as i32];
    // SAFETY: `mlx_array_new_data` copies `expected * 2` bytes immediately into
    // MLX-owned storage, so `channel_major_tiles_fp16` need only live for this call.
    let fp16_tiles = unsafe {
        let handle = raw::mlx_array_new_data(
            channel_major_tiles_fp16.as_ptr().cast(),
            shape.as_ptr(),
            3,
            MlxDtype::Float16.to_raw(),
        );
        let mut owned = MlxArray::from_bool(false);
        let status = raw::mlx_array_set(owned.raw_mut(), handle);
        raw::mlx_array_free(handle);
        if status != 0 {
            return Err(MlxHandOffError::SurfaceArrayRejected);
        }
        owned
    };
    let tokens_first = context.transpose_axes(&fp16_tiles, &[0, 2, 1])?;
    let total_tokens = (tile_count * tile_width) as i32;
    let token_major_fp16 = context.reshape(&tokens_first, &[1, total_tokens, channels as i32])?;
    if result_dtype == MlxDtype::Float16 {
        return Ok(token_major_fp16);
    }
    Ok(context.astype(&token_major_fp16, result_dtype)?)
}
