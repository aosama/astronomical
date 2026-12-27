//! Host access to the storage of an array MLX has already evaluated.
//!
//! On Apple silicon an MLX array's storage is memory the processor and the
//! graphics processor share. A reader that writes bytes into that storage
//! puts them exactly where a later kernel reads them, with no copy and no
//! array built to carry them. Measured on a five-expert page read from
//! storage: 0.89 ms straight into a table's storage, against 0.99 ms through
//! MLX's loader plus 0.45 ms to copy the page into the table
//! (`cargo measure fetching-layer-stages`), and a pass over the rows costs
//! the same either way.

use mlx_bridge::{MlxArray, MlxDtype};

use crate::{MlxRuntime, MlxRuntimeError};

const CREATE_ARRAY_FROM_RAW_BYTES_OPERATION: &str = "create an MLX array from raw bytes";
const ALLOCATE_DETACHED_UINT8_SLAB_OPERATION: &str = "allocate a detached MLX uint8 slab";

/// Allocates `slot_count` zero-initialized, evaluated, detached `UInt8` MLX
/// buffers of `byte_count` bytes each in a single GPU evaluation.
///
/// The returned buffers own row-contiguous unified-memory storage ready for
/// host writes through [`evaluated_array_storage_mut`] and zero-copy typed
/// views via `slice` + `view` + `reshape`.
pub fn allocate_detached_uint8_slabs(
    runtime: &MlxRuntime,
    slot_count: usize,
    byte_count: usize,
) -> Result<Vec<MlxArray>, MlxRuntimeError> {
    if slot_count == 0 {
        return Ok(Vec::new());
    }
    let byte_count_i32 =
        i32::try_from(byte_count).map_err(|_| MlxRuntimeError::RuntimeOperation {
            operation: ALLOCATE_DETACHED_UINT8_SLAB_OPERATION,
            description: "slab byte count exceeds the MLX int32 shape range".to_owned(),
        })?;
    if byte_count_i32 <= 0 {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: ALLOCATE_DETACHED_UINT8_SLAB_OPERATION,
            description: "slab byte count must be positive".to_owned(),
        });
    }
    let mut slabs = Vec::with_capacity(slot_count);
    for _ in 0..slot_count {
        slabs.push(runtime.zeros(&[byte_count_i32], MlxDtype::UInt8)?);
    }
    let slab_refs: Vec<&MlxArray> = slabs.iter().collect();
    runtime.evaluate_arrays(&slab_refs)?;
    for slab in slab_refs {
        mlx_c_fork::detach_array(slab).map_err(|error| MlxRuntimeError::RuntimeOperation {
            operation: ALLOCATE_DETACHED_UINT8_SLAB_OPERATION,
            description: error.to_string(),
        })?;
    }
    Ok(slabs)
}

/// Copies raw little-endian bytes laid out in row-major order into a new owned,
/// already-evaluated MLX array of `shape` and `dtype`.
///
/// Unlike loading through MLX's SafeTensors reader, this constructs an
/// evaluated array directly on the host with zero CPU-stream primitives and
/// zero GPU-CPU cross-stream waits.
///
/// # Errors
/// Fails when any dimension is negative, the shape overflows `usize` or
/// MLX-C's rank limit, `bytes.len()` does not equal `elements * sizeof(dtype)`,
/// or MLX rejects the allocation.
pub fn array_from_raw_bytes(
    bytes: &[u8],
    shape: &[i32],
    dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    let expected_byte_count = validated_raw_byte_count(shape, dtype)?;
    if bytes.len() != expected_byte_count {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: CREATE_ARRAY_FROM_RAW_BYTES_OPERATION,
            description: format!(
                "raw byte count {} does not match shape {:?} with dtype {:?} (expected {} bytes)",
                bytes.len(),
                shape,
                dtype,
                expected_byte_count
            ),
        });
    }
    let dimension_count =
        i32::try_from(shape.len()).map_err(|_| MlxRuntimeError::RuntimeOperation {
            operation: CREATE_ARRAY_FROM_RAW_BYTES_OPERATION,
            description: "array rank exceeds the C API integer range".to_owned(),
        })?;
    // SAFETY: `bytes` and `shape` stay borrowed for this copying constructor,
    // their lengths were validated against `dtype`'s byte width, and the
    // returned handle is immediately transferred into RAII ownership below.
    let raw_array = unsafe {
        mlx_bridge::raw::mlx_array_new_data(
            bytes.as_ptr().cast(),
            shape.as_ptr(),
            dimension_count,
            dtype.to_raw(),
        )
    };
    let mut owned_array = MlxArray::empty();
    if !raw_array.ctx.is_null() {
        // SAFETY: `owned_array` is a valid empty RAII handle and `raw_array` is
        // a newly allocated MLX array whose reference is copied and released.
        let set_status =
            unsafe { mlx_bridge::raw::mlx_array_set(owned_array.raw_mut(), raw_array) };
        unsafe { mlx_bridge::raw::mlx_array_free(raw_array) };
        crate::mlx_runtime::check_status(set_status, CREATE_ARRAY_FROM_RAW_BYTES_OPERATION)?;
    }
    owned_array
        .require_populated(CREATE_ARRAY_FROM_RAW_BYTES_OPERATION)
        .map_err(MlxRuntimeError::from)?;
    Ok(owned_array)
}

fn validated_raw_byte_count(shape: &[i32], dtype: MlxDtype) -> Result<usize, MlxRuntimeError> {
    let element_count = shape
        .iter()
        .try_fold(1_usize, |product, &dimension| {
            let dimension = usize::try_from(dimension).ok()?;
            product.checked_mul(dimension)
        })
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation: CREATE_ARRAY_FROM_RAW_BYTES_OPERATION,
            description: "array dimensions must be nonnegative and not overflow usize".to_owned(),
        })?;
    element_count
        .checked_mul(dtype_element_byte_size(dtype))
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation: CREATE_ARRAY_FROM_RAW_BYTES_OPERATION,
            description: "array byte count overflows usize".to_owned(),
        })
}

const fn dtype_element_byte_size(dtype: MlxDtype) -> usize {
    match dtype {
        MlxDtype::Bool | MlxDtype::UInt8 | MlxDtype::Int8 => 1,
        MlxDtype::UInt16 | MlxDtype::Int16 | MlxDtype::Float16 | MlxDtype::BFloat16 => 2,
        MlxDtype::UInt32 | MlxDtype::Int32 | MlxDtype::Float32 => 4,
        MlxDtype::UInt64 | MlxDtype::Int64 | MlxDtype::Float64 | MlxDtype::Complex64 => 8,
    }
}

/// The bytes of `array`'s own storage, for writing from the host.
///
/// MLX treats an array as immutable, so this is sound only as bookkeeping
/// the caller keeps: write while no graph that reads the array is waiting to
/// be evaluated and no kernel that reads it is running, or that reader sees
/// some bytes from before the write and some from after. Arrays that share
/// this storage (a retained reference, a slice) see the written bytes, which
/// is the point.
///
/// # Errors
/// Fails when the array cannot be evaluated, or when it is a view into
/// another array's storage: its bytes would then not be its rows in order.
pub fn evaluated_array_storage_mut(array: &mut MlxArray) -> Result<&mut [u8], MlxRuntimeError> {
    let is_row_contiguous = array.is_row_contiguous().map_err(MlxRuntimeError::from)?;
    if !is_row_contiguous {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "borrow evaluated array storage",
            description: "the array is a view and does not own contiguous storage".to_owned(),
        });
    }
    let storage_byte_count = array.byte_count();
    // SAFETY: the array is populated and evaluated (the contiguity query
    // evaluates it), so MLX returns the address of `byte_count` bytes that
    // live as long as the array, which the exclusive borrow outlives.
    let storage_address = unsafe { mlx_bridge::raw::mlx_array_data_uint8(*array.raw_mut()) };
    if storage_address.is_null() {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "borrow evaluated array storage",
            description: "MLX returned no storage for an evaluated array".to_owned(),
        });
    }
    // SAFETY: as above; the slice covers exactly the array's storage and the
    // exclusive borrow of the array keeps any other Rust access out.
    Ok(unsafe { std::slice::from_raw_parts_mut(storage_address.cast_mut(), storage_byte_count) })
}

/// An evaluated, row-contiguous MLX array held read-only so background reader
/// callbacks (such as MLX's CPU stream) can copy resident expert rows directly
/// from RAM instead of re-reading them from storage.
pub struct RetainedEvaluatedArray {
    _retained_array: MlxArray,
    storage_address: *const u8,
    storage_byte_count: usize,
}

// SAFETY: `RetainedEvaluatedArray` only exposes immutable read access to an
// already-evaluated contiguous buffer, and MLX's underlying `mlx_array_free`
// reference count decrement is thread-safe. Callers guarantee no in-place
// mutation occurs while this read-only handle is alive.
unsafe impl Send for RetainedEvaluatedArray {}
// SAFETY: as above; shared references only read immutable bytes.
unsafe impl Sync for RetainedEvaluatedArray {}

impl RetainedEvaluatedArray {
    /// Retains a reference to `array`, verifying that it is evaluated and
    /// owns contiguous row-major storage.
    pub fn retain_from(array: &MlxArray) -> Result<Self, MlxRuntimeError> {
        let retained_array = array.retain().map_err(MlxRuntimeError::from)?;
        let is_row_contiguous = retained_array
            .is_row_contiguous()
            .map_err(MlxRuntimeError::from)?;
        if !is_row_contiguous {
            return Err(MlxRuntimeError::RuntimeOperation {
                operation: "retain evaluated array storage",
                description: "the array is a view and does not own contiguous storage".to_owned(),
            });
        }
        let storage_byte_count = retained_array.byte_count();
        // SAFETY: `retained_array` is evaluated and row-contiguous, so MLX
        // returns a live pointer to `storage_byte_count` bytes valid for the
        // lifetime of `_retained_array`.
        let storage_address =
            unsafe { mlx_bridge::raw::mlx_array_data_uint8(retained_array.raw()) };
        if storage_address.is_null() {
            return Err(MlxRuntimeError::RuntimeOperation {
                operation: "retain evaluated array storage",
                description: "MLX returned no storage for an evaluated array".to_owned(),
            });
        }
        Ok(Self {
            _retained_array: retained_array,
            storage_address,
            storage_byte_count,
        })
    }

    /// Creates a cheap retained handle to the same underlying evaluated array.
    #[must_use]
    pub fn retain_from_shared(&self) -> Self {
        let retained_array = self
            ._retained_array
            .retain()
            .expect("retaining an already-validated evaluated array handle cannot fail");
        Self {
            _retained_array: retained_array,
            storage_address: self.storage_address,
            storage_byte_count: self.storage_byte_count,
        }
    }

    /// Read-only view of the retained array's contiguous bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `storage_address` points to `storage_byte_count` bytes kept
        // alive by `_retained_array` for `&self`.
        unsafe { std::slice::from_raw_parts(self.storage_address, self.storage_byte_count) }
    }
}
