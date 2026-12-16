//! Pre-allocated unified-memory MLX physical slabs for the global cross-layer
//! exact-LRU sparse `astro_decoder_state_cache` pool.
//!
//! Allocating the pool slabs once at sizing and hydrating missed slots in place
//! through `runtime_integration::evaluated_array_storage_mut` avoids per-step
//! `mlx_buffer_cache` growth and graph-rebuilding churn during long decode.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, RetainedEvaluatedArray, evaluated_array_storage_mut};

use super::types::{ColdBlockFetch, SparseKvPoolError};

/// Physical layout of one block slot inside [`SparseKvPoolSlabs`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparseKvSlabLayout {
    /// Separate K and V slabs shaped `[pool_slot_count, kv_heads, tokens_per_block, head_dim]`.
    /// Each cold block payload stores `[K bytes | V bytes]` contiguously.
    SeparateKeyValue {
        kv_heads: i32,
        tokens_per_block: i32,
        head_dim: i32,
        dtype: MlxDtype,
    },
    /// Separate K and V slabs with distinct trailing widths (used by asymmetric
    /// quantized `astro_decoder_state_cache` formats such as `K8V5`, where
    /// packed K and V `UInt8` byte widths differ per token).
    AsymmetricKeyValue {
        kv_heads: i32,
        tokens_per_block: i32,
        key_width: i32,
        value_width: i32,
        dtype: MlxDtype,
    },
    /// Single shared-KV slab shaped `[pool_slot_count, tokens_per_block, shared_dim]`
    /// (for Design 3 shared-KV MQA models where K and V share one payload buffer).
    SharedRoPeSplit {
        tokens_per_block: i32,
        shared_dim: i32,
        dtype: MlxDtype,
    },
}

impl SparseKvSlabLayout {
    /// Exact byte size of one physical block slot across all tensors in this layout.
    pub fn block_payload_bytes(&self) -> Result<usize, SparseKvPoolError> {
        let key_bytes = self.key_tensor_slot_bytes()?;
        let value_bytes = self.value_tensor_slot_bytes()?;
        key_bytes
            .checked_add(value_bytes)
            .ok_or(SparseKvPoolError::InvalidSlabGeometry {
                description: "sparse KV block byte count overflowed",
            })
    }

    /// Exact byte size of the primary (K or shared) tensor slot.
    pub fn key_tensor_slot_bytes(&self) -> Result<usize, SparseKvPoolError> {
        self.tensor_slot_bytes(false)
    }

    /// Exact byte size of the secondary (V) tensor slot, or `0` for shared slabs.
    pub fn value_tensor_slot_bytes(&self) -> Result<usize, SparseKvPoolError> {
        self.tensor_slot_bytes(true)
    }

    fn tensor_slot_bytes(&self, is_value: bool) -> Result<usize, SparseKvPoolError> {
        let element_bytes = dtype_byte_width(self.dtype())?;
        match *self {
            Self::SeparateKeyValue {
                kv_heads,
                tokens_per_block,
                head_dim,
                ..
            } => checked_product(&[kv_heads, tokens_per_block, head_dim], element_bytes),
            Self::AsymmetricKeyValue {
                kv_heads,
                tokens_per_block,
                key_width,
                value_width,
                ..
            } => {
                let width = if is_value { value_width } else { key_width };
                checked_product(&[kv_heads, tokens_per_block, width], element_bytes)
            }
            Self::SharedRoPeSplit { .. } if is_value => Ok(0),
            Self::SharedRoPeSplit {
                tokens_per_block,
                shared_dim,
                ..
            } => checked_product(&[tokens_per_block, shared_dim], element_bytes),
        }
    }

    /// Exact byte size of one half (K or V) in `SeparateKeyValue` layout, or
    /// the whole slot in `SharedRoPeSplit` layout.
    pub fn per_tensor_slot_bytes(&self) -> Result<usize, SparseKvPoolError> {
        self.key_tensor_slot_bytes()
    }

    #[must_use]
    pub const fn dtype(&self) -> MlxDtype {
        match *self {
            Self::SeparateKeyValue { dtype, .. }
            | Self::AsymmetricKeyValue { dtype, .. }
            | Self::SharedRoPeSplit { dtype, .. } => dtype,
        }
    }
}

/// Pre-allocated MLX tensors backing the global cross-layer sparse KV pool.
pub struct SparseKvPoolSlabs {
    layout: SparseKvSlabLayout,
    pool_slot_count: usize,
    key_tensor_slot_bytes: usize,
    value_tensor_slot_bytes: usize,
    block_payload_bytes: usize,
    primary_slab: MlxArray,
    secondary_value_slab: Option<MlxArray>,
}

impl SparseKvPoolSlabs {
    /// Pre-allocates and evaluates the global pool slabs once so decode causes
    /// zero `mlx_buffer_cache` reallocations.
    pub fn allocate(
        runtime: &MlxRuntime,
        pool_slot_count: usize,
        layout: SparseKvSlabLayout,
    ) -> Result<Self, SparseKvPoolError> {
        if pool_slot_count == 0 {
            return Err(SparseKvPoolError::ZeroPoolCapacity);
        }
        let slot_count_i32 =
            i32::try_from(pool_slot_count).map_err(|_| SparseKvPoolError::InvalidSlabGeometry {
                description: "pool slot count exceeds i32",
            })?;
        let key_tensor_slot_bytes = layout.key_tensor_slot_bytes()?;
        let value_tensor_slot_bytes = layout.value_tensor_slot_bytes()?;
        let block_payload_bytes = layout.block_payload_bytes()?;
        let (primary_slab, secondary_value_slab) = match layout {
            SparseKvSlabLayout::SeparateKeyValue {
                kv_heads,
                tokens_per_block,
                head_dim,
                dtype,
            } => allocate_separate_kv_slabs(
                runtime,
                [slot_count_i32, kv_heads, tokens_per_block, head_dim],
                [slot_count_i32, kv_heads, tokens_per_block, head_dim],
                dtype,
            )?,
            SparseKvSlabLayout::AsymmetricKeyValue {
                kv_heads,
                tokens_per_block,
                key_width,
                value_width,
                dtype,
            } => allocate_separate_kv_slabs(
                runtime,
                [slot_count_i32, kv_heads, tokens_per_block, key_width],
                [slot_count_i32, kv_heads, tokens_per_block, value_width],
                dtype,
            )?,
            SparseKvSlabLayout::SharedRoPeSplit {
                tokens_per_block,
                shared_dim,
                dtype,
            } => {
                let shape = [slot_count_i32, tokens_per_block, shared_dim];
                let shared_slab = runtime.zeros(&shape, dtype).map_err(|err| {
                    SparseKvPoolError::MlxSlabFailure {
                        operation: "allocate shared sparse KV pool slab",
                        description: err.to_string(),
                    }
                })?;
                runtime.evaluate_arrays(&[&shared_slab]).map_err(|err| {
                    SparseKvPoolError::MlxSlabFailure {
                        operation: "evaluate shared sparse KV pool slab",
                        description: err.to_string(),
                    }
                })?;
                (shared_slab, None)
            }
        };
        Ok(Self {
            layout,
            pool_slot_count,
            key_tensor_slot_bytes,
            value_tensor_slot_bytes,
            block_payload_bytes,
            primary_slab,
            secondary_value_slab,
        })
    }

    #[must_use]
    pub const fn layout(&self) -> SparseKvSlabLayout {
        self.layout
    }

    #[must_use]
    pub const fn pool_slot_count(&self) -> usize {
        self.pool_slot_count
    }

    #[must_use]
    pub const fn block_payload_bytes(&self) -> usize {
        self.block_payload_bytes
    }

    #[must_use]
    pub fn key_pool(&self) -> &MlxArray {
        &self.primary_slab
    }

    #[must_use]
    pub fn value_pool(&self) -> Option<&MlxArray> {
        self.secondary_value_slab.as_ref()
    }

    /// Unified-memory bytes owned by these pool slabs under `astro_decoder_state_cache`.
    #[must_use]
    pub fn payload_byte_count(&self) -> u64 {
        let primary_bytes = self.primary_slab.byte_count() as u64;
        let secondary_bytes = self
            .secondary_value_slab
            .as_ref()
            .map_or(0, |slab| slab.byte_count() as u64);
        primary_bytes.saturating_add(secondary_bytes)
    }

    /// Synchronizes the GPU stream once and writes every hydrated cold block
    /// directly into its reserved unified-memory slot without allocating MLX arrays.
    ///
    /// Returns immediately with zero GPU synchronization when `misses` is empty.
    pub fn install_completed_misses(
        &mut self,
        runtime: &MlxRuntime,
        misses: &[ColdBlockFetch],
        hydrated_block_slices: &[&[u8]],
    ) -> Result<(), SparseKvPoolError> {
        if misses.len() != hydrated_block_slices.len() {
            return Err(SparseKvPoolError::FetchSliceCountMismatch {
                fetch_count: misses.len(),
                slice_count: hydrated_block_slices.len(),
            });
        }
        if misses.is_empty() {
            return Ok(());
        }
        // Validate every slot and payload length before touching GPU storage so
        // an error never leaves partially written pool slots.
        for (cold_fetch, block_bytes) in misses.iter().zip(hydrated_block_slices.iter()) {
            self.validate_slot_write(cold_fetch.physical_slot_id, block_bytes.len())?;
        }
        // Soundness requirement of `evaluated_array_storage_mut`: wait for any
        // queued Metal kernels reading `primary_slab` / `secondary_value_slab`
        // before overwriting evicted slots in unified memory.
        runtime
            .synchronize_gpu_stream()
            .map_err(|err| SparseKvPoolError::MlxSlabFailure {
                operation: "synchronize GPU before hydrating sparse KV slots",
                description: err.to_string(),
            })?;
        self.copy_blocks_into_slabs(misses, hydrated_block_slices)
    }

    /// Writes a single newly completed block payload into `physical_slot_id`.
    pub fn write_single_block(
        &mut self,
        runtime: &MlxRuntime,
        physical_slot_id: u32,
        block_bytes: &[u8],
    ) -> Result<(), SparseKvPoolError> {
        let single_fetch = [ColdBlockFetch {
            block_key: super::types::SparseKvBlockKey {
                request_generation: 0,
                layer_index: 0,
                block_id: 0,
            },
            physical_slot_id,
        }];
        self.install_completed_misses(runtime, &single_fetch, &[block_bytes])
    }

    /// Extracts one contiguous `[K bytes | V bytes]` host payload from an
    /// evaluated `[1, kv_heads, tokens_per_block, head_dim]` K/V block pair.
    pub fn extract_separate_kv_block_bytes(
        runtime: &MlxRuntime,
        key_block: &MlxArray,
        value_block: &MlxArray,
    ) -> Result<Vec<u8>, SparseKvPoolError> {
        runtime
            .evaluate_arrays(&[key_block, value_block])
            .map_err(|err| SparseKvPoolError::MlxSlabFailure {
                operation: "evaluate completed sparse KV block",
                description: err.to_string(),
            })?;
        let key_storage = RetainedEvaluatedArray::retain_from(key_block).map_err(|err| {
            SparseKvPoolError::MlxSlabFailure {
                operation: "retain contiguous sparse key block",
                description: err.to_string(),
            }
        })?;
        let value_storage = RetainedEvaluatedArray::retain_from(value_block).map_err(|err| {
            SparseKvPoolError::MlxSlabFailure {
                operation: "retain contiguous sparse value block",
                description: err.to_string(),
            }
        })?;
        let key_bytes = key_storage.as_bytes();
        let value_bytes = value_storage.as_bytes();
        let mut combined_payload = Vec::with_capacity(key_bytes.len() + value_bytes.len());
        combined_payload.extend_from_slice(key_bytes);
        combined_payload.extend_from_slice(value_bytes);
        Ok(combined_payload)
    }

    fn validate_slot_write(
        &self,
        physical_slot_id: u32,
        actual_bytes: usize,
    ) -> Result<(), SparseKvPoolError> {
        if (physical_slot_id as usize) >= self.pool_slot_count {
            return Err(SparseKvPoolError::SlotOutOfBounds {
                physical_slot_id,
                pool_capacity_slots: self.pool_slot_count,
            });
        }
        if actual_bytes != self.block_payload_bytes {
            return Err(SparseKvPoolError::PayloadSizeMismatch {
                actual_bytes,
                expected_bytes: self.block_payload_bytes,
            });
        }
        Ok(())
    }

    fn copy_blocks_into_slabs(
        &mut self,
        misses: &[ColdBlockFetch],
        hydrated_block_slices: &[&[u8]],
    ) -> Result<(), SparseKvPoolError> {
        let key_slot_bytes = self.key_tensor_slot_bytes;
        let value_slot_bytes = self.value_tensor_slot_bytes;
        let primary_bytes = evaluated_array_storage_mut(&mut self.primary_slab).map_err(|err| {
            SparseKvPoolError::MlxSlabFailure {
                operation: "borrow sparse key pool storage",
                description: err.to_string(),
            }
        })?;
        match self.secondary_value_slab.as_mut() {
            Some(value_slab) => {
                let secondary_bytes = evaluated_array_storage_mut(value_slab).map_err(|err| {
                    SparseKvPoolError::MlxSlabFailure {
                        operation: "borrow sparse value pool storage",
                        description: err.to_string(),
                    }
                })?;
                for (cold_fetch, block_bytes) in misses.iter().zip(hydrated_block_slices.iter()) {
                    let slot = cold_fetch.physical_slot_id as usize;
                    let key_offset = slot * key_slot_bytes;
                    let value_offset = slot * value_slot_bytes;
                    primary_bytes[key_offset..key_offset + key_slot_bytes]
                        .copy_from_slice(&block_bytes[..key_slot_bytes]);
                    secondary_bytes[value_offset..value_offset + value_slot_bytes]
                        .copy_from_slice(&block_bytes[key_slot_bytes..]);
                }
            }
            None => {
                for (cold_fetch, block_bytes) in misses.iter().zip(hydrated_block_slices.iter()) {
                    let slot_offset = (cold_fetch.physical_slot_id as usize) * key_slot_bytes;
                    let slot_end = slot_offset + key_slot_bytes;
                    primary_bytes[slot_offset..slot_end].copy_from_slice(block_bytes);
                }
            }
        }
        Ok(())
    }
}

fn allocate_separate_kv_slabs(
    runtime: &MlxRuntime,
    key_shape: [i32; 4],
    value_shape: [i32; 4],
    dtype: MlxDtype,
) -> Result<(MlxArray, Option<MlxArray>), SparseKvPoolError> {
    let key_slab =
        runtime
            .zeros(&key_shape, dtype)
            .map_err(|err| SparseKvPoolError::MlxSlabFailure {
                operation: "allocate sparse key pool slab",
                description: err.to_string(),
            })?;
    let value_slab =
        runtime
            .zeros(&value_shape, dtype)
            .map_err(|err| SparseKvPoolError::MlxSlabFailure {
                operation: "allocate sparse value pool slab",
                description: err.to_string(),
            })?;
    runtime
        .evaluate_arrays(&[&key_slab, &value_slab])
        .map_err(|err| SparseKvPoolError::MlxSlabFailure {
            operation: "evaluate sparse K/V pool slabs",
            description: err.to_string(),
        })?;
    Ok((key_slab, Some(value_slab)))
}

fn dtype_byte_width(dtype: MlxDtype) -> Result<usize, SparseKvPoolError> {
    match dtype {
        MlxDtype::BFloat16 | MlxDtype::Float16 => Ok(2),
        MlxDtype::Float32 => Ok(4),
        MlxDtype::UInt8 | MlxDtype::Int8 => Ok(1),
        _ => Err(SparseKvPoolError::InvalidSlabGeometry {
            description: "unsupported sparse KV pool dtype",
        }),
    }
}

fn checked_product(dims: &[i32], element_bytes: usize) -> Result<usize, SparseKvPoolError> {
    let mut product = element_bytes;
    for &dim in dims {
        if dim <= 0 {
            return Err(SparseKvPoolError::InvalidSlabGeometry {
                description: "slab dimensions must be positive",
            });
        }
        let dim_usize =
            usize::try_from(dim).map_err(|_| SparseKvPoolError::InvalidSlabGeometry {
                description: "slab dimension conversion failed",
            })?;
        product = product
            .checked_mul(dim_usize)
            .ok_or(SparseKvPoolError::InvalidSlabGeometry {
                description: "slab byte product overflowed",
            })?;
    }
    Ok(product)
}
