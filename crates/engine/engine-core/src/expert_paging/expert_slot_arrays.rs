//! What a table does to one array of any family's page, whose first axis
//! is the expert: make a zeroed array with a slot per expert, and write one
//! expert's row into a slot.
//!
//! `slice_update` donates the destination buffer when the row is uniquely
//! held, so only that expert row is copied instead of the whole array.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// Replaces the leading (expert-axis) dimension of one projection array with
/// `slot_count_i32` zero-filled rows, keeping every other axis and the dtype.
pub fn pad_array_to_warm_capacity(
    runtime: &MlxRuntime,
    streamed_array: &MlxArray,
    slot_count_i32: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let mut warm_shape = streamed_array.shape();
    let Some(expert_axis) = warm_shape.first_mut() else {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "create warm table weights",
            description: "expert weight arrays must have at least one dimension".to_owned(),
        });
    };
    *expert_axis = slot_count_i32;
    Ok(runtime.zeros(&warm_shape, streamed_array.dtype())?)
}

/// Slices one expert row from `source` (axis 0, index `source_row`) and writes
/// it into `slot` of `destination` (axis 0). Uses `slice_update` which donates
/// the destination buffer when row-contiguous and uniquely held, so the write
/// copies only the one expert row instead of the whole tensor.
pub fn write_row_into_slot(
    runtime: &MlxRuntime,
    destination: &MlxArray,
    source: &MlxArray,
    source_row: i32,
    slot: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let destination_shape = destination.shape();
    // One dimension is an array with a single value an expert, such as a
    // scale per expert; the row is then that one value.
    if destination_shape.is_empty() {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "write expert row into slot",
            description: "expert weight arrays must have an expert dimension".to_owned(),
        });
    }
    // Slice the source expert row: [source_row, 0.., 0..] .. [source_row+1, end, end]
    let mut source_starts = vec![0_i32; destination_shape.len()];
    let mut source_stops = destination_shape.clone();
    let source_strides = vec![1_i32; destination_shape.len()];
    source_starts[0] = source_row;
    source_stops[0] = source_row + 1;
    let expert_row = runtime.slice(source, &source_starts, &source_stops, &source_strides)?;
    // Write that row into `slot` of the destination.
    let mut slot_starts = vec![0_i32; destination_shape.len()];
    let mut slot_stops = destination_shape.clone();
    let slot_strides = vec![1_i32; destination_shape.len()];
    slot_starts[0] = slot;
    slot_stops[0] = slot + 1;
    let updated = runtime.slice_update(
        destination,
        &expert_row,
        &slot_starts,
        &slot_stops,
        &slot_strides,
    )?;
    Ok(updated)
}

/// Rebuilds one [`model_primitives::affine_concatenation::OwnedAffineWeights`]
/// from the next array(s) yielded by `arrays`, keeping `template`'s encoding
/// parameters.
pub fn rebuild_owned_affine_from_iter(
    template: &model_primitives::affine_concatenation::OwnedAffineWeights,
    arrays: &mut impl Iterator<Item = MlxArray>,
    wrong_count: fn() -> MlxRuntimeError,
) -> Result<model_primitives::affine_concatenation::OwnedAffineWeights, MlxRuntimeError> {
    use model_primitives::affine_concatenation::OwnedAffineWeights;
    let mut next_array = || arrays.next().ok_or_else(wrong_count);
    Ok(match template {
        OwnedAffineWeights::Unquantized { .. } => OwnedAffineWeights::Unquantized {
            weight: next_array()?,
        },
        OwnedAffineWeights::Quantized {
            quantization_bits,
            quantization_group_size,
            ..
        } => OwnedAffineWeights::Quantized {
            packed_weight: next_array()?,
            quantization_scales: next_array()?,
            quantization_biases: next_array()?,
            quantization_bits: *quantization_bits,
            quantization_group_size: *quantization_group_size,
        },
    })
}

/// Writes one expert row from a quantized `(packed, scales, biases)` source
/// triple into `slot` of the matching destination triple.
pub fn write_quantized_triple_into_slot(
    runtime: &MlxRuntime,
    destination: (&MlxArray, &MlxArray, &MlxArray),
    source: (&MlxArray, &MlxArray, &MlxArray),
    source_row: i32,
    slot: i32,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
    Ok((
        write_row_into_slot(runtime, destination.0, source.0, source_row, slot)?,
        write_row_into_slot(runtime, destination.1, source.1, source_row, slot)?,
        write_row_into_slot(runtime, destination.2, source.2, source_row, slot)?,
    ))
}

/// Generates a uniform affine-weight slot write helper for any two-variant
/// `Unquantized { weight }` / `Quantized { packed_weight, quantization_scales,
/// quantization_biases, quantization_bits, quantization_group_size }` enum.
#[macro_export]
macro_rules! write_affine_slot_projection {
    ($enum_ty:path, $runtime:expr, $dest:expr, $src:expr, $source_row:expr, $slot:expr) => {{
        use $enum_ty as Affine;
        match ($dest, $src) {
            (Affine::Unquantized { weight: dest_w }, Affine::Unquantized { weight: src_w }) => {
                Ok(Affine::Unquantized {
                    weight: $crate::expert_paging::write_row_into_slot(
                        $runtime,
                        dest_w,
                        src_w,
                        $source_row,
                        $slot,
                    )?,
                })
            }
            (
                Affine::Quantized {
                    packed_weight: dp,
                    quantization_scales: ds,
                    quantization_biases: db,
                    quantization_bits,
                    quantization_group_size,
                },
                Affine::Quantized {
                    packed_weight: sp,
                    quantization_scales: ss,
                    quantization_biases: sb,
                    quantization_bits: s_bits,
                    quantization_group_size: s_group,
                },
            ) if quantization_bits == s_bits && quantization_group_size == s_group => {
                let (packed_weight, quantization_scales, quantization_biases) =
                    $crate::expert_paging::write_quantized_triple_into_slot(
                        $runtime,
                        (dp, ds, db),
                        (sp, ss, sb),
                        $source_row,
                        $slot,
                    )?;
                Ok(Affine::Quantized {
                    packed_weight,
                    quantization_scales,
                    quantization_biases,
                    quantization_bits: *quantization_bits,
                    quantization_group_size: *quantization_group_size,
                })
            }
            _ => Err(runtime_integration::MlxRuntimeError::RuntimeOperation {
                operation: "write expert into slot",
                description: "streamed and slot table projections have mismatched quantization"
                    .to_owned(),
            }),
        }
    }};
}

/// Implements [`crate::expert_paging::ExpertSlotPage`] for a 3-projection
/// (`gate_projection`, `up_projection`, `down_projection`,
/// `single_expert_views`) expert-layer page struct.
#[macro_export]
macro_rules! impl_triple_expert_slot_page {
    (
        page = $page_ty:ty,
        prepared = $prepared_ty:ident,
        prepare_views = |$prep_self:ident, $prep_rt:ident| $prep_body:expr,
        rebuild_proj = $rebuild_fn:path,
        retain_proj = $retain_fn:path,
        write_slot = $write_fn:path,
        can_fill = |$fill_self:ident| $fill_body:expr,
        gather = |$gather_self:ident, $gather_rt:ident, $gather_slots:ident| $gather_body:expr,
        wrong_count = $wrong_count_fn:path
    ) => {
        impl $crate::expert_paging::ExpertSlotPage for $page_ty {
            fn append_page_arrays<'page>(
                &'page self,
                arrays: &mut Vec<&'page mlx_bridge::MlxArray>,
            ) {
                self.append_array_references(arrays);
            }

            fn prepare_derived_views(
                &self,
                $prep_rt: &runtime_integration::MlxRuntime,
            ) -> Result<
                Option<Box<dyn $crate::expert_paging::PreparedExpertPageViews>>,
                runtime_integration::MlxRuntimeError,
            > {
                if self.single_expert_views.get().is_some() {
                    return Ok(None);
                }
                let $prep_self = self;
                $prep_body
            }

            fn with_page_arrays(
                &self,
                arrays: Vec<mlx_bridge::MlxArray>,
            ) -> Result<Self, runtime_integration::MlxRuntimeError> {
                let mut iter = arrays.into_iter();
                let page = Self {
                    gate_projection: $rebuild_fn(&self.gate_projection, &mut iter)?,
                    up_projection: $rebuild_fn(&self.up_projection, &mut iter)?,
                    down_projection: $rebuild_fn(&self.down_projection, &mut iter)?,
                    single_expert_views: std::rc::Rc::new(std::cell::OnceCell::new()),
                };
                if iter.next().is_some() {
                    return Err($wrong_count_fn());
                }
                Ok(page)
            }

            fn retained_page(&self) -> Result<Self, runtime_integration::MlxRuntimeError> {
                Ok(Self {
                    gate_projection: $retain_fn(&self.gate_projection)?,
                    up_projection: $retain_fn(&self.up_projection)?,
                    down_projection: $retain_fn(&self.down_projection)?,
                    single_expert_views: std::rc::Rc::clone(&self.single_expert_views),
                })
            }

            fn write_expert_into_slot(
                &mut self,
                runtime: &runtime_integration::MlxRuntime,
                source: &Self,
                source_expert_row: usize,
                slot: usize,
            ) -> Result<(), runtime_integration::MlxRuntimeError> {
                $write_fn(runtime, self, source, source_expert_row, slot)
            }

            fn can_be_filled_from_storage(&self) -> bool {
                let $fill_self = self;
                $fill_body
            }

            fn gather_slots(
                &self,
                $gather_rt: &runtime_integration::MlxRuntime,
                $gather_slots: &[usize],
            ) -> Result<Self, runtime_integration::MlxRuntimeError> {
                let $gather_self = self;
                $gather_body
            }
        }
    };
}

/// Disjoint compact assignment arrays splitting a routed MoE layer between
/// retained `astro_expert_cache` slots and streamed missing expert slots.
pub struct StreamedPageRouteArrays {
    pub retained_page_slot_indices: MlxArray,
    pub retained_scores: MlxArray,
    pub missing_page_slot_indices: MlxArray,
    pub missing_scores: MlxArray,
}

/// Builds disjoint compact device arrays for an `astro_expert_cache` +
/// streamed expert route without copying routed expert ids to the host.
#[allow(clippy::too_many_arguments)]
pub fn build_streamed_page_route_arrays(
    runtime: &MlxRuntime,
    selected_indices: &MlxArray,
    selected_scores: &MlxArray,
    route_partition: &super::ExpertPageRoutePartition,
    retained_manifest: &super::QuantizedExpertPageManifest,
    missing_manifest: &super::QuantizedExpertPageManifest,
    build_operation: &'static str,
    remap_operation: &'static str,
) -> Result<StreamedPageRouteArrays, MlxRuntimeError> {
    let count = validate_expert_route_partition(
        selected_indices,
        selected_scores,
        route_partition,
        build_operation,
    )?;
    let retained_pos = expert_assignment_positions_array(
        runtime,
        &route_partition.retained_assignment_positions,
        build_operation,
    )?;
    let missing_pos = expert_assignment_positions_array(
        runtime,
        &route_partition.missing_assignment_positions,
        build_operation,
    )?;
    let flat_ids = runtime.reshape(selected_indices, &[count])?;
    let flat_scores = runtime.reshape(selected_scores, &[count])?;
    let retained_ids = runtime.take_axis(&flat_ids, &retained_pos, 0)?;
    let retained_scores = runtime.take_axis(&flat_scores, &retained_pos, 0)?;
    let missing_ids = runtime.take_axis(&flat_ids, &missing_pos, 0)?;
    let missing_scores = runtime.take_axis(&flat_scores, &missing_pos, 0)?;
    Ok(StreamedPageRouteArrays {
        retained_page_slot_indices: remap_expert_page_slots(
            runtime,
            &retained_ids,
            &route_partition.retained_expert_ids,
            retained_manifest,
            remap_operation,
        )?,
        retained_scores,
        missing_page_slot_indices: remap_expert_page_slots(
            runtime,
            &missing_ids,
            &route_partition.missing_expert_ids,
            missing_manifest,
            remap_operation,
        )?,
        missing_scores,
    })
}

/// Validates that `route_partition`'s retained and missing sides form a
/// non-empty, disjoint, exact cover of the selected expert assignments.
pub fn validate_expert_route_partition(
    selected_indices: &MlxArray,
    selected_scores: &MlxArray,
    route_partition: &super::ExpertPageRoutePartition,
    operation: &'static str,
) -> Result<i32, MlxRuntimeError> {
    let err = |description: &str| MlxRuntimeError::RuntimeOperation {
        operation,
        description: description.to_owned(),
    };
    let assignment_count = selected_indices.element_count();
    if assignment_count == 0
        || selected_scores.element_count() != assignment_count
        || route_partition.retained_assignment_positions.is_empty()
        || route_partition.missing_assignment_positions.is_empty()
        || route_partition.retained_assignment_positions.len()
            + route_partition.missing_assignment_positions.len()
            != assignment_count
    {
        return Err(err(
            "selected indices, scores, and non-empty route sides must cover the same assignments",
        ));
    }
    let mut is_covered = vec![false; assignment_count];
    for &position in route_partition
        .retained_assignment_positions
        .iter()
        .chain(&route_partition.missing_assignment_positions)
    {
        let Some(slot_covered) = is_covered.get_mut(position) else {
            return Err(err("route assignment position exceeds selected count"));
        };
        if *slot_covered {
            return Err(err("route assignment position appears more than once"));
        }
        *slot_covered = true;
    }
    if is_covered.iter().any(|&covered| !covered) {
        return Err(err(
            "route partition does not cover every selected assignment",
        ));
    }
    i32::try_from(assignment_count).map_err(|_| err("assignment count exceeds i32"))
}

/// Converts host `usize` assignment positions into a 1D `u32` MLX array.
pub fn expert_assignment_positions_array(
    runtime: &MlxRuntime,
    assignment_positions: &[usize],
    operation: &'static str,
) -> Result<MlxArray, MlxRuntimeError> {
    let err = |description: &str| MlxRuntimeError::RuntimeOperation {
        operation,
        description: description.to_owned(),
    };
    let values: Vec<u32> = assignment_positions
        .iter()
        .copied()
        .map(|pos| u32::try_from(pos).map_err(|_| err("expert assignment position exceeds u32")))
        .collect::<Result<Vec<_>, _>>()?;
    let len = i32::try_from(values.len()).map_err(|_| err("assignment count exceeds i32"))?;
    Ok(runtime.array_from_u32(&values, &[len])?)
}

/// Remaps global routed expert ids into page slot indices on-device using
/// `page_manifest.page_slot_by_global_expert_id`.
pub fn remap_expert_page_slots(
    runtime: &MlxRuntime,
    selected_indices: &MlxArray,
    sorted_unique_expert_ids: &[usize],
    page_manifest: &super::QuantizedExpertPageManifest,
    operation: &'static str,
) -> Result<MlxArray, MlxRuntimeError> {
    if sorted_unique_expert_ids.iter().any(|expert_id| {
        page_manifest
            .page_slot_by_global_expert_id
            .get(*expert_id)
            .is_none_or(|slot| *slot == u32::MAX)
    }) {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation,
            description: "a routed expert is absent from the page manifest".to_owned(),
        });
    }
    let capacity =
        i32::try_from(page_manifest.page_slot_by_global_expert_id.len()).map_err(|_| {
            MlxRuntimeError::RuntimeOperation {
                operation,
                description: "expert capacity exceeds i32".to_owned(),
            }
        })?;
    let slot_table =
        runtime.array_from_u32(&page_manifest.page_slot_by_global_expert_id, &[capacity])?;
    Ok(runtime.take_axis(&slot_table, selected_indices, 0)?)
}

/// Writes one expert row from `source` into `slot` of `destination`, rejecting
/// mismatched quantization encodings or bit widths.
pub fn write_owned_affine_row_into_slot(
    runtime: &MlxRuntime,
    destination: &model_primitives::affine_concatenation::OwnedAffineWeights,
    source: &model_primitives::affine_concatenation::OwnedAffineWeights,
    source_row: i32,
    slot: i32,
) -> Result<model_primitives::affine_concatenation::OwnedAffineWeights, MlxRuntimeError> {
    crate::write_affine_slot_projection!(
        model_primitives::affine_concatenation::OwnedAffineWeights,
        runtime,
        destination,
        source,
        source_row,
        slot
    )
}
