//! Qwen3.5 MoE expert-layer page implementing `astro_expert_cache`'s
//! [`ExpertSlotPage`] contract.

use std::cell::OnceCell;
use std::rc::Rc;

use engine_core::expert_paging::{
    ExpertWeightPage, PreparedExpertPageViews, rebuild_owned_affine_from_iter,
    write_owned_affine_row_into_slot,
};
use mlx_bridge::MlxArray;
use model_primitives::moe_decode_gemv::{
    FusedMoeSingleExpertViews, PendingSingleExpertViews, build_single_expert_views,
    prepare_single_expert_view_slices,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::weights::{MoeAffineWeights, quantized_affine_slice, retain_affine_weights};

/// One layer's stacked `[slot, ...]` gate/up/down expert projections with
/// memoized 1-expert offset-0 views for the fused 1..16-row MoE decode kernel.
pub struct Qwen35MoeExpertPage {
    pub gate_projection: MoeAffineWeights,
    pub up_projection: MoeAffineWeights,
    pub down_projection: MoeAffineWeights,
    pub single_expert_views: Rc<OnceCell<Option<FusedMoeSingleExpertViews>>>,
}

impl std::fmt::Debug for Qwen35MoeExpertPage {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Qwen35MoeExpertPage")
            .field(
                "has_single_expert_views",
                &self.single_expert_views.get().is_some(),
            )
            .finish()
    }
}

impl Qwen35MoeExpertPage {
    #[must_use]
    pub fn new(
        gate_projection: MoeAffineWeights,
        up_projection: MoeAffineWeights,
        down_projection: MoeAffineWeights,
    ) -> Self {
        Self {
            gate_projection,
            up_projection,
            down_projection,
            single_expert_views: Rc::new(OnceCell::new()),
        }
    }

    pub fn append_array_references<'page>(&'page self, arrays: &mut Vec<&'page MlxArray>) {
        self.gate_projection.append_array_references(arrays);
        self.up_projection.append_array_references(arrays);
        self.down_projection.append_array_references(arrays);
    }

    pub fn can_fill_from_storage(&self) -> bool {
        [
            &self.gate_projection,
            &self.up_projection,
            &self.down_projection,
        ]
        .into_iter()
        .all(|proj| matches!(proj, MoeAffineWeights::Quantized { .. }))
    }

    /// Returns memoized 1-expert offset-0 views, building and evaluating them
    /// once on first use.
    pub fn retained_single_expert_views(
        &self,
        runtime: &MlxRuntime,
    ) -> Result<Option<&FusedMoeSingleExpertViews>, MlxRuntimeError> {
        if let Some(existing) = self.single_expert_views.get() {
            return Ok(existing.as_ref());
        }
        let Some((gate, up, down)) = affine_triple(self) else {
            let _ = self.single_expert_views.set(None);
            return Ok(None);
        };
        let built = build_single_expert_views(runtime, gate, up, down)?;
        let _ = self.single_expert_views.set(built);
        Ok(self.single_expert_views.get().and_then(Option::as_ref))
    }

    /// Gathers a compact sub-page containing only `slots` in order.
    pub fn select_experts(
        &self,
        runtime: &MlxRuntime,
        slots: &[usize],
    ) -> Result<Self, MlxRuntimeError> {
        let indices_u32: Vec<u32> = slots
            .iter()
            .map(|&slot| {
                u32::try_from(slot).map_err(|_| MlxRuntimeError::RuntimeOperation {
                    operation: "select expert slots",
                    description: "expert slot exceeds u32".to_owned(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let indices = runtime.array_from_u32(&indices_u32, &[indices_u32.len() as i32])?;
        Ok(Self::new(
            take_affine_rows(runtime, &self.gate_projection, &indices)?,
            take_affine_rows(runtime, &self.up_projection, &indices)?,
            take_affine_rows(runtime, &self.down_projection, &indices)?,
        ))
    }
}

struct PreparedMoeViews {
    page: Qwen35MoeExpertPage,
    pending: PendingSingleExpertViews,
}

impl PreparedExpertPageViews for PreparedMoeViews {
    fn append_view_arrays<'views>(&'views self, arrays: &mut Vec<&'views MlxArray>) {
        self.pending.append_view_arrays(arrays);
    }

    fn commit_evaluated_views(self: Box<Self>) -> Result<(), MlxRuntimeError> {
        let Some((gate, up, down)) = affine_triple(&self.page) else {
            let _ = self.page.single_expert_views.set(None);
            return Ok(());
        };
        let evaluated = self.pending.into_evaluated_views(gate, up, down)?;
        let _ = self.page.single_expert_views.set(evaluated);
        Ok(())
    }
}

impl ExpertWeightPage for Qwen35MoeExpertPage {
    fn resident_payload_byte_count(&self) -> u64 {
        let mut arrays = Vec::with_capacity(9);
        self.append_array_references(&mut arrays);
        arrays.into_iter().fold(0_u64, |bytes, array| {
            bytes.saturating_add(u64::try_from(array.byte_count()).unwrap_or(u64::MAX))
        })
    }
}

engine_core::impl_triple_expert_slot_page!(
    page = Qwen35MoeExpertPage,
    prepared = PreparedMoeViews,
    prepare_views = |this, runtime| {
        let Some((gate, up, down)) = affine_triple(this) else {
            let _ = this.single_expert_views.set(None);
            return Ok(None);
        };
        Ok(
            prepare_single_expert_view_slices(runtime, gate, up, down)?.map(|pending| {
                Box::new(PreparedMoeViews {
                    page: this.retained_page().expect("retain page arrays"),
                    pending,
                }) as Box<dyn PreparedExpertPageViews>
            }),
        )
    },
    rebuild_proj = rebuild_projection,
    retain_proj = retain_affine_weights,
    write_slot = write_expert_into_slot,
    can_fill = |this| this.can_fill_from_storage(),
    gather = |this, runtime, slots| this.select_experts(runtime, slots),
    wrong_count = wrong_array_count
);

/// Copies one expert row from `source` into `slot` of `destination`.
pub fn write_expert_into_slot(
    runtime: &MlxRuntime,
    destination: &mut Qwen35MoeExpertPage,
    source: &Qwen35MoeExpertPage,
    source_row: usize,
    slot: usize,
) -> Result<(), MlxRuntimeError> {
    let slot_i32 = i32::try_from(slot).map_err(|_| shape_error("slot index exceeds i32"))?;
    let row_i32 = i32::try_from(source_row).map_err(|_| shape_error("expert row exceeds i32"))?;
    destination.single_expert_views = Rc::new(OnceCell::new());
    destination.gate_projection = write_owned_affine_row_into_slot(
        runtime,
        &destination.gate_projection,
        &source.gate_projection,
        row_i32,
        slot_i32,
    )?;
    destination.up_projection = write_owned_affine_row_into_slot(
        runtime,
        &destination.up_projection,
        &source.up_projection,
        row_i32,
        slot_i32,
    )?;
    destination.down_projection = write_owned_affine_row_into_slot(
        runtime,
        &destination.down_projection,
        &source.down_projection,
        row_i32,
        slot_i32,
    )?;
    Ok(())
}

fn affine_triple(
    page: &Qwen35MoeExpertPage,
) -> Option<(
    model_primitives::affine_concatenation::QuantizedAffineSlice<'_>,
    model_primitives::affine_concatenation::QuantizedAffineSlice<'_>,
    model_primitives::affine_concatenation::QuantizedAffineSlice<'_>,
)> {
    Some((
        quantized_affine_slice(&page.gate_projection)?,
        quantized_affine_slice(&page.up_projection)?,
        quantized_affine_slice(&page.down_projection)?,
    ))
}

fn take_affine_rows(
    runtime: &MlxRuntime,
    projection: &MoeAffineWeights,
    indices: &MlxArray,
) -> Result<MoeAffineWeights, MlxRuntimeError> {
    match projection {
        MoeAffineWeights::Unquantized { weight } => Ok(MoeAffineWeights::Unquantized {
            weight: runtime.take_axis(weight, indices, 0)?,
        }),
        MoeAffineWeights::Quantized {
            packed_weight,
            quantization_scales,
            quantization_biases,
            quantization_bits,
            quantization_group_size,
        } => Ok(MoeAffineWeights::Quantized {
            packed_weight: runtime.take_axis(packed_weight, indices, 0)?,
            quantization_scales: runtime.take_axis(quantization_scales, indices, 0)?,
            quantization_biases: runtime.take_axis(quantization_biases, indices, 0)?,
            quantization_bits: *quantization_bits,
            quantization_group_size: *quantization_group_size,
        }),
    }
}

fn rebuild_projection(
    template: &MoeAffineWeights,
    arrays: &mut impl Iterator<Item = MlxArray>,
) -> Result<MoeAffineWeights, MlxRuntimeError> {
    rebuild_owned_affine_from_iter(template, arrays, wrong_array_count)
}

fn wrong_array_count() -> MlxRuntimeError {
    shape_error("expert page array count does not match projection layout")
}

fn shape_error(description: &str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "update qwen35-moe expert page",
        description: description.to_owned(),
    }
}
