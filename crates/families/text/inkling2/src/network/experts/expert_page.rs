//! A layer's experts as an `astro_expert_cache` table holds them: the two
//! packed projections, an expert a row.

use std::collections::HashMap;

use engine_core::expert_paging::{ExpertSlotPage, ExpertWeightPage};
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntimeError;

use super::packed_experts::PackedExperts;
use crate::network::forward_error;
use crate::network::weight_arrays::byte_count_of;

/// The pack's names for a layer's two expert projections.
pub(super) const GATE_AND_UP_PROJECTION: &str = "gate_up_proj";
pub(super) const DOWN_PROJECTION: &str = "down_proj";

#[derive(Debug)]
pub(crate) struct ExpertPage {
    /// The projection that produces each expert's gate and up rows.
    pub(crate) gate_and_up: PackedExperts,
    /// The projection that brings the activated rows back to hidden size.
    pub(crate) down: PackedExperts,
}

impl ExpertPage {
    /// The page of tensors read from the SSD, named `<projection>.<tensor>`.
    pub(super) fn from_read_tensors(
        mut read_tensors: HashMap<String, MlxArray>,
    ) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            gate_and_up: PackedExperts::from_read_tensors(
                &mut read_tensors,
                GATE_AND_UP_PROJECTION,
            )?,
            down: PackedExperts::from_read_tensors(&mut read_tensors, DOWN_PROJECTION)?,
        })
    }

    pub(super) fn arrays(&self) -> Vec<&MlxArray> {
        let mut arrays = Vec::new();
        self.gate_and_up.append_arrays(&mut arrays);
        self.down.append_arrays(&mut arrays);
        arrays
    }

    pub(super) fn view_arrays(&self) -> Vec<&MlxArray> {
        let mut arrays = Vec::new();
        self.gate_and_up.append_one_expert_views(&mut arrays);
        self.down.append_one_expert_views(&mut arrays);
        arrays
    }

    pub(super) fn retained_with_views(&self) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            gate_and_up: self.gate_and_up.retained()?,
            down: self.down.retained()?,
        })
    }
}

impl ExpertWeightPage for ExpertPage {
    fn resident_payload_byte_count(&self) -> u64 {
        byte_count_of(&self.arrays())
    }
}

impl ExpertSlotPage for ExpertPage {
    fn append_page_arrays<'page>(&'page self, arrays: &mut Vec<&'page MlxArray>) {
        self.gate_and_up.append_arrays(arrays);
        self.down.append_arrays(arrays);
    }

    fn with_page_arrays(&self, arrays: Vec<MlxArray>) -> Result<Self, MlxRuntimeError> {
        let mut arrays = arrays.into_iter();
        let page = Self {
            gate_and_up: self.gate_and_up.over_arrays(&mut arrays)?,
            down: self.down.over_arrays(&mut arrays)?,
        };
        match arrays.next() {
            None => Ok(page),
            Some(_) => Err(forward_error(
                "an expert page was given more arrays than it holds",
            )),
        }
    }

    /// Experts reach a table by being copied from a page read from the SSD;
    /// reading them straight into slots is not built for this family yet.
    fn can_be_filled_from_storage(&self) -> bool {
        false
    }
}
