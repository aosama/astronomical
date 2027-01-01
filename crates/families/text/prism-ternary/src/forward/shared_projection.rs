//! Shared activation wrapper across sibling projections (such as `gate`+`up`,
//! `q`+`k`+`v`, or DeltaNet `qkv`+`z`) so one signed Hadamard rotation and one
//! fused rotation+group_sum `ProjectionInput` serve all siblings (#3177).

use std::cell::RefCell;
use std::rc::Rc;

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::row_batched_matmul::{
    PlainRegisterOrderedInputCache, ProjectionInput, RegisterOrderedFormat, RegisterOrderedWeight,
};
use text_generation::execution_error::TextExecutionError;

use super::model::{PrismTernaryModel, fused_projection_error};
use crate::rotation::HadamardRotation;
use crate::weights::{
    HadamardRotatedRegisterOrderedWeights, PrismProjection, PrismProjectionStorage,
    register_order::projection_error,
};

type RotatedCacheEntry = (usize, RegisterOrderedFormat, MlxDtype, ProjectionInput);

pub struct SharedRotatedProjectionSource<'model> {
    model: &'model PrismTernaryModel,
    activations: &'model MlxArray,
    rotated_input: RefCell<Option<(usize, MlxArray)>>,
    prepared_rotated: RefCell<Option<RotatedCacheEntry>>,
    plain_cache: PlainRegisterOrderedInputCache,
}

impl<'model> SharedRotatedProjectionSource<'model> {
    pub fn new(model: &'model PrismTernaryModel, activations: &'model MlxArray) -> Self {
        Self {
            model,
            activations,
            rotated_input: RefCell::new(None),
            prepared_rotated: RefCell::new(None),
            plain_cache: PlainRegisterOrderedInputCache::new(),
        }
    }

    pub fn project(&self, projection: &PrismProjection) -> Result<MlxArray, TextExecutionError> {
        match &projection.storage {
            PrismProjectionStorage::HadamardRotated(rotated) => {
                let rotated_rows = self.rotated_for(&rotated.rotation)?;
                self.model.affine_linear(&rotated_rows, &rotated.weights)
            }
            PrismProjectionStorage::HadamardRotatedRegisterOrdered(rotated) => {
                self.project_rotated_register_ordered(rotated)
            }
            PrismProjectionStorage::Bound(bound) => {
                self.model.affine_linear(self.activations, bound)
            }
            PrismProjectionStorage::RegisterOrdered(converted) => {
                self.project_plain_register_ordered(converted)
            }
            PrismProjectionStorage::FusedIntoParent => Err(fused_projection_error()),
        }
    }

    fn project_plain_register_ordered(
        &self,
        weight: &RegisterOrderedWeight,
    ) -> Result<MlxArray, TextExecutionError> {
        let kernels = self.model.kernels.register_ordered_kernels.as_ref().ok_or(
            TextExecutionError::InvalidInput {
                description: "register-ordered Prism projection requires declared kernels",
            },
        )?;
        self.plain_cache
            .project(&self.model.runtime, kernels, self.activations, weight)
            .map_err(projection_error)
    }

    fn project_rotated_register_ordered(
        &self,
        rotated: &HadamardRotatedRegisterOrderedWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let key = (
            Rc::as_ptr(&rotated.rotation) as usize,
            rotated.weight.format,
            rotated.weight.parameter_dtype,
        );
        if let Some((ptr, fmt, dtype, prepared)) = self.prepared_rotated.borrow().as_ref()
            && (*ptr, *fmt, *dtype) == key
        {
            return self
                .model
                .register_ordered_prepared_linear(prepared, &rotated.weight);
        }
        if let Some(prepared) = self.model.prepare_fused_rotated_projection_input(
            self.activations,
            &rotated.rotation,
            rotated.weight.format,
            rotated.weight.parameter_dtype,
        )? {
            let output = self
                .model
                .register_ordered_prepared_linear(&prepared, &rotated.weight)?;
            *self.prepared_rotated.borrow_mut() = Some((key.0, key.1, key.2, prepared));
            return Ok(output);
        }
        let rotated_rows = self.rotated_for(&rotated.rotation)?;
        self.model
            .register_ordered_linear(&rotated_rows, &rotated.weight)
    }

    fn rotated_for(&self, rotation: &Rc<HadamardRotation>) -> Result<MlxArray, TextExecutionError> {
        let ptr = Rc::as_ptr(rotation) as usize;
        if let Some((stored_ptr, rotated)) = self.rotated_input.borrow().as_ref()
            && *stored_ptr == ptr
        {
            return Ok(rotated.retain()?);
        }
        let rotated = self.model.rotate_activations(rotation, self.activations)?;
        let array = rotated.into_activations();
        *self.rotated_input.borrow_mut() = Some((ptr, array.retain()?));
        Ok(array)
    }
}
