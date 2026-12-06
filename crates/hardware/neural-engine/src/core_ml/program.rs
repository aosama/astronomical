//! A prefill projection or whole MLP chain loaded into Core ML with a chosen
//! set of compute units, and Apple's own report of where it was placed.
//!
//! Backed directly by [`CoreMlGraphProgram`] over the single-feature
//! `activations` -> `projected` interface (issue #2999), so interface checks,
//! surface-backing verification, and ARC handle ownership live in one bridge.

use std::path::Path;
use std::time::Instant;

use super::compute_units::{CoreMlComputeUnits, LayerPlacement, layer_placement_from_graph_report};
use super::error::CoreMlProgramError;
use super::graph_program::CoreMlGraphProgram;
use crate::documents::model_interface::single_projection_interface;
use crate::program_shape::ProgramShape;

const COMPUTE_PLAN_UNAVAILABLE_REASON: &str = "compute plans need macOS 14.4";

pub struct CoreMlProgram {
    pub(super) graph_program: CoreMlGraphProgram,
    pub(super) shape: ProgramShape,
    placement: LayerPlacement,
    placement_seconds: f64,
}

impl std::fmt::Debug for CoreMlProgram {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CoreMlProgram")
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

impl CoreMlProgram {
    /// Loads a written `.mlpackage` or a compiled `.mlmodelc` for
    /// `compute_units`. Compilation happens inside Core ML, so no developer tools
    /// are needed at run time. Files at a compiled model's path stay where they are
    /// when this program is released.
    pub fn load_from_path(
        model_path: &Path,
        shape: ProgramShape,
        compute_units: CoreMlComputeUnits,
    ) -> Result<Self, CoreMlProgramError> {
        Self::load(model_path, shape, compute_units, true)
    }

    /// Loads a program whose placement the caller proved on an earlier load, without
    /// asking Core ML for a compute plan again. [`Self::placement`] then reports an
    /// unknown placement, so this is only for a program with a record of that proof.
    pub fn load_from_path_without_placement_check(
        model_path: &Path,
        shape: ProgramShape,
        compute_units: CoreMlComputeUnits,
    ) -> Result<Self, CoreMlProgramError> {
        Self::load(model_path, shape, compute_units, false)
    }

    fn load(
        model_path: &Path,
        shape: ProgramShape,
        compute_units: CoreMlComputeUnits,
        checks_placement: bool,
    ) -> Result<Self, CoreMlProgramError> {
        let interface = single_projection_interface(shape);
        let mut graph_program = CoreMlGraphProgram::load(model_path, interface, compute_units)?;
        let (placement, placement_seconds) = if checks_placement {
            measure_layer_placement(&mut graph_program)?
        } else {
            (LayerPlacement::unknown(), 0.0)
        };
        Ok(Self {
            graph_program,
            shape,
            placement,
            placement_seconds,
        })
    }

    #[must_use]
    pub fn token_count(&self) -> usize {
        self.shape.token_count()
    }

    #[must_use]
    pub fn output_channel_count(&self) -> usize {
        self.shape.output_channels()
    }

    #[must_use]
    pub fn shape(&self) -> ProgramShape {
        self.shape
    }

    /// Seconds Core ML spent creating the model, and then planning its placement.
    #[must_use]
    pub fn load_phase_seconds(&self) -> (f64, f64) {
        (
            self.graph_program.load_phase_seconds().model_load_seconds,
            self.placement_seconds,
        )
    }

    #[must_use]
    pub fn placement(&self) -> LayerPlacement {
        self.placement
    }
}

fn measure_layer_placement(
    graph_program: &mut CoreMlGraphProgram,
) -> Result<(LayerPlacement, f64), CoreMlProgramError> {
    let placement_started_at = Instant::now();
    match graph_program.placement_report() {
        Ok(report) => Ok((
            layer_placement_from_graph_report(&report),
            placement_started_at.elapsed().as_secs_f64(),
        )),
        // Before macOS 14.4 there is no compute plan, so placement stays unknown;
        // callers that need proof of Neural Engine placement refuse an unknown verdict.
        Err(CoreMlProgramError::PlacementReport(reason))
            if reason == COMPUTE_PLAN_UNAVAILABLE_REASON =>
        {
            Ok((LayerPlacement::unknown(), 0.0))
        }
        Err(CoreMlProgramError::PlacementReport(reason)) => Err(CoreMlProgramError::Load(reason)),
        Err(other_error) => Err(other_error),
    }
}

#[cfg(test)]
#[path = "program_tests.rs"]
mod tests;
