//! Which devices Core ML may use, and where it reports having placed a model.

use super::graph_placement::GraphPlacementReport;

/// The devices Core ML may schedule on (`MLComputeUnits`). There is no
/// "Neural Engine only" setting; excluding the GPU is how a GPU fallback is
/// kept from passing as a Neural Engine result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreMlComputeUnits {
    CpuOnly,
    CpuAndGpu,
    CpuAndNeuralEngine,
}

impl CoreMlComputeUnits {
    pub(super) fn native_code(self) -> i32 {
        match self {
            Self::CpuOnly => 0,
            Self::CpuAndGpu => 1,
            Self::CpuAndNeuralEngine => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputePlacement {
    Unknown,
    Cpu,
    Gpu,
    NeuralEngine,
}

/// `MLComputePlan`'s verdict for a projection or MLP program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerPlacement {
    pub preferred: ComputePlacement,
    pub neural_engine_supported: bool,
    pub gpu_supported: bool,
    pub cpu_supported: bool,
    /// Across the whole ML Program, not only the verdict's convolution.
    pub operations_off_neural_engine: i32,
}

impl LayerPlacement {
    /// Verdict when placement was skipped or the host macOS predates `MLComputePlan`.
    #[must_use]
    pub const fn unknown() -> Self {
        Self {
            preferred: ComputePlacement::Unknown,
            neural_engine_supported: false,
            gpu_supported: false,
            cpu_supported: false,
            operations_off_neural_engine: 0,
        }
    }
}

/// Derives a projection/MLP's summary placement verdict from a full graph
/// placement report: the first convolution supplies the device verdict, and
/// every working operation contributes to `operations_off_neural_engine`.
pub(super) fn layer_placement_from_graph_report(report: &GraphPlacementReport) -> LayerPlacement {
    let operations_off_neural_engine = report.operations_off_neural_engine().len() as i32;
    for operation in &report.operations {
        if operation.operator_name == "conv" || operation.operator_name.ends_with(".conv") {
            return LayerPlacement {
                preferred: operation.placement,
                neural_engine_supported: operation.is_neural_engine_supported,
                gpu_supported: operation.is_gpu_supported,
                cpu_supported: operation.is_cpu_supported,
                operations_off_neural_engine,
            };
        }
    }
    LayerPlacement {
        operations_off_neural_engine,
        ..LayerPlacement::unknown()
    }
}

#[cfg(test)]
#[path = "compute_units_tests.rs"]
mod tests;
