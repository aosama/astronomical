//! Where Core ML placed every working operation of a graph program, read from
//! `MLComputePlan` and named one operation at a time, so an operation that fell
//! off the Neural Engine is named rather than only counted.

use super::compute_units::ComputePlacement;
use super::error::CoreMlProgramError;

/// One operation's preferred device, per-device support flags, and Core ML's
/// estimate of its share of the program's cost (0 to 1).
#[derive(Clone, Debug, PartialEq)]
pub struct OperationPlacement {
    pub placement: ComputePlacement,
    /// Whether the Neural Engine could run it, wherever Core ML preferred to.
    pub is_neural_engine_supported: bool,
    pub is_gpu_supported: bool,
    pub is_cpu_supported: bool,
    pub estimated_cost_share: f64,
    /// The MIL operator, such as `ios18.matmul`.
    pub operator_name: String,
    /// The operation's first output, which names it in the written program.
    pub output_name: String,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct GraphPlacementReport {
    pub operations: Vec<OperationPlacement>,
}

impl GraphPlacementReport {
    /// Parses the bridge's lines,
    /// `<device>\t<ane 0|1>\t<gpu 0|1>\t<cpu 0|1>\t<cost>\t<operator>\t<output>`.
    pub(super) fn from_native_lines(report_text: &str) -> Result<Self, CoreMlProgramError> {
        let mut operations = Vec::new();
        for report_line in report_text.lines() {
            if report_line.is_empty() {
                continue;
            }
            operations.push(operation_placement_from_line(report_line)?);
        }
        Ok(Self { operations })
    }

    #[must_use]
    pub fn operations_off_neural_engine(&self) -> Vec<&OperationPlacement> {
        let mut off_neural_engine = Vec::new();
        for operation in &self.operations {
            if operation.placement != ComputePlacement::NeuralEngine {
                off_neural_engine.push(operation);
            }
        }
        off_neural_engine
    }

    /// Operations the Neural Engine cannot run at all, as opposed to those Core
    /// ML merely preferred to keep on the CPU.
    #[must_use]
    pub fn operations_the_neural_engine_refuses(&self) -> Vec<&OperationPlacement> {
        let mut refused = Vec::new();
        for operation in &self.operations {
            if !operation.is_neural_engine_supported {
                refused.push(operation);
            }
        }
        refused
    }

    #[must_use]
    pub fn has_operation_on_gpu(&self) -> bool {
        for operation in &self.operations {
            if operation.placement == ComputePlacement::Gpu {
                return true;
            }
        }
        false
    }

    /// One line a device: how many operations and what share of the estimated cost.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut summary_lines = Vec::new();
        for placement in [
            ComputePlacement::NeuralEngine,
            ComputePlacement::Cpu,
            ComputePlacement::Gpu,
            ComputePlacement::Unknown,
        ] {
            let mut operation_count = 0;
            let mut cost_share = 0.0;
            for operation in &self.operations {
                if operation.placement == placement {
                    operation_count += 1;
                    cost_share += operation.estimated_cost_share;
                }
            }
            if operation_count > 0 {
                summary_lines.push(format!(
                    "{placement:?}: {operation_count} operations, {:.1}% of estimated cost",
                    cost_share * 100.0
                ));
            }
        }
        summary_lines.join("; ")
    }
}

fn operation_placement_from_line(
    report_line: &str,
) -> Result<OperationPlacement, CoreMlProgramError> {
    let fields: Vec<&str> = report_line.split('\t').collect();
    let [
        device_label,
        neural_engine_supported_text,
        gpu_supported_text,
        cpu_supported_text,
        cost_text,
        operator_name,
        output_name,
    ] = fields[..]
    else {
        return Err(malformed_line_error(report_line));
    };
    let placement = match device_label {
        "neural_engine" => ComputePlacement::NeuralEngine,
        "cpu" => ComputePlacement::Cpu,
        "gpu" => ComputePlacement::Gpu,
        "unknown" => ComputePlacement::Unknown,
        _ => return Err(malformed_line_error(report_line)),
    };
    let is_neural_engine_supported = parse_support_flag(neural_engine_supported_text, report_line)?;
    let is_gpu_supported = parse_support_flag(gpu_supported_text, report_line)?;
    let is_cpu_supported = parse_support_flag(cpu_supported_text, report_line)?;
    let Ok(estimated_cost_share) = cost_text.parse::<f64>() else {
        return Err(malformed_line_error(report_line));
    };
    Ok(OperationPlacement {
        placement,
        is_neural_engine_supported,
        is_gpu_supported,
        is_cpu_supported,
        estimated_cost_share,
        operator_name: operator_name.to_owned(),
        output_name: output_name.to_owned(),
    })
}

fn parse_support_flag(flag_text: &str, report_line: &str) -> Result<bool, CoreMlProgramError> {
    match flag_text {
        "1" => Ok(true),
        "0" => Ok(false),
        _ => Err(malformed_line_error(report_line)),
    }
}

fn malformed_line_error(report_line: &str) -> CoreMlProgramError {
    CoreMlProgramError::MalformedPlacementLine(report_line.to_owned())
}

#[cfg(test)]
#[path = "graph_placement_tests.rs"]
mod tests;
