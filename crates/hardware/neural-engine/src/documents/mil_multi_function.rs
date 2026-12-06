//! Builds a Core ML multifunction ML Program (iOS 18 / macOS 15) whose
//! functions share one content-addressed `weights/weight.bin` blob file.
//!
//! Each function (for example `prompt_512`, `prompt_64`, and `reply_1`) is
//! built with [`MilGraph`] and committed in turn; identical weight tensors
//! appended by later functions reuse the existing byte offsets in the shared
//! weight blob rather than duplicating storage on disk or in memory.

use std::collections::HashSet;

use super::mil_graph::{MilGraph, MilGraphError, function_input_specs};
use super::mil_operations::{
    MilFunctionBody, SPECIFICATION_VERSION, ml_program_functions_envelope,
};
use super::model_interface::multi_function_model_description;
use super::package_layout::MlProgramPackageContents;
use crate::graph_interface::{GraphInterface, GraphInterfaceError, validate_function_name};
use crate::wire::protobuf::{append_bytes_field, append_varint_field};
use crate::wire::weight_blob::WeightBlobFile;

/// One committed function's interface and encoded operations.
struct CommittedFunction {
    name: String,
    interface: GraphInterface,
    operations: Vec<Vec<u8>>,
}

/// The named function interfaces declared inside a finished multifunction
/// package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiFunctionInterfaces {
    default_function_name: String,
    functions: Vec<(String, GraphInterface)>,
}

impl MultiFunctionInterfaces {
    #[must_use]
    pub fn default_function_name(&self) -> &str {
        &self.default_function_name
    }

    #[must_use]
    pub fn functions(&self) -> &[(String, GraphInterface)] {
        &self.functions
    }

    #[must_use]
    pub fn interface(&self, function_name: &str) -> Option<&GraphInterface> {
        for (declared_name, interface) in &self.functions {
            if declared_name == function_name {
                return Some(interface);
            }
        }
        None
    }
}

/// Accumulates named MIL functions backed by a single deduplicated weight blob.
pub struct MilMultiFunctionProgram {
    weight_blob_file: WeightBlobFile,
    committed_functions: Vec<CommittedFunction>,
    declared_names: HashSet<String>,
}

impl Default for MilMultiFunctionProgram {
    fn default() -> Self {
        Self::new()
    }
}

impl MilMultiFunctionProgram {
    #[must_use]
    pub fn new() -> Self {
        Self {
            weight_blob_file: WeightBlobFile::new_deduplicated(),
            committed_functions: Vec::new(),
            declared_names: HashSet::new(),
        }
    }

    /// Checks out the shared weight blob into a fresh [`MilGraph`] for one
    /// function; pass that graph back to [`Self::commit_function`] when done.
    #[must_use]
    pub fn start_function(&mut self) -> MilGraph {
        let shared_weights = std::mem::replace(
            &mut self.weight_blob_file,
            WeightBlobFile::new_deduplicated(),
        );
        MilGraph::with_weight_blob_file(shared_weights)
    }

    /// Validates `graph`, stores its operations under `function_name`, and
    /// returns its accumulated weight blob to this program.
    pub fn commit_function(
        &mut self,
        function_name: &str,
        graph: MilGraph,
    ) -> Result<(), MilGraphError> {
        validate_function_name(function_name)?;
        let (interface, operations, returned_weights) = graph.into_function_parts()?;
        self.weight_blob_file = returned_weights;
        if !self.declared_names.insert(function_name.to_owned()) {
            return Err(
                GraphInterfaceError::DuplicateFunctionName(function_name.to_owned()).into(),
            );
        }
        self.committed_functions.push(CommittedFunction {
            name: function_name.to_owned(),
            interface,
            operations,
        });
        Ok(())
    }

    #[must_use]
    pub fn weight_blob_count(&self) -> u32 {
        self.weight_blob_file.blob_count()
    }

    /// Encodes all committed functions into one Core ML multifunction package
    /// with `default_function_name` set as `ModelDescription.defaultFunctionName`.
    pub fn finish(
        self,
        default_function_name: &str,
    ) -> Result<(MultiFunctionInterfaces, MlProgramPackageContents), MilGraphError> {
        if self.committed_functions.is_empty() {
            return Err(GraphInterfaceError::EmptyFunctions.into());
        }
        if !self.declared_names.contains(default_function_name) {
            return Err(GraphInterfaceError::UnknownDefaultFunction(
                default_function_name.to_owned(),
            )
            .into());
        }
        let description_entries = description_entries(&self.committed_functions);
        let program_bytes = encode_functions_program(&self.committed_functions);
        let mut model_document = Vec::new();
        append_varint_field(&mut model_document, 1, SPECIFICATION_VERSION);
        append_bytes_field(
            &mut model_document,
            2,
            &multi_function_model_description(default_function_name, &description_entries),
        );
        append_bytes_field(&mut model_document, 502, &program_bytes);
        let mut interfaces = Vec::with_capacity(self.committed_functions.len());
        for committed in self.committed_functions {
            interfaces.push((committed.name, committed.interface));
        }
        let package_contents = MlProgramPackageContents {
            model_document,
            weight_blob_file: self.weight_blob_file.into_bytes(),
        };
        Ok((
            MultiFunctionInterfaces {
                default_function_name: default_function_name.to_owned(),
                functions: interfaces,
            },
            package_contents,
        ))
    }
}

fn description_entries(committed_functions: &[CommittedFunction]) -> Vec<(&str, &GraphInterface)> {
    let mut entries = Vec::with_capacity(committed_functions.len());
    for committed in committed_functions {
        entries.push((committed.name.as_str(), &committed.interface));
    }
    entries
}

fn encode_functions_program(committed_functions: &[CommittedFunction]) -> Vec<u8> {
    let mut input_specs_per_function = Vec::with_capacity(committed_functions.len());
    let mut output_names_per_function = Vec::with_capacity(committed_functions.len());
    for committed in committed_functions {
        input_specs_per_function.push(function_input_specs(&committed.interface));
        let mut output_names = Vec::with_capacity(committed.interface.outputs().len());
        for output in committed.interface.outputs() {
            output_names.push(output.name());
        }
        output_names_per_function.push(output_names);
    }
    let mut function_bodies = Vec::with_capacity(committed_functions.len());
    for ((committed, inputs), output_names) in committed_functions
        .iter()
        .zip(&input_specs_per_function)
        .zip(&output_names_per_function)
    {
        function_bodies.push(MilFunctionBody {
            name: &committed.name,
            inputs,
            output_names,
            operations: &committed.operations,
        });
    }
    ml_program_functions_envelope(&function_bodies)
}

#[cfg(test)]
#[path = "mil_multi_function_tests.rs"]
mod tests;
