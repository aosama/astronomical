//! Where components get their weights.
//!
//! A component asks a [`TensorScope`] for tensors by the names it alone
//! knows, relative to its own place in the pack. Whether a tensor exists is
//! answered from the pack's weight index, never from a failed read, so a
//! read error cannot pass for an absent tensor.

use std::collections::{BTreeSet, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError, MlxSafetensors};
use serde_json::Value;

/// Every tensor of one pack. Tensors stay lazy until a forward evaluates
/// them, so opening a pack costs no weight memory.
pub(crate) struct PackTensors<'runtime> {
    runtime: &'runtime MlxRuntime,
    shards: Vec<MlxSafetensors>,
    indexed_names: HashSet<String>,
    model_directory: PathBuf,
    /// Each weight file once, in name order.
    weight_file_names: Vec<String>,
}

impl<'runtime> PackTensors<'runtime> {
    /// Opens the weight files the pack's index lists.
    pub(crate) fn open(
        runtime: &'runtime MlxRuntime,
        model_directory: &Path,
    ) -> Result<Self, MlxRuntimeError> {
        let weight_index = WeightIndex::read(model_directory)?;
        let mut shards = Vec::with_capacity(weight_index.shard_file_names.len());
        for shard_file_name in &weight_index.shard_file_names {
            let shard_file = File::open(model_directory.join(shard_file_name))
                .map_err(|_| loading_error(format!("cannot open weight file {shard_file_name}")))?;
            shards.push(runtime.load_safetensors(shard_file, None)?);
        }
        Ok(Self {
            runtime,
            shards,
            indexed_names: weight_index.tensor_names,
            model_directory: model_directory.to_path_buf(),
            weight_file_names: weight_index.shard_file_names,
        })
    }

    /// The pack's folder and its weight files, for a reader that takes
    /// tensors from the files a part at a time.
    pub(crate) fn weight_files(&self) -> (&Path, &[String]) {
        (&self.model_directory, &self.weight_file_names)
    }

    /// The tensors under `prefix`.
    pub(crate) fn scope(&self, prefix: impl Into<String>) -> TensorScope<'_, 'runtime> {
        TensorScope {
            tensors: self,
            prefix: prefix.into(),
        }
    }

    fn holds(&self, tensor_name: &str) -> bool {
        self.indexed_names.contains(tensor_name)
    }

    fn read(&self, tensor_name: &str) -> Result<MlxArray, MlxRuntimeError> {
        if !self.holds(tensor_name) {
            return Err(loading_error(format!(
                "the pack has no tensor {tensor_name}"
            )));
        }
        for shard in &self.shards {
            if let Ok(tensor) = shard.tensor(tensor_name) {
                return Ok(tensor);
            }
        }
        Err(loading_error(format!(
            "the pack indexes tensor {tensor_name} but no weight file holds it"
        )))
    }
}

/// The tensors under one prefix: one component's view of the pack.
pub(crate) struct TensorScope<'tensors, 'runtime> {
    tensors: &'tensors PackTensors<'runtime>,
    prefix: String,
}

impl<'runtime> TensorScope<'_, 'runtime> {
    pub(crate) fn runtime(&self) -> &'runtime MlxRuntime {
        self.tensors.runtime
    }

    pub(crate) fn prefix(&self) -> &str {
        &self.prefix
    }

    /// The scope one level down.
    pub(crate) fn scope(&self, name: &str) -> Self {
        Self {
            tensors: self.tensors,
            prefix: self.full_name(name),
        }
    }

    fn full_name(&self, name: &str) -> String {
        if self.prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{}.{name}", self.prefix)
        }
    }

    pub(crate) fn holds(&self, name: &str) -> bool {
        self.tensors.holds(&self.full_name(name))
    }

    pub(crate) fn required(&self, name: &str) -> Result<MlxArray, MlxRuntimeError> {
        self.tensors.read(&self.full_name(name))
    }

    pub(crate) fn optional(&self, name: &str) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if self.holds(name) {
            self.required(name).map(Some)
        } else {
            Ok(None)
        }
    }

    /// A dense matrix stored `[outputs, inputs]`, transposed once here so
    /// every forward multiplies rows by it directly.
    pub(crate) fn transposed(&self, name: &str) -> Result<MlxArray, MlxRuntimeError> {
        Ok(self
            .runtime()
            .transpose_axes(&self.required(name)?, &[1, 0])?)
    }
}

/// What the pack's `model.safetensors.index.json` lists.
struct WeightIndex {
    tensor_names: HashSet<String>,
    /// Each weight file once, in name order.
    shard_file_names: Vec<String>,
}

impl WeightIndex {
    fn read(model_directory: &Path) -> Result<Self, MlxRuntimeError> {
        let index_text =
            std::fs::read_to_string(model_directory.join("model.safetensors.index.json"))
                .map_err(|_| loading_error("the pack has no weight index".to_owned()))?;
        let index: Value = serde_json::from_str(&index_text)
            .map_err(|_| loading_error("the pack's weight index is not JSON".to_owned()))?;
        let tensor_to_shard = index
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| loading_error("the pack's weight index has no weight map".to_owned()))?;
        let mut tensor_names = HashSet::with_capacity(tensor_to_shard.len());
        let mut shard_file_names = BTreeSet::new();
        for (tensor_name, shard_file_name) in tensor_to_shard {
            tensor_names.insert(tensor_name.clone());
            if let Some(shard_file_name) = shard_file_name.as_str() {
                shard_file_names.insert(shard_file_name.to_owned());
            }
        }
        Ok(Self {
            tensor_names,
            shard_file_names: shard_file_names.into_iter().collect(),
        })
    }
}

fn loading_error(description: String) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "load the Inkling 2 weights",
        description,
    }
}
