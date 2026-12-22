use crate::configuration;

/// One expected physical tensor of a weight component.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QwenImage21TensorProfile {
    pub tensor_name: String,
    /// Safetensors dtype name (`"U32"`, `"BF16"`, `"F32"`).
    pub dtype: &'static str,
    pub shape: Vec<usize>,
}

impl QwenImage21TensorProfile {
    pub(super) fn bf16(tensor_name: &str, shape: Vec<usize>) -> Self {
        Self {
            tensor_name: tensor_name.to_owned(),
            dtype: "BF16",
            shape,
        }
    }

    pub(super) fn f32(tensor_name: &str, shape: Vec<usize>) -> Self {
        Self {
            tensor_name: tensor_name.to_owned(),
            dtype: "F32",
            shape,
        }
    }
}

pub(super) fn quantized_linear(
    profiles: &mut Vec<QwenImage21TensorProfile>,
    prefix: &str,
    out_features: usize,
    in_features: usize,
    bits: u32,
    group_size: u32,
) {
    let rows = configuration::quantized_row_count(in_features, bits);
    let groups = configuration::quantized_group_count(in_features, group_size);
    profiles.push(QwenImage21TensorProfile {
        tensor_name: format!("{prefix}.weight"),
        dtype: "U32",
        shape: vec![out_features, rows],
    });
    profiles.push(QwenImage21TensorProfile::bf16(
        &format!("{prefix}.scales"),
        vec![out_features, groups],
    ));
    profiles.push(QwenImage21TensorProfile::bf16(
        &format!("{prefix}.biases"),
        vec![out_features, groups],
    ));
}
