//! Beside-source coverage for the plan checks that guard building a streamed
//! expert layer: tensor-source lookup and missing metadata reporting. Taking
//! the arrays themselves needs the graphics runtime and is covered by the
//! expert paging lane.

use std::path::PathBuf;

use engine_core::expert_paging::{
    QuantizationMode, QuantizedExpertLayerPlan, QuantizedTensorSource, SafetensorsDtype,
};

use super::{ExpertPagingError, require_projection_tensor_source};

fn tensor_source(
    projection_name: &str,
    parameter_name: &str,
    quantization_bits: i32,
) -> QuantizedTensorSource {
    QuantizedTensorSource {
        tensor_name: format!("{projection_name}.{parameter_name}"),
        projection_name: projection_name.to_owned(),
        parameter_name: parameter_name.to_owned(),
        quantization_bits,
        quantization_group_size: 32,
        source_file: PathBuf::from("projection-plan-fixture.safetensors"),
        source_file_size_bytes: 2_048,
        dtype: SafetensorsDtype::Uint32,
        full_shape: vec![6, 3, 2],
        tensor_payload_offset: 128,
        bytes_per_expert: 24,
        expert_stride_bytes: 24,
        expert_capacity: 6,
    }
}

fn layer_plan_with(tensor_sources: Vec<QuantizedTensorSource>) -> QuantizedExpertLayerPlan {
    QuantizedExpertLayerPlan {
        layer_prefix: "projection-plan.layers.2".to_owned(),
        tensor_sources,
        expert_capacity: 6,
        quantization_bits: 4,
        quantization_group_size: 64,
        quantization_mode: QuantizationMode::Affine,
    }
}

fn error_description(paging_error: ExpertPagingError) -> String {
    match paging_error {
        ExpertPagingError::InvalidPagingPlan { description }
        | ExpertPagingError::Runtime { description } => description,
        other_error => panic!("unexpected paging error: {other_error}"),
    }
}

#[test]
fn should_find_the_source_of_the_named_projection_and_parameter() {
    let layer_plan = layer_plan_with(vec![
        tensor_source("gate_proj", "weight", 4),
        tensor_source("up_proj", "weight", 8),
        tensor_source("up_proj", "scales", 16),
    ]);

    let source = require_projection_tensor_source(&layer_plan, "up_proj", "weight", "quantization")
        .expect("the up projection's weight source exists");

    assert_eq!(source.quantization_bits, 8);
}

#[test]
fn should_name_the_missing_metadata_when_no_source_matches() {
    let layer_plan = layer_plan_with(vec![tensor_source("gate_proj", "weight", 4)]);

    let missing =
        require_projection_tensor_source(&layer_plan, "gate_proj", "scales", "quantization")
            .expect_err("no scales tensor is planned");

    assert_eq!(
        error_description(missing),
        "layer plan is missing gate_proj quantization metadata"
    );
}

#[test]
fn should_not_match_a_source_of_the_right_parameter_on_another_projection() {
    let layer_plan = layer_plan_with(vec![tensor_source("down_proj", "weight", 4)]);

    assert!(
        require_projection_tensor_source(&layer_plan, "gate_proj", "weight", "quantization")
            .is_err()
    );
}
