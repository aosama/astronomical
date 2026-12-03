use super::{GraphFeature, GraphInterface, GraphInterfaceError};

fn feature(name: &str) -> GraphFeature {
    GraphFeature::new(name, 4, 2).expect("a valid feature")
}

#[test]
fn should_describe_a_feature_as_one_by_channels_by_one_by_width() {
    let hidden_states = GraphFeature::new("hidden_states", 2048, 64).expect("a valid feature");

    assert_eq!(hidden_states.dimensions(), [1, 2048, 1, 64]);
    assert_eq!(hidden_states.element_count(), 2048 * 64);
}

#[test]
fn should_accept_a_single_channel_single_column_feature() {
    let mask = GraphFeature::new("m", 1, 1).expect("one element is a valid feature");

    assert_eq!(mask.element_count(), 1);
}

#[test]
fn should_refuse_an_empty_dimension() {
    assert!(matches!(
        GraphFeature::new("recurrent_state", 0, 128),
        Err(GraphInterfaceError::EmptyDimension { .. })
    ));
}

#[test]
fn should_refuse_a_feature_too_large_for_core_ml() {
    assert!(matches!(
        GraphFeature::new("logits", 65_536, 65_536),
        Err(GraphInterfaceError::DimensionTooLarge { .. })
    ));
}

#[test]
fn should_refuse_names_that_are_not_identifiers() {
    for invalid_name in ["", "1st", "hidden states", "key-store", "_private"] {
        assert_eq!(
            GraphFeature::new(invalid_name, 1, 1),
            Err(GraphInterfaceError::InvalidName(invalid_name.to_owned()))
        );
    }
}

#[test]
fn should_refuse_mil_type_words_and_the_writers_own_value_names() {
    for reserved_name in ["state", "tensor", "v0", "v317"] {
        assert_eq!(
            GraphFeature::new(reserved_name, 1, 1),
            Err(GraphInterfaceError::ReservedName(reserved_name.to_owned()))
        );
    }
}

#[test]
fn should_accept_names_that_only_resemble_reserved_ones() {
    for allowed_name in ["v", "values", "v1x", "states"] {
        assert!(
            GraphFeature::new(allowed_name, 1, 1).is_ok(),
            "{allowed_name}"
        );
    }
}

#[test]
fn should_accept_the_largest_element_count_core_ml_takes_and_refuse_one_more() {
    let largest_element_count = i32::MAX as usize;

    assert!(GraphFeature::new("logits", largest_element_count, 1).is_ok());
    assert!(matches!(
        GraphFeature::new("logits", largest_element_count + 1, 1),
        Err(GraphInterfaceError::DimensionTooLarge { .. })
    ));
}

#[test]
fn should_refuse_dimensions_whose_product_would_wrap() {
    assert!(matches!(
        GraphFeature::new("logits", usize::MAX, 2),
        Err(GraphInterfaceError::DimensionTooLarge { .. })
    ));
}

#[test]
fn should_refuse_a_name_used_by_two_inputs() {
    assert_eq!(
        GraphInterface::new(
            vec![feature("hidden_states"), feature("hidden_states")],
            vec![feature("next_hidden_states")]
        ),
        Err(GraphInterfaceError::DuplicateName(
            "hidden_states".to_owned()
        ))
    );
}

#[test]
fn should_refuse_an_interface_without_inputs() {
    assert_eq!(
        GraphInterface::new(Vec::new(), vec![feature("next_hidden_states")]),
        Err(GraphInterfaceError::MissingFeatures)
    );
}

#[test]
fn should_find_features_by_name_in_bridge_order() {
    let interface = GraphInterface::new(
        vec![feature("hidden_states"), feature("recurrent_state")],
        vec![feature("next_hidden_states")],
    )
    .expect("a valid interface");

    assert_eq!(interface.input_index("recurrent_state"), Some(1));
    assert_eq!(interface.output_index("next_hidden_states"), Some(0));
    assert_eq!(interface.input_index("next_hidden_states"), None);
}

#[test]
fn should_refuse_a_name_shared_by_an_input_and_an_output() {
    let interface_result = GraphInterface::new(
        vec![feature("recurrent_state")],
        vec![feature("recurrent_state")],
    );

    assert_eq!(
        interface_result,
        Err(GraphInterfaceError::DuplicateName(
            "recurrent_state".to_owned()
        ))
    );
}

#[test]
fn should_refuse_an_interface_without_outputs() {
    assert_eq!(
        GraphInterface::new(vec![feature("hidden_states")], Vec::new()),
        Err(GraphInterfaceError::MissingFeatures)
    );
}
