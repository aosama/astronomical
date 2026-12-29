use super::{GraphFeature, GraphInterface, GraphInterfaceError};

fn feature(name: &str) -> GraphFeature {
    GraphFeature::new(name, 4, 2).expect("a valid feature")
}

#[test]
fn should_construct_valid_graph_features_up_to_core_ml_element_limit() {
    let hidden_states = GraphFeature::new("hidden_states", 2048, 64).expect("a valid feature");
    assert_eq!(hidden_states.dimensions(), [1, 2048, 1, 64]);
    assert_eq!(hidden_states.element_count(), 2048 * 64);

    let single_element = GraphFeature::new("m", 1, 1).expect("one element is valid");
    assert_eq!(single_element.element_count(), 1);

    assert!(GraphFeature::new("logits", i32::MAX as usize, 1).is_ok());
    for allowed_name in ["v", "values", "v1x", "states"] {
        assert!(GraphFeature::new(allowed_name, 1, 1).is_ok());
    }
}

#[test]
fn should_reject_invalid_or_reserved_feature_names_and_empty_or_oversized_dimensions() {
    for invalid_name in ["", "1st", "hidden states", "key-store", "_private"] {
        assert_eq!(
            GraphFeature::new(invalid_name, 1, 1),
            Err(GraphInterfaceError::InvalidName(invalid_name.to_owned()))
        );
    }
    for reserved_name in ["state", "tensor", "v0", "v317"] {
        assert_eq!(
            GraphFeature::new(reserved_name, 1, 1),
            Err(GraphInterfaceError::ReservedName(reserved_name.to_owned()))
        );
    }

    assert!(matches!(
        GraphFeature::new("recurrent_state", 0, 128),
        Err(GraphInterfaceError::EmptyDimension { .. })
    ));
    for (oversized_channels, oversized_width) in [
        (65_536, 65_536),
        (i32::MAX as usize + 1, 1),
        (usize::MAX, 2),
    ] {
        assert!(matches!(
            GraphFeature::new("logits", oversized_channels, oversized_width),
            Err(GraphInterfaceError::DimensionTooLarge { .. })
        ));
    }
}

#[test]
fn should_index_graph_interface_features_in_order_and_reject_missing_or_duplicate_names() {
    let interface = GraphInterface::new(
        vec![feature("hidden_states"), feature("recurrent_state")],
        vec![feature("next_hidden_states")],
    )
    .expect("a valid interface");
    assert_eq!(interface.input_index("recurrent_state"), Some(1));
    assert_eq!(interface.output_index("next_hidden_states"), Some(0));
    assert_eq!(interface.input_index("next_hidden_states"), None);

    assert_eq!(
        GraphInterface::new(Vec::new(), vec![feature("next_hidden_states")]),
        Err(GraphInterfaceError::MissingFeatures)
    );
    assert_eq!(
        GraphInterface::new(vec![feature("hidden_states")], Vec::new()),
        Err(GraphInterfaceError::MissingFeatures)
    );
    assert_eq!(
        GraphInterface::new(
            vec![feature("hidden_states"), feature("hidden_states")],
            vec![feature("next_hidden_states")],
        ),
        Err(GraphInterfaceError::DuplicateName(
            "hidden_states".to_owned()
        ))
    );
    assert_eq!(
        GraphInterface::new(
            vec![feature("recurrent_state")],
            vec![feature("recurrent_state")],
        ),
        Err(GraphInterfaceError::DuplicateName(
            "recurrent_state".to_owned()
        ))
    );
}
