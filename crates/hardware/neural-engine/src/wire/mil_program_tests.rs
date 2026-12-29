use super::{
    MilDataType, MilOperation, append_map_entry, blob_file_tensor_value, bool_scalar_value,
    fp16_tensor_value, int8_tensor_value, int32_tensor_value, named_value_type,
    string_scalar_value, tensor_value_type,
};

fn contains_subsequence(encoded: &[u8], expected_bytes: &[u8]) -> bool {
    encoded
        .windows(expected_bytes.len())
        .any(|window| window == expected_bytes)
}

#[test]
fn should_encode_tensor_and_scalar_value_types_and_packed_primitive_immediates() {
    assert_eq!(
        tensor_value_type(MilDataType::Float16, &[1, 4, 1, 2]),
        vec![
            0x0a, 0x1c, 0x08, 0x0a, 0x10, 0x04, 0x1a, 0x04, 0x0a, 0x02, 0x08, 0x01, 0x1a, 0x04,
            0x0a, 0x02, 0x08, 0x04, 0x1a, 0x04, 0x0a, 0x02, 0x08, 0x01, 0x1a, 0x04, 0x0a, 0x02,
            0x08, 0x02,
        ]
    );
    assert_eq!(
        tensor_value_type(MilDataType::Int32, &[]),
        vec![0x0a, 0x04, 0x08, 0x17, 0x10, 0x00]
    );

    let positive_ints = int32_tensor_value(&[1, 300], &[2]);
    assert!(contains_subsequence(
        &positive_ints,
        &[0x12, 0x05, 0x0a, 0x03, 0x01, 0xac, 0x02]
    ));
    let negative_int = int32_tensor_value(&[-1], &[]);
    assert!(contains_subsequence(
        &negative_int,
        &[
            0x0a, 0x0a, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01
        ]
    ));

    let fp16_vector = fp16_tensor_value(&[0x3c00, 0xbc00], &[2]);
    assert!(contains_subsequence(
        &fp16_vector,
        &[0x3a, 0x06, 0x0a, 0x04, 0x00, 0x3c, 0x00, 0xbc]
    ));
    assert!(contains_subsequence(
        &fp16_vector,
        &tensor_value_type(MilDataType::Float16, &[2])
    ));
    let fp16_scalar = fp16_tensor_value(&[0x3c00], &[]);
    assert!(contains_subsequence(
        &fp16_scalar,
        &tensor_value_type(MilDataType::Float16, &[])
    ));
    assert!(contains_subsequence(
        &fp16_scalar,
        &[0x3a, 0x04, 0x0a, 0x02, 0x00, 0x3c]
    ));

    let int8_vector = int8_tensor_value(&[-128, 0, 127], &[3]);
    assert!(contains_subsequence(
        &int8_vector,
        &[0x3a, 0x05, 0x0a, 0x03, 0x80, 0x00, 0x7f]
    ));
    let int8_scalar = int8_tensor_value(&[0], &[]);
    assert!(contains_subsequence(
        &int8_scalar,
        &[0x3a, 0x03, 0x0a, 0x01, 0x00]
    ));
}

#[test]
fn should_encode_string_bool_and_weight_blob_values() {
    let string_scalar = string_scalar_value("valid");
    assert!(contains_subsequence(
        &string_scalar,
        &[0x22, 0x07, 0x0a, 0x05]
    ));
    assert!(contains_subsequence(&string_scalar, b"valid"));

    let true_scalar = bool_scalar_value(true);
    let false_scalar = bool_scalar_value(false);
    assert!(contains_subsequence(
        &true_scalar,
        &[0x1a, 0x03, 0x0a, 0x01, 0x01]
    ));
    assert!(contains_subsequence(
        &false_scalar,
        &[0x1a, 0x03, 0x0a, 0x01, 0x00]
    ));
    assert!(contains_subsequence(&true_scalar, &[0x08, 0x01]));

    let blob_tensor = blob_file_tensor_value(
        MilDataType::UnsignedInt4,
        &[2, 2],
        "@model_path/weights/weight.bin",
        64,
    );
    assert!(contains_subsequence(
        &blob_tensor,
        b"@model_path/weights/weight.bin"
    ));
    assert!(contains_subsequence(&blob_tensor, &[0x10, 0x40]));
    assert!(contains_subsequence(&blob_tensor, &[0x08, 0x23]));
}

#[test]
fn should_encode_map_entries_named_outputs_and_mil_operations_with_single_or_list_bindings() {
    let mut map_message = Vec::new();
    append_map_entry(&mut map_message, 2, "x", &[0xaa]);
    assert_eq!(
        map_message,
        vec![0x12, 0x06, 0x0a, 0x01, b'x', 0x12, 0x01, 0xaa]
    );
    assert_eq!(
        named_value_type("y", &[0x0a, 0x00]),
        vec![0x0a, 0x01, b'y', 0x12, 0x02, 0x0a, 0x00]
    );

    let add_operation = MilOperation::new("add", "sum_0")
        .input_named("x", "left")
        .input_value("y", &string_scalar_value("ignored"))
        .output("sum_0", &tensor_value_type(MilDataType::Float16, &[1]))
        .into_bytes();
    assert_eq!(&add_operation[..5], &[0x0a, 0x03, b'a', b'd', b'd']);
    assert!(contains_subsequence(&add_operation, b"sum_0"));
    assert!(contains_subsequence(
        &add_operation,
        &[0x0a, 0x06, 0x0a, 0x04, b'l', b'e', b'f', b't']
    ));

    let concat_operation = MilOperation::new("concat", "joined")
        .input_named_list("values", &["a".to_owned(), "bc".to_owned()])
        .into_bytes();
    assert!(contains_subsequence(
        &concat_operation,
        &[
            0x0a, 0x03, 0x0a, 0x01, b'a', 0x0a, 0x04, 0x0a, 0x02, b'b', b'c'
        ]
    ));

    let empty_list_operation = MilOperation::new("concat", "joined")
        .input_named_list("values", &[])
        .into_bytes();
    assert!(contains_subsequence(&empty_list_operation, b"values"));
}
