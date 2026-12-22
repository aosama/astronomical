use super::{VaePrimitiveError, dimension_as_i32};

#[test]
fn should_convert_valid_dimensions_and_reject_out_of_range_dimensions() {
    // Positive & boundary: 0 and i32::MAX convert cleanly.
    assert_eq!(dimension_as_i32(0, "zero dimension").unwrap(), 0);
    assert_eq!(
        dimension_as_i32(i32::MAX as usize, "max dimension").unwrap(),
        i32::MAX
    );

    // Negative: i32::MAX + 1 fails with a descriptive geometry error.
    let overflow_error = dimension_as_i32((i32::MAX as usize) + 1, "oversized channel")
        .expect_err("dimension exceeding i32::MAX must fail");
    match overflow_error {
        VaePrimitiveError::Geometry(reason) => {
            assert!(reason.contains("oversized channel"));
        }
        VaePrimitiveError::Mlx(error) => panic!("expected Geometry error, got MLX error: {error}"),
    }
}
