//! GPU exactness contract for the direct register-ordered prefill GEMM (#3177).

use mlx_bridge::MlxDtype;
use model_serving::row_batched_matmul::{RowBatchedMatmulKernels, register_ordered_prefill_matmul};
use serial_test::serial;

use super::{
    assert_output_matches_mlx, converted, converted_two_bit, initialize_runtime, shape_fixture,
    two_bit_shape_fixture,
};

/// Direct register-ordered prefill GEMM (#3177) must closely match MLX's
/// quantized matmul across exact and padded shapes (`48`, `6144`, `511`, `512`,
/// `129`), both 4-bit `BFloat16` and 2-bit `Float16`/`BFloat16`, and reject
/// invalid shapes/dtypes.
#[test]
#[ignore = "runs custom Metal kernels on the GPU"]
#[serial]
fn should_match_mlx_quantized_matmul_for_direct_register_ordered_prefill_chunks() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("the kernels are declared");
    let random_key = runtime.random_key(47).expect("a key builds");
    for (output_width, row_count) in [(6144, 512), (48, 512), (6144, 511), (1024, 129)] {
        let fixture = shape_fixture(&runtime, &random_key, output_width, 5120);
        let weight = converted(&runtime, &kernels, &fixture);
        let rows = runtime
            .random_normal(
                &[row_count, 5120],
                MlxDtype::BFloat16,
                0.0,
                1.0,
                &random_key,
            )
            .expect("rows build");
        let prefill_output = register_ordered_prefill_matmul(&runtime, &kernels, &rows, &weight)
            .expect("direct prefill GEMM runs");
        assert_eq!(prefill_output.shape(), [row_count, output_width]);
        assert_output_matches_mlx(
            &runtime,
            &prefill_output,
            &rows,
            &fixture,
            64,
            4,
            &format!("direct prefill [{row_count}, {output_width}]"),
        );
    }
    for io_dtype in [MlxDtype::Float16, MlxDtype::BFloat16] {
        let fixture = two_bit_shape_fixture(&runtime, &random_key, 512, 1024, io_dtype);
        let weight = converted_two_bit(&runtime, &kernels, &fixture);
        let rows = runtime
            .random_normal(&[257, 1024], io_dtype, 0.0, 1.0, &random_key)
            .expect("2-bit rows");
        let prefill_out = register_ordered_prefill_matmul(&runtime, &kernels, &rows, &weight)
            .expect("2-bit prefill runs");
        assert_eq!(prefill_out.shape(), [257, 512]);
        assert_output_matches_mlx(
            &runtime,
            &prefill_out,
            &rows,
            &fixture,
            128,
            2,
            &format!("direct 2-bit prefill {io_dtype:?} [257, 512]"),
        );
        let wrong_dtype = if io_dtype == MlxDtype::Float16 {
            MlxDtype::Float32
        } else {
            MlxDtype::Float16
        };
        let empty = runtime.zeros(&[0, 1024], io_dtype).expect("empty");
        let narrow = runtime.zeros(&[16, 512], io_dtype).expect("narrow");
        let mismatched = runtime.zeros(&[16, 1024], wrong_dtype).expect("mismatched");
        assert!(register_ordered_prefill_matmul(&runtime, &kernels, &empty, &weight).is_err());
        assert!(register_ordered_prefill_matmul(&runtime, &kernels, &narrow, &weight).is_err());
        assert!(register_ordered_prefill_matmul(&runtime, &kernels, &mismatched, &weight).is_err());
    }
}
