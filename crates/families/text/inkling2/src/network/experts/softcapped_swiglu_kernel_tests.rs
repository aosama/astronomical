//! GPU exactness contract tests for `astro_family_inkling2_softcapped_swiglu`.

#![cfg(target_os = "macos")]

use mlx_bridge::MlxDtype;
use serial_test::file_serial;

use crate::network::attention::relative_sink_sdpa_kernels::relative_sink_sdpa_kernels_tests::test_mlx_runtime;
use crate::network::experts::expert_mixture::softcapped_swiglu_composed;
use crate::network::experts::softcapped_swiglu_kernel::try_softcapped_swiglu;
use crate::pack::ExpertRouting;

#[test]
#[file_serial]
fn should_match_composed_softcapped_swiglu_across_dtypes_and_extreme_values() {
    let runtime = test_mlx_runtime();
    let routing = ExpertRouting {
        experts_per_token: 8,
        route_scale: 1.0,
        gate_softcap: 20.0,
        up_softcap: 20.0,
    };
    let rows = 37_i32;
    let width = 128_i32;
    let mut input_values = Vec::with_capacity((rows * width * 2) as usize);
    for i in 0..(rows * width * 2) {
        let val = ((i % 97) as f32 - 48.0) * 1.5;
        input_values.push(val);
    }
    for dtype in [MlxDtype::BFloat16, MlxDtype::Float16, MlxDtype::Float32] {
        let input = runtime
            .astype(
                &runtime
                    .array_from_f32(&input_values, &[rows, 1, width * 2])
                    .expect("input"),
                dtype,
            )
            .expect("cast");
        let expected =
            softcapped_swiglu_composed(&runtime, &input, &routing).expect("composed");
        let actual = try_softcapped_swiglu(&runtime, &input, &routing)
            .expect("fused")
            .expect("kernel active");
        let e_vec = runtime
            .astype(&expected, MlxDtype::Float32)
            .expect("widen e")
            .to_vec_f32()
            .expect("e vec");
        let a_vec = runtime
            .astype(&actual, MlxDtype::Float32)
            .expect("widen a")
            .to_vec_f32()
            .expect("a vec");
        let mut max_diff = 0.0_f32;
        for (&e, &a) in e_vec.iter().zip(&a_vec) {
            assert!(a.is_finite());
            max_diff = max_diff.max((e - a).abs());
        }
        let tol = match dtype {
            MlxDtype::BFloat16 => 0.15,
            MlxDtype::Float16 => 0.05,
            _ => 1e-4,
        };
        assert!(
            max_diff <= tol,
            "dtype={dtype:?}: max_abs_diff={max_diff:.6} > {tol}"
        );
    }
}
