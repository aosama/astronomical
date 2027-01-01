use engine_core::speculative_decoding::tree_rows::TreeRows;
use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{LazyTreeAttentionMask, build_additive_tree_mask_values};

fn branching_four_row_tree() -> TreeRows {
    // Row 0 = anchor, Row 1 = child of 0, Row 2 = sibling child of 0, Row 3 = child of 1.
    TreeRows {
        token_ids: vec![10, 11, 12, 13],
        parent_rows: vec![None, Some(0), Some(0), Some(1)],
        depths: vec![0, 1, 1, 2],
    }
}

#[test]
fn should_reject_negative_context_offset_or_malformed_tree_rows() {
    let valid_rows = TreeRows::from_linear_chain(42, &[43, 44]);
    assert!(LazyTreeAttentionMask::new(valid_rows, -1, MlxDtype::BFloat16).is_err());

    let empty_rows = TreeRows {
        token_ids: vec![],
        parent_rows: vec![],
        depths: vec![],
    };
    assert!(LazyTreeAttentionMask::new(empty_rows, 0, MlxDtype::BFloat16).is_err());

    let mismatched_parent_rows = TreeRows {
        token_ids: vec![10, 11],
        parent_rows: vec![None],
        depths: vec![0, 1],
    };
    assert!(LazyTreeAttentionMask::new(mismatched_parent_rows, 8, MlxDtype::BFloat16).is_err());
}

#[test]
fn should_stay_unmaterialized_when_row_exact_or_sparse_attention_skips_mask() {
    let single_anchor_row = TreeRows::from_linear_chain(99, &[]);
    let lazy_mask =
        LazyTreeAttentionMask::new(single_anchor_row, 0, MlxDtype::BFloat16).expect("valid mask");
    assert!(!lazy_mask.is_materialized());
}

#[test]
fn should_build_exact_additive_visibility_for_zero_and_nonzero_context_boundaries() {
    let single_row = TreeRows::from_linear_chain(7, &[]);
    assert_eq!(build_additive_tree_mask_values(&single_row, 0), vec![0.0]);

    let branching_rows = branching_four_row_tree();
    let mask_values = build_additive_tree_mask_values(&branching_rows, 2);
    let neg_inf = f32::NEG_INFINITY;
    assert_eq!(
        mask_values,
        vec![
            0.0, 0.0, 0.0, neg_inf, neg_inf, neg_inf, // Row 0 sees context + [0]
            0.0, 0.0, 0.0, 0.0, neg_inf, neg_inf, // Row 1 sees context + [0, 1]
            0.0, 0.0, 0.0, neg_inf, 0.0,
            neg_inf, // Row 2 sees context + [0, 2] (not sibling 1)
            0.0, 0.0, 0.0, 0.0, neg_inf, 0.0, // Row 3 sees context + [0, 1, 3] (not uncle 2)
        ]
    );
}

#[test]
#[file_serial]
fn should_materialize_and_cache_device_mask_on_first_fallback_query() {
    if !mlx_bridge::metal_is_available().unwrap_or(false) {
        return;
    }
    let memory_limits =
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024).expect("valid test limits");
    let runtime = MlxRuntime::initialize(memory_limits).expect("direct MLX runtime initializes");
    let branching_rows = branching_four_row_tree();
    let lazy_mask =
        LazyTreeAttentionMask::new(branching_rows.clone(), 3, MlxDtype::BFloat16).expect("valid");
    assert!(!lazy_mask.is_materialized());

    let first_array = lazy_mask.get_or_build(&runtime).expect("materializes");
    assert!(lazy_mask.is_materialized());
    assert_eq!(first_array.shape(), &[4, 7]);
    assert_eq!(first_array.dtype(), MlxDtype::BFloat16);

    let first_ptr = std::ptr::from_ref(first_array);
    let cached_array = lazy_mask.get_or_build(&runtime).expect("returns cached");
    assert_eq!(first_ptr, std::ptr::from_ref(cached_array));

    let f32_copy = runtime
        .astype(cached_array, MlxDtype::Float32)
        .expect("cast to f32");
    let host_values = runtime.array_to_vec_f32(&f32_copy).expect("read mask");
    assert_eq!(
        host_values,
        build_additive_tree_mask_values(&branching_rows, 3)
    );
}
