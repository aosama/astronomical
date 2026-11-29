use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::remembered_result;

const ROUTER_ROWS: usize = 21;
const INNER_WIDTH: usize = 128;
const COLUMN_COUNT: usize = 16;

static SUCCESSFUL_APPLY_COUNT: AtomicUsize = AtomicUsize::new(0);
static EDGE_APPLY_COUNT: AtomicUsize = AtomicUsize::new(0);
static REFUSED_APPLY_COUNT: AtomicUsize = AtomicUsize::new(0);

fn counting_success() -> Result<(), String> {
    SUCCESSFUL_APPLY_COUNT.fetch_add(1, Ordering::SeqCst);
    Ok(())
}

fn edge_success() -> Result<(), String> {
    EDGE_APPLY_COUNT.fetch_add(1, Ordering::SeqCst);
    Ok(())
}

fn counting_failure() -> Result<(), String> {
    REFUSED_APPLY_COUNT.fetch_add(1, Ordering::SeqCst);
    Err("MLX rejected the setting".to_owned())
}

// --- positive ---

#[test]
fn should_remember_a_successful_setting() {
    let remembered = OnceLock::new();

    assert_eq!(remembered_result(&remembered, counting_success), Ok(()));
    assert_eq!(remembered_result(&remembered, counting_success), Ok(()));
    assert_eq!(SUCCESSFUL_APPLY_COUNT.load(Ordering::SeqCst), 1);
}

// --- edge / boundary ---

#[test]
fn should_keep_the_first_result_when_a_later_call_would_differ() {
    let remembered = OnceLock::new();

    assert_eq!(remembered_result(&remembered, edge_success), Ok(()));
    assert_eq!(remembered_result(&remembered, counting_failure), Ok(()));
    assert_eq!(EDGE_APPLY_COUNT.load(Ordering::SeqCst), 1);
}

// --- negative ---

#[test]
fn should_remember_a_refused_setting() {
    let remembered = OnceLock::new();

    let first_refusal = remembered_result(&remembered, counting_failure);
    let repeated_refusal = remembered_result(&remembered, counting_failure);

    assert_eq!(first_refusal, Err("MLX rejected the setting".to_owned()));
    assert_eq!(repeated_refusal, first_refusal);
    assert_eq!(REFUSED_APPLY_COUNT.load(Ordering::SeqCst), 1);
}

fn patterned_matrix(row_count: usize, column_count: usize, pattern_offset: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(row_count * column_count);
    for value_index in 0..row_count * column_count {
        let pattern_step = (value_index * 3 + pattern_offset) % 17;
        values.push(pattern_step as f32 * 0.1 - 0.8);
    }
    values
}

fn exact_product(left_values: &[f32], right_values: &[f32]) -> Vec<f64> {
    let mut exact = vec![0.0; ROUTER_ROWS * COLUMN_COUNT];
    for row_index in 0..ROUTER_ROWS {
        for column_index in 0..COLUMN_COUNT {
            let mut sum = 0.0;
            for inner_index in 0..INNER_WIDTH {
                sum += f64::from(left_values[row_index * INNER_WIDTH + inner_index])
                    * f64::from(right_values[inner_index * COLUMN_COUNT + column_index]);
            }
            exact[row_index * COLUMN_COUNT + column_index] = sum;
        }
    }
    exact
}

fn largest_gap(product: &[f32], exact: &[f64]) -> f64 {
    product
        .iter()
        .zip(exact)
        .map(|(element, exact_element)| (f64::from(*element) - exact_element).abs())
        .fold(0.0, f64::max)
}

/// Starting the runtime is what forbids TF32. Before that change a 21-row
/// product missed the float64 reference by about 1.5e-3.
#[test]
#[ignore = "runs one float32 product on the GPU after runtime start"]
fn should_keep_a_multi_row_float32_product_at_float32_precision() {
    if test_harness::skip_without(
        test_harness::PlatformRequirement::MetalGpu,
        "should_keep_a_multi_row_float32_product_at_float32_precision",
    ) {
        return;
    }
    let runtime = crate::MlxRuntime::initialize(
        crate::MlxMemoryLimits::new(1 << 30, 1 << 30).expect("the memory limits are valid"),
    )
    .expect("the runtime starts");
    let left_values = patterned_matrix(ROUTER_ROWS, INNER_WIDTH, 7);
    let right_values = patterned_matrix(INNER_WIDTH, COLUMN_COUNT, 1);
    let left = runtime
        .array_from_f32(&left_values, &[ROUTER_ROWS as i32, INNER_WIDTH as i32])
        .expect("the left matrix builds");
    let right = runtime
        .array_from_f32(&right_values, &[INNER_WIDTH as i32, COLUMN_COUNT as i32])
        .expect("the right matrix builds");
    let product = runtime.matmul(&left, &right).expect("the product builds");
    let product_values = product.to_vec_f32().expect("the product is read");
    let gap = largest_gap(&product_values, &exact_product(&left_values, &right_values));
    // 128 float32 additions of values near 1 land around a few millionths.
    // TF32, which this test exists to catch, misses by about a thousandth.
    assert!(
        gap < 1e-5,
        "a multi-row float32 product missed float32 precision by {gap:.3e}"
    );
}
