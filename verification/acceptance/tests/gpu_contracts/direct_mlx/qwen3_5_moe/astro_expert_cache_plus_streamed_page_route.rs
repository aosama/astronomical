use std::time::Duration;

use model_serving::{
    ExpertPageRoutePartition, QuantizedExpertPageManifest,
    Qwen3_5MoEAstroExpertCachePlusStreamedPageRoute,
    qwen3_5_moe_combine_partial_route_outputs_for_tests, qwen3_5_moe_unsorted_expert_weighted_sum,
};
use runtime_integration::MlxRuntime;
use tokio::time::timeout;

use mlx_bridge::MlxArray;

const ASTRO_EXPERT_CACHE_PLUS_STREAMED_PAGE_ROUTE_TEST_TIMEOUT: Duration = Duration::from_secs(30);
const PARTIAL_ROUTE_EXPERT_COUNT: usize = 5;
const PARTIAL_ROUTE_FEATURE_DIMENSION: i32 = 8;
const PARTIAL_ROUTE_TOP_K: i32 = 4;

#[tokio::test]
async fn should_preserve_weighted_expert_output_across_compact_retained_and_missing_routes() {
    timeout(
        ASTRO_EXPERT_CACHE_PLUS_STREAMED_PAGE_ROUTE_TEST_TIMEOUT,
        verify_compact_astro_expert_cache_plus_streamed_page_route_parity(),
    )
    .await
    .expect(
        "the astro-expert-cache-plus-streamed direct MLX contract must finish within 30 seconds",
    );
}

#[tokio::test]
async fn should_reject_a_astro_expert_cache_plus_streamed_route_with_an_empty_assignment_side() {
    timeout(
        ASTRO_EXPERT_CACHE_PLUS_STREAMED_PAGE_ROUTE_TEST_TIMEOUT,
        async {
            let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
            let runtime = direct_mlx_runtime();
            let retained_page_manifest = page_manifest(&[1, 3], &[u32::MAX, 0, u32::MAX, 1]);
            let selected_indices = runtime
                .array_from_u32(&[3, 1], &[1, 1, 2])
                .expect("selected expert indices should be valid");
            let selected_scores = runtime
                .array_from_f32(&[0.4, 0.6], &[1, 1, 2])
                .expect("selected expert scores should be valid");
            let route_partition = retained_page_manifest.partition_route_assignments(&[3, 1]);

            let route_error = build_route(
                &runtime,
                &selected_indices,
                &selected_scores,
                &route_partition,
                &retained_page_manifest,
                &retained_page_manifest,
            )
            .err()
            .expect("an empty missing side should be rejected before MLX indexing");

            assert!(
                route_error.to_string().contains("non-empty route sides"),
                "the typed boundary should explain the invalid empty side: {route_error}"
            );
        },
    )
    .await
    .expect("the empty-side contract must finish within 30 seconds");
}

#[tokio::test]
async fn should_reject_an_expert_absent_from_its_declared_astro_expert_cache_plus_streamed_page() {
    timeout(
        ASTRO_EXPERT_CACHE_PLUS_STREAMED_PAGE_ROUTE_TEST_TIMEOUT,
        async {
            let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
            let runtime = direct_mlx_runtime();
            let retained_page_manifest = page_manifest(&[1], &[u32::MAX, 0, u32::MAX, u32::MAX]);
            let missing_page_manifest = page_manifest(&[0], &[0, u32::MAX, u32::MAX, u32::MAX]);
            let selected_indices = runtime
                .array_from_u32(&[1, 3], &[1, 1, 2])
                .expect("selected expert indices should be valid");
            let selected_scores = runtime
                .array_from_f32(&[0.4, 0.6], &[1, 1, 2])
                .expect("selected expert scores should be valid");
            let malformed_partition = ExpertPageRoutePartition {
                retained_assignment_positions: vec![0],
                retained_expert_ids: vec![1],
                missing_assignment_positions: vec![1],
                missing_expert_ids: vec![3],
            };

            let route_error = build_route(
                &runtime,
                &selected_indices,
                &selected_scores,
                &malformed_partition,
                &retained_page_manifest,
                &missing_page_manifest,
            )
            .err()
            .expect("an expert absent from its declared page should be rejected");

            assert!(
                route_error.to_string().contains("routed expert is absent"),
                "the typed boundary should explain the absent expert: {route_error}"
            );
        },
    )
    .await
    .expect("the absent-expert contract must finish within 30 seconds");
}

async fn verify_compact_astro_expert_cache_plus_streamed_page_route_parity() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let runtime = direct_mlx_runtime();

    let retained_page_manifest = page_manifest(&[1, 3], &[u32::MAX, 0, u32::MAX, 1, u32::MAX]);
    let missing_page_manifest = page_manifest(&[0, 4], &[0, u32::MAX, u32::MAX, u32::MAX, 1]);
    let selected_expert_ids = [3, 0, 1, 4];
    let route_partition = retained_page_manifest.partition_route_assignments(&selected_expert_ids);
    let selected_indices = runtime
        .array_from_u32(&[3, 0, 1, 4], &[1, 1, 4])
        .expect("the selected expert indices should be valid");
    let selected_scores = runtime
        .array_from_f32(&[0.1, 0.2, 0.3, 0.4], &[1, 1, 4])
        .expect("the selected expert scores should be valid");

    eprintln!(
        "[astro-expert-cache-plus-streamed-page-route] status=progress phase=build_compact_route_arrays"
    );
    let astro_expert_cache_plus_streamed_page_route = build_route(
        &runtime,
        &selected_indices,
        &selected_scores,
        &route_partition,
        &retained_page_manifest,
        &missing_page_manifest,
    )
    .expect(
        "the retained and missing assignments should build one compact astro-expert-cache-plus-streamed route",
    );

    assert_compact_route_arrays(&astro_expert_cache_plus_streamed_page_route);

    let astro_expert_cache_plus_streamed_weighted_output =
        weighted_output_across_both_pages(&runtime, &astro_expert_cache_plus_streamed_page_route);
    let combined_weighted_output =
        weighted_output_from_one_global_gather(&runtime, &selected_indices, &selected_scores);

    let actual_astro_expert_cache_plus_streamed_output =
        astro_expert_cache_plus_streamed_weighted_output
            .to_vec_f32()
            .expect("the astro-expert-cache-plus-streamed weighted output should evaluate");
    let expected_combined_output = combined_weighted_output
        .to_vec_f32()
        .expect("the combined weighted output should evaluate");
    eprintln!(
        "[astro-expert-cache-plus-streamed-page-route] status=success astro_expert_cache_plus_streamed_output={actual_astro_expert_cache_plus_streamed_output:?} combined_output={expected_combined_output:?}"
    );
    assert_f32_close(
        &actual_astro_expert_cache_plus_streamed_output,
        &expected_combined_output,
    );
}

fn assert_compact_route_arrays(
    astro_expert_cache_plus_streamed_page_route: &Qwen3_5MoEAstroExpertCachePlusStreamedPageRoute,
) {
    assert_eq!(
        astro_expert_cache_plus_streamed_page_route
            .retained_page_slot_indices
            .shape(),
        vec![2]
    );
    assert_eq!(
        astro_expert_cache_plus_streamed_page_route
            .retained_scores
            .shape(),
        vec![2]
    );
    assert_eq!(
        astro_expert_cache_plus_streamed_page_route
            .missing_page_slot_indices
            .shape(),
        vec![2]
    );
    assert_eq!(
        astro_expert_cache_plus_streamed_page_route
            .missing_scores
            .shape(),
        vec![2]
    );
    assert_eq!(
        astro_expert_cache_plus_streamed_page_route
            .retained_page_slot_indices
            .to_vec_u32()
            .expect("retained page slots should evaluate"),
        vec![1, 0]
    );
    assert_eq!(
        astro_expert_cache_plus_streamed_page_route
            .missing_page_slot_indices
            .to_vec_u32()
            .expect("missing page slots should evaluate"),
        vec![0, 1]
    );
    assert_f32_close(
        &astro_expert_cache_plus_streamed_page_route
            .retained_scores
            .to_vec_f32()
            .expect("retained scores should evaluate"),
        &[0.1, 0.3],
    );
    assert_f32_close(
        &astro_expert_cache_plus_streamed_page_route
            .missing_scores
            .to_vec_f32()
            .expect("missing scores should evaluate"),
        &[0.2, 0.4],
    );
}

/// Weights each page's compact expert outputs by the route's scores, then adds
/// the two page outputs.
fn weighted_output_across_both_pages(
    runtime: &MlxRuntime,
    astro_expert_cache_plus_streamed_page_route: &Qwen3_5MoEAstroExpertCachePlusStreamedPageRoute,
) -> MlxArray {
    let retained_page_expert_outputs = runtime
        .array_from_f32(&[10.0, 30.0], &[2])
        .expect("retained expert outputs should be valid");
    let missing_page_expert_outputs = runtime
        .array_from_f32(&[0.0, 40.0], &[2])
        .expect("missing expert outputs should be valid");
    let retained_weighted_output = weighted_page_output(
        runtime,
        &retained_page_expert_outputs,
        &astro_expert_cache_plus_streamed_page_route.retained_page_slot_indices,
        &astro_expert_cache_plus_streamed_page_route.retained_scores,
    );
    let missing_weighted_output = weighted_page_output(
        runtime,
        &missing_page_expert_outputs,
        &astro_expert_cache_plus_streamed_page_route.missing_page_slot_indices,
        &astro_expert_cache_plus_streamed_page_route.missing_scores,
    );
    runtime
        .add(&retained_weighted_output, &missing_weighted_output)
        .expect("retained and missing weighted outputs should combine")
}

/// The reference the compact route must match: one gather over every selected
/// expert of a global output vector, weighted once and summed.
fn weighted_output_from_one_global_gather(
    runtime: &MlxRuntime,
    selected_indices: &MlxArray,
    selected_scores: &MlxArray,
) -> MlxArray {
    let global_expert_outputs = runtime
        .array_from_f32(&[0.0, 10.0, 20.0, 30.0, 40.0], &[5])
        .expect("global expert outputs should be valid");
    let flattened_selected_indices = runtime
        .reshape(selected_indices, &[4])
        .expect("selected indices should flatten");
    let flattened_selected_scores = runtime
        .reshape(selected_scores, &[4])
        .expect("selected scores should flatten");
    let selected_global_outputs = runtime
        .take_axis(&global_expert_outputs, &flattened_selected_indices, 0)
        .expect("the combined route should gather global expert outputs");
    let combined_weighted_assignments = runtime
        .multiply(&selected_global_outputs, &flattened_selected_scores)
        .expect("the combined route should weight every assignment once");
    runtime
        .sum_axis(&combined_weighted_assignments, 0, false)
        .expect("the combined route should sum weighted assignments")
}

fn build_route(
    runtime: &MlxRuntime,
    selected_indices: &MlxArray,
    selected_scores: &MlxArray,
    route_partition: &ExpertPageRoutePartition,
    retained_page_manifest: &QuantizedExpertPageManifest,
    missing_page_manifest: &QuantizedExpertPageManifest,
) -> Result<Qwen3_5MoEAstroExpertCachePlusStreamedPageRoute, runtime_integration::MlxRuntimeError> {
    model_serving::expert_paging::build_streamed_page_route_arrays(
        runtime,
        selected_indices,
        selected_scores,
        route_partition,
        retained_page_manifest,
        missing_page_manifest,
        "build Qwen3.5-MoE astro-expert-cache-plus-streamed expert page route",
        "remap Qwen3.5-MoE expert page slots",
    )
}

fn direct_mlx_runtime() -> MlxRuntime {
    crate::common::initialize_direct_mlx_test_runtime_without_guard()
}

fn page_manifest(
    expert_ids: &[usize],
    page_slot_by_global_expert_id: &[u32],
) -> QuantizedExpertPageManifest {
    QuantizedExpertPageManifest {
        expert_ids: expert_ids.to_vec(),
        page_slot_by_global_expert_id: page_slot_by_global_expert_id.to_vec(),
        source_manifests: Vec::new(),
        payload_byte_count: 1,
    }
}

fn weighted_page_output(
    runtime: &MlxRuntime,
    page_expert_outputs: &MlxArray,
    page_slot_indices: &MlxArray,
    assignment_scores: &MlxArray,
) -> MlxArray {
    // This mirrors the production route's observable weighted sum while keeping
    // the fixture independent of model projection geometry and model artifacts.
    let selected_page_outputs = runtime
        .take_axis(page_expert_outputs, page_slot_indices, 0)
        .expect("compact page slots should gather expert outputs");
    let weighted_assignments = runtime
        .multiply(&selected_page_outputs, assignment_scores)
        .expect("compact expert outputs should multiply by matching scores");
    runtime
        .sum_axis(&weighted_assignments, 0, false)
        .expect("compact weighted assignments should sum")
}

fn assert_f32_close(actual_values: &[f32], expected_values: &[f32]) {
    assert_eq!(actual_values.len(), expected_values.len());
    for (actual_value, expected_value) in actual_values.iter().zip(expected_values) {
        let comparison_scale = expected_value.abs().max(1.0);
        assert!(
            (*actual_value - *expected_value).abs() <= 1e-6 * comparison_scale,
            "expected {actual_value} to be close to {expected_value}"
        );
    }
}

/// Issue #373: the mixed decode route must produce the same assignment rows in
/// the same order as the single-page route, so one weighted reduction consumes
/// identical values and mixed serving cannot change generated tokens through
/// floating-point reassociation.
///
/// The arithmetic below is the production chain: unweighted per-assignment rows
/// from each page, one gather restoring the original assignment order, then one
/// weighted reduction with the original scores.
#[tokio::test]
async fn should_restore_single_page_assignment_order_across_partial_routes() {
    timeout(
        ASTRO_EXPERT_CACHE_PLUS_STREAMED_PAGE_ROUTE_TEST_TIMEOUT,
        verify_partial_routes_restore_single_page_assignment_order(),
    )
    .await
    .expect("the partial-route order contract must finish within 30 seconds");
}

async fn verify_partial_routes_restore_single_page_assignment_order() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let runtime = direct_mlx_runtime();

    let retained_page_manifest = page_manifest(&[1, 3], &[u32::MAX, 0, u32::MAX, 1, u32::MAX]);
    let missing_page_manifest = page_manifest(&[0, 4], &[0, u32::MAX, u32::MAX, u32::MAX, 1]);
    let selected_expert_ids = [3_usize, 0, 1, 4];
    let route_partition = retained_page_manifest.partition_route_assignments(&selected_expert_ids);
    let selected_indices = runtime
        .array_from_u32(&[3, 0, 1, 4], &[1, 1, PARTIAL_ROUTE_TOP_K])
        .expect("the selected expert indices should be valid");
    let selected_scores = runtime
        .array_from_f32(&[0.1, 0.2, 0.3, 0.4], &[1, 1, PARTIAL_ROUTE_TOP_K])
        .expect("the selected expert scores should be valid");

    let astro_expert_cache_plus_streamed_page_route = build_route(
        &runtime,
        &selected_indices,
        &selected_scores,
        &route_partition,
        &retained_page_manifest,
        &missing_page_manifest,
    )
    .expect("the partial route should build");

    let combined_rows = restore_single_page_order_rows(
        &runtime,
        &astro_expert_cache_plus_streamed_page_route,
        &route_partition,
    );

    // Mixed result: one weighted reduction over the restored order.
    let mixed_output =
        qwen3_5_moe_unsorted_expert_weighted_sum(&runtime, &combined_rows, &selected_scores)
            .expect("the mixed route should reduce once with the original scores");

    let (expected_assignment_rows, expected_output) =
        single_page_baseline_rows_and_output(&runtime, &selected_indices, &selected_scores);

    assert_eq!(
        combined_rows.shape(),
        expected_assignment_rows.shape(),
        "the mixed route must restore the single-page assignment shape"
    );
    assert_eq!(
        mixed_output
            .to_vec_f32()
            .expect("mixed output should evaluate"),
        expected_output
            .to_vec_f32()
            .expect("single-page output should evaluate"),
        "the mixed route must reproduce the single-page output bit-identically"
    );
}

/// Gathers each page's compact rows, then restores the original assignment
/// order across both pages.
fn restore_single_page_order_rows(
    runtime: &MlxRuntime,
    astro_expert_cache_plus_streamed_page_route: &Qwen3_5MoEAstroExpertCachePlusStreamedPageRoute,
    route_partition: &ExpertPageRoutePartition,
) -> MlxArray {
    // Each page stores its experts in compact slot order, so the test
    // builds one output tensor per page from the global expert rows its
    // manifest names. Gathering with page slot indices against a global-ID
    // tensor would silently read the wrong experts.
    let retained_page_outputs = page_expert_outputs(runtime, &[1, 3]);
    let missing_page_outputs = page_expert_outputs(runtime, &[0, 4]);

    // Production rows are [batch, token, assignment, feature]; decode is
    // one batch of one token, so each side reshapes its compact gather to
    // that shape before combining.
    let retained_rows = compact_page_rows(
        runtime,
        &retained_page_outputs,
        &astro_expert_cache_plus_streamed_page_route.retained_page_slot_indices,
    );
    let missing_rows = compact_page_rows(
        runtime,
        &missing_page_outputs,
        &astro_expert_cache_plus_streamed_page_route.missing_page_slot_indices,
    );

    let concatenated_position_by_assignment =
        build_concatenated_position_by_assignment(route_partition);
    qwen3_5_moe_combine_partial_route_outputs_for_tests(
        runtime,
        &retained_rows,
        &missing_rows,
        &concatenated_position_by_assignment,
    )
    .expect("the partial route rows should restore single-page order")
}

/// Baseline: one gather over every assignment in original order, then the same
/// weighted reduction. Returns the gathered assignment rows and the reduction.
fn single_page_baseline_rows_and_output(
    runtime: &MlxRuntime,
    selected_indices: &MlxArray,
    selected_scores: &MlxArray,
) -> (MlxArray, MlxArray) {
    let flattened_indices = runtime
        .reshape(selected_indices, &[PARTIAL_ROUTE_TOP_K])
        .expect("selected indices should flatten");
    let global_outputs = global_expert_outputs(runtime);
    let expected_rows = runtime
        .take_axis(&global_outputs, &flattened_indices, 0)
        .expect("the single-page route should gather every assignment");
    let expected_assignment_rows = runtime
        .reshape(
            &expected_rows,
            &[1, 1, PARTIAL_ROUTE_TOP_K, PARTIAL_ROUTE_FEATURE_DIMENSION],
        )
        .expect("the single-page rows should take the production assignment shape");
    let expected_output = qwen3_5_moe_unsorted_expert_weighted_sum(
        runtime,
        &expected_assignment_rows,
        selected_scores,
    )
    .expect("the single-page route should reduce once with the original scores");
    (expected_assignment_rows, expected_output)
}

fn global_expert_row(expert_id: usize) -> Vec<f32> {
    (0..PARTIAL_ROUTE_FEATURE_DIMENSION as usize)
        .map(|feature_index| {
            ((expert_id * PARTIAL_ROUTE_FEATURE_DIMENSION as usize + feature_index) % 17) as f32
                * 0.25
                - 1.5
        })
        .collect()
}

fn global_expert_outputs(runtime: &MlxRuntime) -> MlxArray {
    let mut global_values = Vec::new();
    for expert_id in 0..PARTIAL_ROUTE_EXPERT_COUNT {
        global_values.extend(global_expert_row(expert_id));
    }
    runtime
        .array_from_f32(
            &global_values,
            &[
                PARTIAL_ROUTE_EXPERT_COUNT as i32,
                PARTIAL_ROUTE_FEATURE_DIMENSION,
            ],
        )
        .expect("the global expert outputs should be valid")
}

/// One row per listed expert, in the listed order.
fn page_expert_outputs(runtime: &MlxRuntime, page_expert_ids: &[usize]) -> MlxArray {
    let mut page_values = Vec::new();
    for page_expert_id in page_expert_ids {
        page_values.extend(global_expert_row(*page_expert_id));
    }
    runtime
        .array_from_f32(
            &page_values,
            &[
                page_expert_ids.len() as i32,
                PARTIAL_ROUTE_FEATURE_DIMENSION,
            ],
        )
        .expect("the page outputs should be valid")
}

fn compact_page_rows(
    runtime: &MlxRuntime,
    page_outputs: &MlxArray,
    page_slot_indices: &MlxArray,
) -> MlxArray {
    let assignment_count = page_slot_indices.shape()[0];
    let selected_rows = runtime
        .take_axis(page_outputs, page_slot_indices, 0)
        .expect("compact page slots should gather expert outputs");
    runtime
        .reshape(
            &selected_rows,
            &[
                1,
                1,
                assignment_count as i32,
                PARTIAL_ROUTE_FEATURE_DIMENSION,
            ],
        )
        .expect("compact rows should take the production assignment shape")
}

fn build_concatenated_position_by_assignment(
    route_partition: &ExpertPageRoutePartition,
) -> Vec<usize> {
    let mut concatenated_position_by_assignment = vec![0_usize; PARTIAL_ROUTE_TOP_K as usize];
    for (retained_row, assignment_position) in route_partition
        .retained_assignment_positions
        .iter()
        .enumerate()
    {
        concatenated_position_by_assignment[*assignment_position] = retained_row;
    }
    for (missing_row, assignment_position) in route_partition
        .missing_assignment_positions
        .iter()
        .enumerate()
    {
        concatenated_position_by_assignment[*assignment_position] =
            route_partition.retained_assignment_positions.len() + missing_row;
    }
    concatenated_position_by_assignment
}
