use super::build_tree_sparse_block_geometry;

#[test]
fn should_build_exact_block_geometry_when_no_block_completes_inside_tree() {
    let parents = [None, Some(0), Some(0), Some(1)];
    let sparse_block_geometry = build_tree_sparse_block_geometry(&parents, 4096, 4);
    assert_eq!(sparse_block_geometry.past_complete_blocks, 1024);
    assert_eq!(sparse_block_geometry.past_tail_len, 0);
    assert_eq!(sparse_block_geometry.max_extra_blocks, 0);
    assert_eq!(sparse_block_geometry.extra_blocks_per_row, vec![0, 0, 0, 0]);
    assert_eq!(
        sparse_block_geometry.suffix_column_gate_blocks,
        vec![
            -1, -2, -2, -2, // row 0: [0]
            -1, -1, -2, -2, // row 1: [0, 1]
            -1, -2, -1, -2, // row 2: [0, 2]
            -1, -1, -2, -1, // row 3: [0, 1, 3]
        ]
    );
}

#[test]
fn should_map_mid_tree_completed_blocks_separately_per_branch() {
    let parents = [None, Some(0), Some(0)];
    let sparse_block_geometry = build_tree_sparse_block_geometry(&parents, 4099, 4);
    assert_eq!(sparse_block_geometry.past_complete_blocks, 1024);
    assert_eq!(sparse_block_geometry.past_tail_len, 3);
    assert_eq!(sparse_block_geometry.max_extra_blocks, 1);
    assert_eq!(sparse_block_geometry.extra_blocks_per_row, vec![1, 1, 1]);
    assert_eq!(
        sparse_block_geometry.extra_block_source_indices[0],
        vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    );
    assert_eq!(
        sparse_block_geometry.suffix_column_gate_blocks,
        vec![
            1024, 1024, 1024, 1024, -2, -2, // row 0
            1024, 1024, 1024, 1024, -1, -2, // row 1
            1024, 1024, 1024, 1024, -2, -1, // row 2
        ]
    );
}

#[test]
fn should_zero_pad_shorter_rows_when_divergent_branches_complete_distinct_blocks() {
    // context_offset = 4097 (past_tail_len = 1), compress_ratio = 4.
    // Branch A: 0 -> 1 -> 3 (3 tokens -> suffix_len = 4 -> completes 1 extra block from [tail0, row0, row1, row3]).
    // Branch B: 0 -> 2 -> 4 (3 tokens -> suffix_len = 4 -> completes 1 extra block from [tail0, row0, row2, row4]).
    // Rows 0, 1, 2 have suffix_len <= 3 -> extra_blocks = 0 (padded with 0s in slot 0).
    let parents = [None, Some(0), Some(0), Some(1), Some(2)];
    let sparse_block_geometry = build_tree_sparse_block_geometry(&parents, 4097, 4);
    assert_eq!(sparse_block_geometry.max_extra_blocks, 1);
    assert_eq!(
        sparse_block_geometry.extra_blocks_per_row,
        vec![0, 0, 0, 1, 1]
    );
    assert_eq!(
        sparse_block_geometry.extra_block_source_indices[0],
        vec![
            0, 0, 0, 0, // row 0 padded
            0, 0, 0, 0, // row 1 padded
            0, 0, 0, 0, // row 2 padded
            0, 1, 2, 4, // row 3: [tail0(0), row0(1), row1(2), row3(4)]
            0, 1, 3, 5, // row 4: [tail0(0), row0(1), row2(3), row4(5)]
        ]
    );
}

#[test]
fn should_handle_empty_tree_and_zero_context_offset_boundaries() {
    let empty_geometry = build_tree_sparse_block_geometry(&[], 0, 4);
    assert_eq!(empty_geometry.row_count, 0);
    assert_eq!(empty_geometry.max_extra_blocks, 0);
    assert!(empty_geometry.extra_block_source_indices.is_empty());
    assert!(empty_geometry.suffix_column_gate_blocks.is_empty());
}
