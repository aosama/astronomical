use engine_core::speculative_decoding::dflash_drafter::DraftTree;
use engine_core::speculative_decoding::tree_rows::{KeptChain, TreeRows};

/// Anchor 7 with two children (10, 11); 10 has child 20, 20 has child 30.
fn branching_tree() -> TreeRows {
    TreeRows::from_draft_tree(
        7,
        &DraftTree {
            token_ids: vec![10, 11, 20, 30],
            parent_indices: vec![None, None, Some(0), Some(2)],
            depths: vec![0, 0, 1, 2],
            reach_probabilities: vec![0.9, 0.8, 0.7, 0.6],
        },
    )
}

#[test]
fn should_layout_tree_rows_positions_ancestor_visibility_and_convolution_windows() {
    let rows = branching_tree();
    assert_eq!(rows.token_ids, vec![7, 10, 11, 20, 30]);
    assert_eq!(
        rows.parent_rows,
        vec![None, Some(0), Some(0), Some(1), Some(3)]
    );
    assert_eq!(rows.depths, vec![0, 1, 1, 2, 3]);
    assert_eq!(rows.positions(100), vec![100, 101, 101, 102, 103]);

    let visibility = rows.ancestor_visibility();
    let visible_columns = |target_row: usize| -> Vec<usize> {
        (0..5)
            .filter(|&column| visibility[target_row * 5 + column])
            .collect()
    };
    assert_eq!(visible_columns(0), vec![0]);
    assert_eq!(visible_columns(2), vec![0, 2]);
    assert_eq!(visible_columns(4), vec![0, 1, 3, 4]);

    // Window 4: state rows 0..3 precede tree rows, which start at index 3.
    let conv_sources = rows.convolution_window_sources(4);
    assert_eq!(&conv_sources[0..4], &[0, 1, 2, 3]);
    assert_eq!(&conv_sources[8..12], &[1, 2, 3, 5]);
    assert_eq!(&conv_sources[16..20], &[3, 4, 6, 7]);

    let empty_tree_rows = TreeRows::from_draft_tree(5, &DraftTree::default());
    assert_eq!(empty_tree_rows.row_count(), 1);
    assert_eq!(
        empty_tree_rows.convolution_window_sources(4),
        vec![0, 1, 2, 3]
    );
    assert_eq!(empty_tree_rows.kept_chain(&[8]).rows, vec![0]);
}

#[test]
fn should_extract_kept_chains_across_partial_full_and_rejected_target_picks() {
    let rows = branching_tree();
    assert_eq!(
        rows.kept_chain(&[10, 20, 0, 99, 0]),
        KeptChain {
            rows: vec![0, 1, 3],
            next_token_id: 99,
        }
    );
    assert_eq!(
        rows.kept_chain(&[10, 20, 0, 30, 55]),
        KeptChain {
            rows: vec![0, 1, 3, 4],
            next_token_id: 55,
        }
    );
    assert_eq!(
        rows.kept_chain(&[42, 0, 0, 0, 0]),
        KeptChain {
            rows: vec![0],
            next_token_id: 42,
        }
    );
}

#[test]
fn should_merge_copied_chains_build_linear_chains_and_identify_tree_topologies() {
    let mut shared_copy = branching_tree();
    assert_eq!(shared_copy.add_copied_chain(&[10, 20, 40, 50]), 2);
    assert_eq!(shared_copy.token_ids[5..], [40, 50]);
    assert_eq!(shared_copy.parent_rows[5..], [Some(3), Some(5)]);
    assert_eq!(shared_copy.depths[5..], [3, 4]);

    let mut fresh_branch = branching_tree();
    assert_eq!(fresh_branch.add_copied_chain(&[99, 98]), 2);
    assert_eq!(fresh_branch.parent_rows[5..], [Some(0), Some(5)]);

    let mut duplicate_copy = branching_tree();
    assert_eq!(duplicate_copy.add_copied_chain(&[10, 20, 30]), 0);
    assert_eq!(duplicate_copy.add_copied_chain(&[]), 0);
    assert_eq!(duplicate_copy.row_count(), 5);

    let linear = TreeRows::from_linear_chain(7, &[10, 20, 30]);
    assert_eq!(linear.token_ids, vec![7, 10, 20, 30]);
    assert_eq!(linear.parent_rows, vec![None, Some(0), Some(1), Some(2)]);
    assert_eq!(linear.depths, vec![0, 1, 2, 3]);
    assert!(linear.is_linear_chain());

    let anchor_only = TreeRows::from_linear_chain(7, &[]);
    assert_eq!(anchor_only.token_ids, vec![7]);
    assert!(anchor_only.is_linear_chain());
    assert!(!branching_tree().is_linear_chain());
    let uninitialized = TreeRows {
        token_ids: Vec::new(),
        parent_rows: Vec::new(),
        depths: Vec::new(),
    };
    assert!(!uninitialized.is_linear_chain());
}
