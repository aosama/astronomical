use std::collections::BTreeSet;

use super::package_slicing::{PackageSlice, slice_packages_by_weight, slice_weighted_packages};
use super::workspace_graph_tests::fictional_graph;

fn names(values: &[&str]) -> BTreeSet<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

#[test]
fn should_parse_valid_one_based_package_slices_and_reject_invalid_forms() {
    assert_eq!(
        PackageSlice::parse("1/2"),
        Ok(PackageSlice {
            slice_index: 1,
            slice_count: 2
        })
    );
    assert_eq!(
        PackageSlice::parse("2/2"),
        Ok(PackageSlice {
            slice_index: 2,
            slice_count: 2
        })
    );
    for invalid_slice in ["", "2", "0/2", "3/2", "1/0", "a/2", "1/b"] {
        assert!(
            PackageSlice::parse(invalid_slice).is_err(),
            "{invalid_slice} should be rejected"
        );
    }
}

#[test]
fn should_partition_weighted_packages_disjointly_in_snake_order() {
    let weighted = vec![
        ("daemon".to_owned(), 68_000),
        ("serving".to_owned(), 22_000),
        ("hybrid".to_owned(), 20_000),
        ("engine".to_owned(), 16_000),
        ("format".to_owned(), 15_000),
        ("protocol".to_owned(), 14_000),
    ];
    let slice_one = slice_weighted_packages(
        &weighted,
        PackageSlice {
            slice_index: 1,
            slice_count: 2,
        },
    );
    let slice_two = slice_weighted_packages(
        &weighted,
        PackageSlice {
            slice_index: 2,
            slice_count: 2,
        },
    );
    // Snake order on [daemon(0), serving(1), hybrid(2), engine(3), format(4), protocol(5)]:
    // row 0: 1, 2 -> daemon in 1, serving in 2
    // row 1: 2, 1 -> hybrid in 2, engine in 1
    // row 2: 1, 2 -> format in 1, protocol in 2
    assert_eq!(slice_one, names(&["daemon", "engine", "format"]));
    assert_eq!(slice_two, names(&["hybrid", "protocol", "serving"]));
    assert!(slice_one.is_disjoint(&slice_two));
}

#[test]
fn should_handle_empty_and_single_package_selections_cleanly() {
    let sandbox = tempfile::tempdir().expect("tempdir");
    let graph = fictional_graph();
    assert_eq!(
        slice_packages_by_weight(
            &BTreeSet::new(),
            &graph,
            sandbox.path(),
            PackageSlice {
                slice_index: 1,
                slice_count: 2
            }
        ),
        BTreeSet::new()
    );
    assert_eq!(
        slice_packages_by_weight(
            &names(&["engine"]),
            &graph,
            sandbox.path(),
            PackageSlice {
                slice_index: 1,
                slice_count: 2
            }
        ),
        names(&["engine"])
    );
    assert_eq!(
        slice_packages_by_weight(
            &names(&["engine"]),
            &graph,
            sandbox.path(),
            PackageSlice {
                slice_index: 2,
                slice_count: 2
            }
        ),
        BTreeSet::new()
    );
}
