use std::collections::BTreeSet;
use std::path::Path;

use super::package_slicing::{
    PackageSlice, has_direct_mlx_lane_feature, slice_classified_packages, slice_packages_by_weight,
    slice_weighted_packages,
};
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

#[test]
fn should_detect_non_empty_direct_mlx_lane_feature_only_in_astronomical_metadata() {
    let direct_mlx_manifest = "[package]\nname = \"engine\"\n\n[package.metadata.astronomical]\ndirect-mlx-lane-feature = \"direct-mlx\" # gpu\n";
    let custom_feature_manifest =
        "[package.metadata.astronomical] # metadata\ndirect-mlx-lane-feature = 'mlx'\n";
    let wrong_section_manifest = "[features]\ndirect-mlx-lane-feature = \"direct-mlx\"\n";
    let commented_manifest =
        "[package.metadata.astronomical]\n# direct-mlx-lane-feature = \"direct-mlx\"\n";
    let empty_value_manifest = "[package.metadata.astronomical]\ndirect-mlx-lane-feature = \"\"\n";

    assert!(has_direct_mlx_lane_feature(direct_mlx_manifest));
    assert!(has_direct_mlx_lane_feature(custom_feature_manifest));
    assert!(!has_direct_mlx_lane_feature(wrong_section_manifest));
    assert!(!has_direct_mlx_lane_feature(commented_manifest));
    assert!(!has_direct_mlx_lane_feature(empty_value_manifest));
    assert!(!has_direct_mlx_lane_feature(""));
}

#[test]
fn should_balance_direct_mlx_and_non_direct_mlx_groups_independently() {
    // A single global snake pass on [cpu-big(100), gpu-a(90), gpu-b(80), cpu-small(10)]
    // puts gpu-a and gpu-b together on slice 2; separate passes split them evenly.
    let direct_mlx = vec![("gpu-a".to_owned(), 90), ("gpu-b".to_owned(), 80)];
    let non_direct_mlx = vec![("cpu-big".to_owned(), 100), ("cpu-small".to_owned(), 10)];

    let slice_one = slice_classified_packages(
        &direct_mlx,
        &non_direct_mlx,
        PackageSlice {
            slice_index: 1,
            slice_count: 2,
        },
    );
    let slice_two = slice_classified_packages(
        &direct_mlx,
        &non_direct_mlx,
        PackageSlice {
            slice_index: 2,
            slice_count: 2,
        },
    );

    assert_eq!(slice_one, names(&["gpu-a", "cpu-big"]));
    assert_eq!(slice_two, names(&["gpu-b", "cpu-small"]));
    assert!(slice_one.is_disjoint(&slice_two));
}

#[test]
fn should_read_manifests_to_split_direct_mlx_packages_across_slices() {
    let sandbox = tempfile::tempdir().expect("tempdir");
    let graph = fictional_graph();
    write_fixture_package(
        sandbox.path(),
        "crates/core",
        "[package.metadata.astronomical]\ndirect-mlx-lane-feature = \"direct-mlx\"\n",
        100,
    );
    write_fixture_package(
        sandbox.path(),
        "crates/engine",
        "[package.metadata.astronomical]\ndirect-mlx-lane-feature = \"direct-mlx\"\n",
        90,
    );
    write_fixture_package(
        sandbox.path(),
        "apps/daemon",
        "[package.metadata.astronomical]\ntest-lanes = [\"integration\"]\n",
        500,
    );

    let selected_packages = names(&["core", "engine", "daemon"]);
    let slice_one = slice_packages_by_weight(
        &selected_packages,
        &graph,
        sandbox.path(),
        PackageSlice {
            slice_index: 1,
            slice_count: 2,
        },
    );
    let slice_two = slice_packages_by_weight(
        &selected_packages,
        &graph,
        sandbox.path(),
        PackageSlice {
            slice_index: 2,
            slice_count: 2,
        },
    );

    assert_eq!(slice_one, names(&["core", "daemon"]));
    assert_eq!(slice_two, names(&["engine"]));
    assert!(slice_one.is_disjoint(&slice_two));
}

#[test]
fn should_handle_empty_direct_mlx_or_non_direct_mlx_group() {
    let gpu_only = vec![("gpu-a".to_owned(), 90), ("gpu-b".to_owned(), 80)];
    assert_eq!(
        slice_classified_packages(
            &gpu_only,
            &[],
            PackageSlice {
                slice_index: 1,
                slice_count: 2,
            }
        ),
        names(&["gpu-a"])
    );
    assert_eq!(
        slice_classified_packages(
            &[],
            &[],
            PackageSlice {
                slice_index: 1,
                slice_count: 2,
            }
        ),
        BTreeSet::new()
    );
}

fn write_fixture_package(
    repository_root: &Path,
    relative_directory: &str,
    manifest_text: &str,
    source_bytes: usize,
) {
    let package_directory = repository_root.join(relative_directory);
    let source_directory = package_directory.join("src");
    std::fs::create_dir_all(&source_directory).expect("create src dir");
    std::fs::write(package_directory.join("Cargo.toml"), manifest_text).expect("write Cargo.toml");
    std::fs::write(source_directory.join("lib.rs"), vec![b'x'; source_bytes])
        .expect("write lib.rs");
}
