use crate::github_actions_cache_prune::{
    Deletion, DeletionReason, GithubActionsCacheEntry, PruneOptions, completion_log_line,
    deletion_log_line, deletion_plan, family_of_key, parse_github_actions_cache_list_tsv,
    parse_prune_arguments,
};

const DEFAULT_REF: &str = "refs/heads/main";

fn cache_entry(
    id: u64,
    key: &str,
    ref_name: &str,
    created_at: &str,
    size_bytes: u64,
) -> GithubActionsCacheEntry {
    GithubActionsCacheEntry {
        id,
        key: key.to_owned(),
        ref_name: ref_name.to_owned(),
        created_at: created_at.to_owned(),
        size_bytes,
    }
}

fn argument_list(arguments: &[&str]) -> std::vec::IntoIter<String> {
    arguments
        .iter()
        .map(|argument| (*argument).to_owned())
        .collect::<Vec<_>>()
        .into_iter()
}

#[test]
fn should_classify_cache_key_families_per_platform_and_package() {
    for (cache_key, expected_family) in [
        (
            "astronomical-v2-xtask-binary-macOS-ARM64-digest",
            "xtask-binary-macOS-ARM64",
        ),
        (
            "astronomical-v2-xtask-binary-Linux-X64-digest",
            "xtask-binary-Linux-X64",
        ),
        (
            "astronomical-v2-sccache-macOS-ARM64-toolchain-lock",
            "sccache-macOS-ARM64",
        ),
        (
            "astronomical-v2-sccache-Linux-X64-toolchain-lock",
            "sccache-Linux-X64",
        ),
        (
            "astronomical-v2-sccache-Linux-ARM64-toolchain-lock",
            "sccache-Linux-ARM64",
        ),
        (
            "astronomical-v2-native-build-macOS-ARM64-identity",
            "native-build-macOS-ARM64",
        ),
        (
            "astronomical-v2-metal-shader-s1-macOS-ARM64-27.2-abc123",
            "metal-shader-s1-macOS-ARM64",
        ),
        (
            "astronomical-v2-cargo-downloads-macOS",
            "cargo-downloads-macOS",
        ),
        ("astronomical-v2-swiftpm", "swiftpm"),
        ("something-else", "something"),
    ] {
        assert_eq!(family_of_key(cache_key), expected_family);
    }

    // Menu and thin-talk SwiftPM entries share no bytes; keeping separate family segments
    // stops keep-one-per-family pruning from evicting them in alternation.
    let thin_talk_family =
        family_of_key("astronomical-v2-swiftpm-thin-talk-macOS-ARM64-toolchain-package-sources");
    let menu_family =
        family_of_key("astronomical-v2-swiftpm-macOS-ARM64-toolchain-package-sources");
    assert_eq!(thin_talk_family, "swiftpm-thin-talk-macOS-ARM64");
    assert_eq!(menu_family, "swiftpm-macOS-ARM64");
    assert_ne!(thin_talk_family, menu_family);
}

#[test]
fn should_keep_separate_family_slots_for_distinct_swiftpm_and_runner_families() {
    let swiftpm_and_runner_entries = [
        cache_entry(
            1,
            "astronomical-v2-swiftpm-macOS-ARM64-menu",
            DEFAULT_REF,
            "2026-10-31T15:00:00Z",
            100,
        ),
        cache_entry(
            2,
            "astronomical-v2-swiftpm-thin-talk-macOS-ARM64-app",
            DEFAULT_REF,
            "2026-10-31T15:05:00Z",
            100,
        ),
        cache_entry(
            3,
            "astronomical-v2-sccache-macOS-ARM64-a",
            DEFAULT_REF,
            "2026-10-02",
            100,
        ),
        cache_entry(
            4,
            "astronomical-v2-sccache-Linux-X64-a",
            DEFAULT_REF,
            "2026-10-03",
            100,
        ),
        cache_entry(
            5,
            "astronomical-v2-sccache-Linux-ARM64-a",
            DEFAULT_REF,
            "2026-10-04",
            100,
        ),
    ];
    assert!(deletion_plan(&swiftpm_and_runner_entries, DEFAULT_REF).is_empty());
}

#[test]
fn should_apply_default_and_feature_ref_keep_counts_per_family() {
    let feature_ref = "refs/heads/feature";
    // native-build keeps two newest on main and one newest on non-default refs.
    let native_entries = [
        cache_entry(
            1,
            "astronomical-v2-native-build-macOS-a",
            DEFAULT_REF,
            "2026-10-01",
            100,
        ),
        cache_entry(
            2,
            "astronomical-v2-native-build-macOS-b",
            DEFAULT_REF,
            "2026-10-02",
            100,
        ),
        cache_entry(
            3,
            "astronomical-v2-native-build-macOS-c",
            DEFAULT_REF,
            "2026-10-03",
            100,
        ),
        cache_entry(
            4,
            "astronomical-v2-native-build-macOS-d",
            feature_ref,
            "2026-10-04",
            100,
        ),
        cache_entry(
            5,
            "astronomical-v2-native-build-macOS-e",
            feature_ref,
            "2026-10-05",
            100,
        ),
    ];
    let native_deleted_ids: Vec<u64> = deletion_plan(&native_entries, DEFAULT_REF)
        .into_iter()
        .map(|deletion| deletion.id)
        .collect();
    assert_eq!(native_deleted_ids, vec![4, 1]);

    // sccache keeps zero non-default-ref entries and only the single newest on main.
    let sccache_entries = [
        cache_entry(
            1,
            "astronomical-v2-sccache-macOS-a",
            feature_ref,
            "2026-10-05",
            100,
        ),
        cache_entry(
            2,
            "astronomical-v2-sccache-macOS-b",
            DEFAULT_REF,
            "2026-10-01",
            100,
        ),
        cache_entry(
            3,
            "astronomical-v2-sccache-macOS-c",
            DEFAULT_REF,
            "2026-10-02",
            100,
        ),
    ];
    let sccache_deleted_ids: Vec<u64> = deletion_plan(&sccache_entries, DEFAULT_REF)
        .into_iter()
        .map(|deletion| deletion.id)
        .collect();
    assert_eq!(sccache_deleted_ids, vec![1, 2]);
}

#[test]
fn should_evict_oversize_sccache_entries_across_platforms_without_capping_other_families() {
    let macos_sccache_entries = [
        cache_entry(
            1,
            "astronomical-v2-sccache-macOS-newest",
            DEFAULT_REF,
            "2026-10-09",
            1_400_000_000,
        ),
        cache_entry(
            2,
            "astronomical-v2-sccache-macOS-older",
            DEFAULT_REF,
            "2026-10-01",
            100_000_000,
        ),
    ];
    let macos_plan = deletion_plan(&macos_sccache_entries, DEFAULT_REF);
    assert_eq!(macos_plan.len(), 1);
    assert_eq!(macos_plan[0].id, 1);
    assert_eq!(macos_plan[0].reason, DeletionReason::Oversize);

    let linux_sccache_entries = [cache_entry(
        1,
        "astronomical-v2-sccache-Linux-X64-huge",
        DEFAULT_REF,
        "2026-10-09",
        1_400_000_000,
    )];
    let linux_plan = deletion_plan(&linux_sccache_entries, DEFAULT_REF);
    assert_eq!(linux_plan.len(), 1);
    assert_eq!(linux_plan[0].reason, DeletionReason::Oversize);

    let huge_native_entry = [cache_entry(
        1,
        "astronomical-v2-native-build-macOS-huge",
        "refs/heads/feature",
        "2026-10-09",
        u64::MAX / 4,
    )];
    assert!(deletion_plan(&huge_native_entry, DEFAULT_REF).is_empty());
}

#[test]
fn should_parse_cache_list_tsv_and_prune_cli_arguments() {
    let tsv_text = "7\tastronomical-v2-sccache-macOS-a\trefs/heads/main\t2026-10-01T00:00:00Z\t123456\n\
                    9\tastronomical-v2-native-build-macOS-b\trefs/heads/feature\t2026-10-02T00:00:00Z\t42\n";
    let parsed_entries = parse_github_actions_cache_list_tsv(tsv_text);
    assert_eq!(parsed_entries.len(), 2);
    assert_eq!(parsed_entries[0].id, 7);
    assert_eq!(parsed_entries[0].key, "astronomical-v2-sccache-macOS-a");
    assert_eq!(parsed_entries[1].size_bytes, 42);
    assert!(parse_github_actions_cache_list_tsv("not-enough-fields").is_empty());

    assert_eq!(
        parse_prune_arguments(
            argument_list(&["--dry-run", "--repo", "example-owner/example-repo"]),
            None,
        ),
        Ok(PruneOptions {
            repository: "example-owner/example-repo".to_owned(),
            is_dry_run: true,
        })
    );
    assert_eq!(
        parse_prune_arguments(
            argument_list(&[]),
            Some("environment-owner/environment-repo".to_owned()),
        ),
        Ok(PruneOptions {
            repository: "environment-owner/environment-repo".to_owned(),
            is_dry_run: false,
        })
    );
    assert_eq!(
        parse_prune_arguments(
            argument_list(&["--repo", "argument-owner/argument-repo"]),
            Some("environment-owner/environment-repo".to_owned()),
        )
        .map(|prune_options| prune_options.repository),
        Ok("argument-owner/argument-repo".to_owned())
    );

    assert_eq!(
        parse_prune_arguments(argument_list(&["--force"]), None),
        Err("unexpected prune-caches argument: --force".to_owned())
    );
    assert_eq!(
        parse_prune_arguments(argument_list(&["--repo"]), None),
        Err("--repo requires owner/name".to_owned())
    );
    assert_eq!(
        parse_prune_arguments(argument_list(&["--dry-run"]), None),
        Err("no repository given; pass --repo owner/name or set GITHUB_REPOSITORY".to_owned())
    );
}

#[test]
fn should_format_deletion_and_completion_log_lines() {
    let oversize_deletion = Deletion {
        id: 41,
        reason: DeletionReason::Oversize,
        size_bytes: 700_000_000,
    };
    assert_eq!(
        deletion_log_line("would-delete", &oversize_deletion),
        "[cache-prune] action=would-delete reason=oversize cache_id=41 size_bytes=700000000"
    );

    let surplus_deletion = Deletion {
        id: 7,
        reason: DeletionReason::Surplus,
        size_bytes: 0,
    };
    assert_eq!(
        deletion_log_line("deleted", &surplus_deletion),
        "[cache-prune] action=deleted reason=surplus cache_id=7 size_bytes=0"
    );

    assert_eq!(
        completion_log_line(false, 3, 1_500, 12),
        "[cache-prune] status=complete outcome=pruned deleted=3 freed_bytes=1500 elapsed_seconds=12"
    );
    assert_eq!(
        completion_log_line(true, 0, 0, 0),
        "[cache-prune] status=complete outcome=dry-run deleted=0 freed_bytes=0 elapsed_seconds=0"
    );
}
