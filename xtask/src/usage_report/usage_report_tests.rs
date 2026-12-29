//! Unit tests for `cargo xtask usage-report`: parsing recorded GitHub and
//! Hugging Face answers, grouping releases by week, and the report text. No
//! test touches the network.

use std::path::Path;

use crate::usage_report::{
    ModelDownloads, Referrer, ReleaseDownloads, RepositoryCounters, TrafficTotals,
    catalog_repository_ids, estimated_seconds_left, format_count, median_downloads_per_release,
    monday_of_week, parse_model_downloads, parse_options, parse_referrers_tsv,
    parse_release_downloads_tsv, parse_repository_counters_tsv, parse_traffic_totals_tsv,
    render_model_section, render_release_section, render_repository_section, render_table,
    sort_by_recent_downloads, weekly_release_downloads,
};

/// Recorded from `gh api repos/OWNER/NAME/releases --jq ...`, newest first.
const RECORDED_RELEASES_TSV: &str = "v0.2.125\t2026-11-21T07:10:00Z\t3\n\
v0.2.124\t2026-11-21T02:00:00Z\t3\n\
v0.2.120\t2026-11-20T10:00:00Z\t4\n\
v0.2.119\t2026-11-19T10:00:00Z\t4\n\
v0.2.105\t2026-11-14T10:00:00Z\t6\n\
v0.2.102\t2026-11-11T10:00:00Z\t8\n";

fn release(
    tag_name: &str,
    published_date: &str,
    installer_download_count: u64,
) -> ReleaseDownloads {
    ReleaseDownloads {
        tag_name: tag_name.to_owned(),
        published_date: published_date.to_owned(),
        installer_download_count,
    }
}

fn arguments(argument_texts: &[&str]) -> Vec<String> {
    argument_texts
        .iter()
        .map(|argument_text| (*argument_text).to_owned())
        .collect()
}

#[test]
fn should_parse_release_downloads_and_compute_release_medians() {
    let releases = parse_release_downloads_tsv(RECORDED_RELEASES_TSV);
    assert_eq!(releases.len(), 6);
    assert_eq!(releases[0], release("v0.2.125", "2026-11-21", 3));
    assert_eq!(releases[5], release("v0.2.102", "2026-11-11", 8));
    assert!(parse_release_downloads_tsv("").is_empty());
    let malformed_tsv = "v1\t2026-11-21T00:00:00Z\tmany\nv2\tshort\nv3\t2026-11-21T00:00:00Z\nv4\t2026-11-20T00:00:00Z\t5\n";
    assert_eq!(
        parse_release_downloads_tsv(malformed_tsv),
        vec![release("v4", "2026-11-20", 5)]
    );

    assert_eq!(median_downloads_per_release(&[]), None);
    assert_eq!(
        median_downloads_per_release(&[release("only", "2026-11-21", 7)]),
        Some(7)
    );
    assert_eq!(
        median_downloads_per_release(&[
            release("a", "2026-11-21", 9),
            release("b", "2026-11-21", 1),
            release("c", "2026-11-21", 4),
        ]),
        Some(4)
    );
    assert_eq!(
        median_downloads_per_release(&[
            release("a", "2026-11-21", 3),
            release("b", "2026-11-21", 6),
        ]),
        Some(4)
    );
}

#[test]
fn should_find_week_mondays_and_group_weekly_release_downloads() {
    for (calendar_date, expected_monday) in [
        ("2026-11-21", Some("2026-11-16")),
        ("2026-11-16", Some("2026-11-16")),
        ("2026-11-22", Some("2026-11-16")),
        ("2027-01-01", Some("2026-12-28")),
        ("2024-03-01", Some("2024-02-26")),
        ("2024-02-29", Some("2024-02-26")),
        ("2026-02-29", None),
        ("2026-13-01", None),
        ("2026-11-00", None),
        ("not a date", None),
        ("", None),
    ] {
        assert_eq!(monday_of_week(calendar_date).as_deref(), expected_monday);
    }

    let releases = parse_release_downloads_tsv(RECORDED_RELEASES_TSV);
    let weekly_downloads = weekly_release_downloads(&releases);
    assert_eq!(weekly_downloads.len(), 2);
    assert_eq!(weekly_downloads[0].week_starting_date, "2026-11-16");
    assert_eq!(weekly_downloads[0].release_count, 4);
    assert_eq!(weekly_downloads[0].installer_download_count, 14);
    assert_eq!(weekly_downloads[0].median_downloads_per_release, 3);
    assert_eq!(weekly_downloads[1].week_starting_date, "2026-11-09");
    assert_eq!(weekly_downloads[1].median_downloads_per_release, 7);

    let filtered_weekly = weekly_release_downloads(&[
        release("good", "2026-11-21", 4),
        release("bad", "2026-02-30", 9),
    ]);
    assert_eq!(filtered_weekly.len(), 1);
    assert_eq!(filtered_weekly[0].installer_download_count, 4);
}

#[test]
fn should_parse_repository_traffic_catalog_ids_and_cli_options() {
    assert_eq!(
        parse_repository_counters_tsv("28\t8\t0\n"),
        Some(RepositoryCounters {
            star_count: 28,
            fork_count: 8,
            watcher_count: 0,
        })
    );
    for invalid_counters in ["28\t8", "28\t8\t0\t1", ""] {
        assert_eq!(parse_repository_counters_tsv(invalid_counters), None);
    }

    assert_eq!(
        parse_traffic_totals_tsv("631\t31\n"),
        Some(TrafficTotals {
            total_count: 631,
            unique_count: 31,
        })
    );
    assert_eq!(parse_traffic_totals_tsv("lots\t31"), None);
    assert_eq!(
        parse_referrers_tsv("github.com\t63\t5\nbroken line\nGoogle\t1\t1\n"),
        vec![
            Referrer {
                source_name: "github.com".to_owned(),
                view_count: 63,
                unique_visitor_count: 5,
            },
            Referrer {
                source_name: "Google".to_owned(),
                view_count: 1,
                unique_visitor_count: 1,
            },
        ]
    );

    let catalog_json_text = r#"{"schema_version": 1, "entries": [
        {"huggingface_id": "org/model-b"},
        {"huggingface_id": "org/model-a"},
        {"huggingface_id": "org/model-b"},
        {"family": "no id here"}
    ]}"#;
    assert_eq!(
        catalog_repository_ids(catalog_json_text),
        Ok(vec!["org/model-b".to_owned(), "org/model-a".to_owned()])
    );
    assert_eq!(catalog_repository_ids(r#"{"entries": []}"#), Ok(Vec::new()));
    assert!(catalog_repository_ids("{not json").is_err());
    assert!(catalog_repository_ids(r#"{"schema_version": 1}"#).is_err());

    let default_options = parse_options(Path::new("/checkout"), &[]).expect("no flags is valid");
    assert_eq!(default_options.repository, None);
    assert_eq!(
        default_options.catalog_path,
        Path::new("/checkout/registry/download_catalog.json")
    );
    let chosen_options = parse_options(
        Path::new("/checkout"),
        &arguments(&["--repo", "owner/name", "--catalog", "other.json"]),
    )
    .expect("both flags parse");
    assert_eq!(chosen_options.repository.as_deref(), Some("owner/name"));
    assert_eq!(chosen_options.catalog_path, Path::new("other.json"));
    for invalid_cli in [&["--verbose"][..], &["--repo"], &["--catalog"]] {
        assert!(parse_options(Path::new("/checkout"), &arguments(invalid_cli)).is_err());
    }
}

#[test]
fn should_parse_and_sort_hugging_face_model_downloads_and_format_tables() {
    let recorded_model_json = r#"{"_id": "x", "id": "org/model", "downloads": 192, "downloadsAllTime": 1250, "likes": 3}"#;
    assert_eq!(
        parse_model_downloads("org/model", recorded_model_json),
        ModelDownloads {
            repository_id: "org/model".to_owned(),
            downloads_last_30_days: Some(192),
            downloads_all_time: Some(1250),
            like_count: Some(3),
        }
    );
    let unanswered_model = parse_model_downloads("org/missing", "");
    assert_eq!(unanswered_model.downloads_last_30_days, None);
    assert_eq!(unanswered_model.like_count, None);

    let mut catalog_models = vec![
        unanswered_model,
        parse_model_downloads("org/small", r#"{"downloads": 5}"#),
        parse_model_downloads("org/large", r#"{"downloads": 500}"#),
    ];
    sort_by_recent_downloads(&mut catalog_models);
    let sorted_ids: Vec<&str> = catalog_models
        .iter()
        .map(|catalog_model| catalog_model.repository_id.as_str())
        .collect();
    assert_eq!(sorted_ids, ["org/large", "org/small", "org/missing"]);

    assert_eq!(format_count(Some(0)), "0");
    assert_eq!(format_count(Some(999)), "999");
    assert_eq!(format_count(Some(1_000)), "1,000");
    assert_eq!(format_count(Some(1_234_567)), "1,234,567");
    assert_eq!(format_count(None), "unknown");

    let table_rows = vec![
        vec!["v0.2.125".to_owned(), "3".to_owned()],
        vec!["v1".to_owned(), "1,250".to_owned()],
    ];
    assert_eq!(
        render_table(&["Version", "Downloads"], &table_rows, &[1]),
        "  Version    Downloads\n  v0.2.125           3\n  v1             1,250\n"
    );
    assert_eq!(estimated_seconds_left(10.0, 5, 15), 20.0);
    assert_eq!(estimated_seconds_left(10.0, 0, 15), 0.0);
    assert_eq!(estimated_seconds_left(10.0, 15, 15), 0.0);
}

#[test]
fn should_render_release_repository_and_model_sections_with_missing_data_fallbacks() {
    let releases = parse_release_downloads_tsv(RECORDED_RELEASES_TSV);
    let release_section = render_release_section(&releases, &weekly_release_downloads(&releases));
    assert!(release_section.contains("All releases: 28 downloads across 6 releases."));
    assert!(release_section.contains("median of the last 6 releases: 4."));
    assert!(release_section.contains("Your own Macs count too,"));
    assert!(release_section.contains("release procedure, which downloads each installer once"));

    let empty_release_section = render_release_section(&[], &[]);
    assert!(empty_release_section.contains("All releases: 0 downloads across 0 releases."));
    assert!(empty_release_section.contains("median of the last 0 releases: unknown."));

    let counters = RepositoryCounters {
        star_count: 28,
        fork_count: 8,
        watcher_count: 0,
    };
    let views = TrafficTotals {
        total_count: 631,
        unique_count: 31,
    };
    let repository_section = render_repository_section(Some(&counters), Some(&views), None, &[]);
    assert!(repository_section.contains("Stars 28   Forks 8   Watchers 0"));
    assert!(repository_section.contains("Views, last 14 days: 631 by 31 visitors"));
    assert!(repository_section.contains("Clones, last 14 days: not available"));

    let model_section = render_model_section(&[parse_model_downloads("org/missing", "")]);
    assert!(model_section.contains("org/missing"));
    assert!(model_section.contains("unknown"));
}
