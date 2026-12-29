use std::fs;
use std::path::Path;

use super::site_layout::{
    SITE_LINKS, SiteLink, apply_shared_layout, current_marker, render_site_footer,
    render_site_header, run,
};
use super::site_pages::{SITE_DIRECTORY, list_site_pages};

const HAND_WRITTEN_PAGE: &str = "<body>\n    <header class=\"site-header\">\n      <nav><a href=\"./index.html\">Home</a></nav>\n    </header>\n    <main>Kept as written</main>\n    <footer class=\"site-footer\"><p>old</p></footer>\n</body>\n";

fn site_link_named(label: &str) -> &'static SiteLink {
    SITE_LINKS
        .iter()
        .find(|site_link| site_link.label == label)
        .expect("the menu should hold this link")
}

fn write_site_page(repository_root: &Path, page_path: &str, page_html: &str) {
    let page_file = repository_root.join(SITE_DIRECTORY).join(page_path);
    fs::create_dir_all(page_file.parent().expect("a page file has a folder"))
        .expect("the page folder should be creatable");
    fs::write(page_file, page_html).expect("the page should be writable");
}

#[test]
fn should_mark_active_pages_and_sections_without_false_prefix_or_footer_matches() {
    assert_eq!(
        current_marker(site_link_named("Support"), "support.html"),
        Some("page")
    );
    let support_header = render_site_header("support.html", "");
    assert!(
        support_header.contains("<a href=\"./support.html\" aria-current=\"page\">Support</a>")
    );
    assert_eq!(support_header.matches("aria-current").count(), 1);

    let report_path = "reports/opencode-plugin/index.html";
    assert_eq!(
        current_marker(site_link_named("Field notes"), report_path),
        Some("true")
    );
    assert!(
        render_site_header(report_path, "")
            .contains("<a href=\"../../index.html#reports\" aria-current=\"true\">Field notes</a>")
    );

    let education_link = site_link_named("Education");
    assert_eq!(
        current_marker(education_link, "education/index.html"),
        Some("page")
    );
    let education_index_header = render_site_header("education/index.html", "");
    assert!(
        education_index_header
            .contains("<a href=\"../education/\" aria-current=\"page\">Education</a>")
    );
    assert_eq!(education_index_header.matches("aria-current").count(), 1);

    assert_eq!(
        current_marker(education_link, "education/guide/index.html"),
        Some("true")
    );
    assert!(
        render_site_header("education/guide/index.html", "")
            .contains("<a href=\"../../education/\" aria-current=\"true\">Education</a>")
    );

    assert_eq!(current_marker(education_link, "education-notes.html"), None);
    assert_eq!(current_marker(education_link, "models.html"), None);
    assert!(!render_site_header("index.html", "").contains("aria-current"));
    assert!(!render_site_footer("support.html", "").contains("aria-current"));
}

#[test]
fn should_render_consistent_header_and_footer_links_across_folder_depths() {
    let header_markup = render_site_header("privacy.html", "");
    let footer_markup = render_site_footer("privacy.html", "");
    for site_link in &SITE_LINKS {
        let link_text = format!(">{}</a>", site_link.label);
        assert!(header_markup.contains(&link_text));
        assert!(footer_markup.contains(&link_text));
    }

    let report_header = render_site_header("reports/opencode-plugin/index.html", "");
    let report_footer = render_site_footer("reports/opencode-plugin/index.html", "");
    assert_eq!(report_header.matches("data-latest-disk-image").count(), 1);
    assert!(report_header.contains("https://github.com/aosama/astronomical/releases/latest"));
    assert!(!report_footer.contains("data-latest-disk-image"));

    let one_deep_header = render_site_header("reports/index.html", "");
    assert!(one_deep_header.contains("href=\"../models.html\""));
    assert!(!one_deep_header.contains("../../"));

    let two_deep_header = render_site_header("reports/memory-ceiling-throughput/index.html", "");
    assert!(two_deep_header.contains("href=\"../../models.html\""));
    assert!(two_deep_header.contains("src=\"../../assets/mark.svg\""));
    assert!(two_deep_header.contains("href=\"https://github.com/aosama/astronomical\""));
    assert!(!two_deep_header.contains("\"./"));
}

#[test]
fn should_apply_shared_layout_idempotently_while_preserving_body_and_indentation() {
    let laid_out_once = apply_shared_layout(HAND_WRITTEN_PAGE, "models.html")
        .expect("a page with one header and one footer should lay out");
    assert!(laid_out_once.contains("    <main>Kept as written</main>\n"));
    assert!(laid_out_once.contains("\n    <header class=\"site-header\">\n      <!-- Shared"));
    assert!(laid_out_once.contains("\n    </header>\n"));
    assert!(!laid_out_once.contains("<p>old</p>"));
    assert!(!laid_out_once.contains(">Home</a>"));

    let laid_out_twice =
        apply_shared_layout(&laid_out_once, "models.html").expect("the second pass should lay out");
    assert_eq!(laid_out_once, laid_out_twice);

    let inline_page = "<body><header class=\"site-header\"></header>\n<footer class=\"site-footer\"></footer></body>";
    let laid_out_inline = apply_shared_layout(inline_page, "models.html")
        .expect("a header sharing its line should still lay out");
    assert!(laid_out_inline.starts_with("<body><header class=\"site-header\">\n  <!-- Shared"));
    assert!(laid_out_inline.contains("\n</header>\n<footer"));
}

#[test]
fn should_refuse_pages_with_missing_duplicate_or_unclosed_layout_landmarks() {
    let missing_header_refusal = apply_shared_layout(
        "<body><footer class=\"site-footer\"></footer></body>",
        "orphan.html",
    )
    .expect_err("a page without a header should be refused");
    assert!(missing_header_refusal.contains("site/orphan.html"));
    assert!(missing_header_refusal.contains("found 0"));

    let duplicate_footer_refusal = apply_shared_layout(
        "<header class=\"site-header\"></header><footer class=\"site-footer\"></footer><footer class=\"site-footer\"></footer>",
        "doubled.html",
    )
    .expect_err("a page with two footers should be refused");
    assert!(duplicate_footer_refusal.contains("found 2"));

    let unclosed_header_refusal =
        apply_shared_layout("<header class=\"site-header\"><nav></nav>", "unclosed.html")
            .expect_err("an unclosed header should be refused");
    assert!(unclosed_header_refusal.contains("never closes"));
}

#[test]
fn should_list_html_pages_and_enforce_check_and_write_modes_on_disk() {
    let empty_repository = tempfile::tempdir().expect("a scratch folder should be creatable");
    fs::create_dir_all(empty_repository.path().join(SITE_DIRECTORY))
        .expect("the empty site folder should be creatable");
    let empty_refusal = run(empty_repository.path(), &["--check".to_owned()])
        .expect_err("a site without pages should be refused");
    assert!(empty_refusal.contains("no pages found"));
    let flag_refusal = run(empty_repository.path(), &["--write".to_owned()])
        .expect_err("an unknown flag should be refused");
    assert!(flag_refusal.starts_with("usage:"));

    let repository_root = tempfile::tempdir().expect("a scratch folder should be creatable");
    write_site_page(repository_root.path(), "support.html", HAND_WRITTEN_PAGE);
    write_site_page(
        repository_root.path(),
        "reports/one/index.html",
        HAND_WRITTEN_PAGE,
    );
    write_site_page(repository_root.path(), "assets/notes.txt", "not a page");
    assert_eq!(
        list_site_pages(&repository_root.path().join(SITE_DIRECTORY)).expect("pages should list"),
        vec!["reports/one/index.html", "support.html"]
    );

    let check_refusal = run(repository_root.path(), &["--check".to_owned()])
        .expect_err("a hand-written header should fail the check");
    assert!(check_refusal.contains("support.html"));
    assert_eq!(
        fs::read_to_string(repository_root.path().join("site/support.html")).expect("page reads"),
        HAND_WRITTEN_PAGE
    );

    run(repository_root.path(), &[]).expect("writing the layout should succeed");
    run(repository_root.path(), &["--check".to_owned()])
        .expect("the check should pass after the layout is written");
}
