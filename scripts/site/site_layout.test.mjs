import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";

import {
    SITE_LINKS,
    applySharedLayout,
    currentMarker,
    renderSiteFooter,
    renderSiteHeader,
    runSiteLayout,
    siteRootPrefix,
} from "./site_layout.mjs";
import { SITE_DIRECTORY, listSitePages } from "./site_pages.mjs";

const HAND_WRITTEN_PAGE = [
    "<body>",
    '    <header class="site-header">',
    '      <nav><a href="./index.html">Home</a></nav>',
    "    </header>",
    "    <main>Kept as written</main>",
    '    <footer class="site-footer"><p>old</p></footer>',
    "</body>",
    "",
].join("\n");

function siteLinkNamed(label) {
    const matchedLink = SITE_LINKS.find((siteLink) => siteLink.label === label);
    assert.ok(matchedLink, `expected site link named ${label}`);
    return matchedLink;
}

function writeSitePage(repositoryRoot, pagePath, pageHtml) {
    const pageFilePath = path.join(repositoryRoot, SITE_DIRECTORY, pagePath);
    fs.mkdirSync(path.dirname(pageFilePath), { recursive: true });
    fs.writeFileSync(pageFilePath, pageHtml, "utf8");
}

function withScratchRepository(callback) {
    const repositoryRoot = fs.mkdtempSync(path.join(os.tmpdir(), "astronomical-site-layout-"));
    try {
        return callback(repositoryRoot);
    } finally {
        fs.rmSync(repositoryRoot, { recursive: true, force: true });
    }
}

describe("site_layout", () => {
    it("should_mark_active_pages_and_sections_without_false_prefix_or_footer_matches", () => {
        assert.equal(currentMarker(siteLinkNamed("Support"), "support.html"), "page");
        const supportHeader = renderSiteHeader("support.html", "");
        assert.ok(
            supportHeader.includes('<a href="./support.html" aria-current="page">Support</a>'),
        );
        assert.equal(supportHeader.match(/aria-current/g)?.length ?? 0, 1);

        const reportPath = "reports/opencode-plugin/index.html";
        assert.equal(currentMarker(siteLinkNamed("Field notes"), reportPath), "true");
        assert.ok(
            renderSiteHeader(reportPath, "").includes(
                '<a href="../../index.html#reports" aria-current="true">Field notes</a>',
            ),
        );

        const educationLink = siteLinkNamed("Education");
        assert.equal(currentMarker(educationLink, "education/index.html"), "page");
        const educationIndexHeader = renderSiteHeader("education/index.html", "");
        assert.ok(
            educationIndexHeader.includes(
                '<a href="../education/" aria-current="page">Education</a>',
            ),
        );
        assert.equal(educationIndexHeader.match(/aria-current/g)?.length ?? 0, 1);

        assert.equal(currentMarker(educationLink, "education/guide/index.html"), "true");
        assert.ok(
            renderSiteHeader("education/guide/index.html", "").includes(
                '<a href="../../education/" aria-current="true">Education</a>',
            ),
        );

        assert.equal(currentMarker(educationLink, "education-notes.html"), null);
        assert.equal(currentMarker(educationLink, "models.html"), null);
        assert.equal(renderSiteHeader("index.html", "").includes("aria-current"), false);
        assert.equal(renderSiteFooter("support.html", "").includes("aria-current"), false);
    });

    it("should_render_consistent_header_and_footer_links_across_folder_depths", () => {
        assert.equal(siteRootPrefix("index.html"), "./");
        assert.equal(siteRootPrefix("reports/index.html"), "../");
        assert.equal(siteRootPrefix("reports/one/index.html"), "../../");

        const headerMarkup = renderSiteHeader("privacy.html", "");
        const footerMarkup = renderSiteFooter("privacy.html", "");
        for (const siteLink of SITE_LINKS) {
            const linkText = `>${siteLink.label}</a>`;
            assert.ok(headerMarkup.includes(linkText));
            assert.ok(footerMarkup.includes(linkText));
        }

        const reportHeader = renderSiteHeader("reports/opencode-plugin/index.html", "");
        const reportFooter = renderSiteFooter("reports/opencode-plugin/index.html", "");
        assert.equal(reportHeader.match(/data-latest-disk-image/g)?.length ?? 0, 1);
        assert.ok(
            reportHeader.includes("https://github.com/aosama/astronomical/releases/latest"),
        );
        assert.equal(reportFooter.includes("data-latest-disk-image"), false);

        const oneDeepHeader = renderSiteHeader("reports/index.html", "");
        assert.ok(oneDeepHeader.includes('href="../models.html"'));
        assert.equal(oneDeepHeader.includes("../../"), false);

        const twoDeepHeader = renderSiteHeader("reports/memory-ceiling-throughput/index.html", "");
        assert.ok(twoDeepHeader.includes('href="../../models.html"'));
        assert.ok(twoDeepHeader.includes('src="../../assets/mark.svg"'));
        assert.ok(twoDeepHeader.includes('href="https://github.com/aosama/astronomical"'));
        assert.equal(twoDeepHeader.includes('"./'), false);
    });

    it("should_apply_shared_layout_idempotently_while_preserving_body_and_indentation", () => {
        const laidOutOnce = applySharedLayout(HAND_WRITTEN_PAGE, "models.html");
        assert.ok(laidOutOnce.includes("    <main>Kept as written</main>\n"));
        assert.ok(laidOutOnce.includes('\n    <header class="site-header">\n      <!-- Shared'));
        assert.ok(laidOutOnce.includes("\n    </header>\n"));
        assert.equal(laidOutOnce.includes("<p>old</p>"), false);
        assert.equal(laidOutOnce.includes(">Home</a>"), false);

        const laidOutTwice = applySharedLayout(laidOutOnce, "models.html");
        assert.equal(laidOutOnce, laidOutTwice);

        const inlinePage =
            '<body><header class="site-header"></header>\n<footer class="site-footer"></footer></body>';
        const laidOutInline = applySharedLayout(inlinePage, "models.html");
        assert.ok(laidOutInline.startsWith('<body><header class="site-header">\n  <!-- Shared'));
        assert.ok(laidOutInline.includes("\n</header>\n<footer"));
    });

    it("should_refuse_pages_with_missing_duplicate_or_unclosed_layout_landmarks", () => {
        assert.throws(
            () => applySharedLayout('<body><footer class="site-footer"></footer></body>', "orphan.html"),
            /site\/orphan\.html.*found 0/,
        );

        assert.throws(
            () =>
                applySharedLayout(
                    '<header class="site-header"></header><footer class="site-footer"></footer><footer class="site-footer"></footer>',
                    "doubled.html",
                ),
            /found 2/,
        );

        assert.throws(
            () => applySharedLayout('<header class="site-header"><nav></nav>', "unclosed.html"),
            /never closes/,
        );
    });

    it("should_list_html_pages_and_enforce_check_and_write_modes_on_disk", () => {
        withScratchRepository((emptyRepository) => {
            fs.mkdirSync(path.join(emptyRepository, SITE_DIRECTORY), { recursive: true });
            assert.throws(() => runSiteLayout(emptyRepository, ["--check"]), /no pages found/);
            assert.throws(() => runSiteLayout(emptyRepository, ["--write"]), /^Error: usage:/);
        });

        withScratchRepository((repositoryRoot) => {
            writeSitePage(repositoryRoot, "support.html", HAND_WRITTEN_PAGE);
            writeSitePage(repositoryRoot, "reports/one/index.html", HAND_WRITTEN_PAGE);
            writeSitePage(repositoryRoot, "assets/notes.txt", "not a page");

            assert.deepEqual(listSitePages(path.join(repositoryRoot, SITE_DIRECTORY)), [
                "reports/one/index.html",
                "support.html",
            ]);

            assert.throws(() => runSiteLayout(repositoryRoot, ["--check"]), /support\.html/);
            assert.equal(
                fs.readFileSync(path.join(repositoryRoot, "site/support.html"), "utf8"),
                HAND_WRITTEN_PAGE,
            );

            runSiteLayout(repositoryRoot, []);
            runSiteLayout(repositoryRoot, ["--check"]);
        });
    });
});
