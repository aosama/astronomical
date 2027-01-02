import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";

import {
    decodePercentEscapes,
    isSkippedLink,
    linkProblem,
    linkTargets,
    runCheckSiteLinks,
} from "./site_link_check.mjs";

function withScratchRepository(callback) {
    const repositoryRoot = fs.mkdtempSync(path.join(os.tmpdir(), "astronomical-site-links-"));
    try {
        return callback(repositoryRoot);
    } finally {
        fs.rmSync(repositoryRoot, { recursive: true, force: true });
    }
}

function writeSiteFile(repositoryRoot, sitePath, fileText) {
    const filePath = path.join(repositoryRoot, "site", sitePath);
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    fs.writeFileSync(filePath, fileText, "utf8");
}

describe("site_link_check", () => {
    it("should_find_every_href_and_src_in_page_order", () => {
        const pageHtml = '<link href="./a.css"><img src="b.png" alt=""><a href="#top">x</a>';
        assert.deepEqual(linkTargets(pageHtml), ["./a.css", "b.png", "#top"]);
    });

    it("should_find_an_empty_attribute_and_stop_at_an_unclosed_one", () => {
        assert.deepEqual(linkTargets('<a href="">x</a><a href="open'), [""]);
    });

    it("should_skip_external_addresses_fragments_and_empty_targets", () => {
        for (const skippedTarget of [
            "",
            "#reports",
            "https://x.test/",
            "http://x.test",
            "mailto:a@x.test",
            "data:,",
            "javascript:void(0)",
        ]) {
            assert.equal(
                isSkippedLink(skippedTarget),
                true,
                `${skippedTarget} should be skipped`,
            );
        }
        assert.equal(isSkippedLink("./index.html#reports"), false);
    });

    it("should_decode_percent_escapes_including_multibyte_text", () => {
        assert.equal(decodePercentEscapes("a%20b"), "a b");
        assert.equal(decodePercentEscapes("caf%C3%A9"), "café");
        assert.equal(decodePercentEscapes("plain"), "plain");
    });

    it("should_refuse_a_malformed_or_non_utf8_escape", () => {
        assert.equal(decodePercentEscapes("bad%2"), null);
        assert.equal(decodePercentEscapes("bad%zz"), null);
        assert.equal(decodePercentEscapes("%FF"), null);
    });

    it("should_resolve_relative_root_and_parent_links_that_exist", () => {
        withScratchRepository((repositoryRoot) => {
            writeSiteFile(repositoryRoot, "index.html", "");
            writeSiteFile(repositoryRoot, "reports/one/index.html", "");
            const siteDirectory = path.join(repositoryRoot, "site");
            assert.equal(
                linkProblem(siteDirectory, "reports/one/index.html", "../../index.html#reports"),
                null,
            );
            assert.equal(
                linkProblem(siteDirectory, "reports/one/index.html", "/index.html?v=2"),
                null,
            );
            assert.equal(linkProblem(siteDirectory, "index.html", "./reports/one/"), null);
        });
    });

    it("should_report_a_missing_file_a_folder_without_index_and_bad_percent_escape", () => {
        withScratchRepository((repositoryRoot) => {
            writeSiteFile(repositoryRoot, "index.html", "");
            writeSiteFile(repositoryRoot, "assets/logo.svg", "");
            const siteDirectory = path.join(repositoryRoot, "site");
            assert.equal(
                linkProblem(siteDirectory, "index.html", "./gone.html"),
                'broken link target "./gone.html"',
            );
            assert.equal(
                linkProblem(siteDirectory, "index.html", "./assets/"),
                'directory target "./assets/" has no index.html',
            );
            assert.equal(
                linkProblem(siteDirectory, "index.html", "./bad%2"),
                "percent-encoded target does not decode: ./bad%2",
            );
        });
    });

    it("should_pass_a_site_whose_links_all_resolve", () => {
        withScratchRepository((repositoryRoot) => {
            writeSiteFile(
                repositoryRoot,
                "index.html",
                '<a href="./support.html">s</a><a href="https://x.test">x</a>',
            );
            writeSiteFile(repositoryRoot, "support.html", '<a href="./index.html">h</a>');
            runCheckSiteLinks(repositoryRoot, []);
        });
    });

    it("should_fail_a_site_with_a_broken_link", () => {
        withScratchRepository((repositoryRoot) => {
            writeSiteFile(repositoryRoot, "index.html", '<a href="./gone.html">g</a>');
            assert.throws(() => runCheckSiteLinks(repositoryRoot, []), /violations=1/);
        });
    });

    it("should_refuse_a_missing_site_folder_and_an_unknown_argument", () => {
        withScratchRepository((repositoryRoot) => {
            assert.throws(() => runCheckSiteLinks(repositoryRoot, []), /does not exist/);
            assert.throws(() => runCheckSiteLinks(repositoryRoot, ["--fix"]), /^Error: usage:/);
        });
    });
});
