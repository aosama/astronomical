import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";

import { SITE_DIRECTORY, listSitePages } from "./site_pages.mjs";

function withScratchSiteDirectory(callback) {
    const scratchRoot = fs.mkdtempSync(path.join(os.tmpdir(), "astronomical-site-pages-"));
    try {
        return callback(scratchRoot);
    } finally {
        fs.rmSync(scratchRoot, { recursive: true, force: true });
    }
}

function writeScratchFile(baseDirectory, relativePath, contents) {
    const filePath = path.join(baseDirectory, relativePath);
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    fs.writeFileSync(filePath, contents, "utf8");
}

describe("site_pages", () => {
    it("should_list_only_html_files_recursively_in_lexicographical_posix_order", () => {
        withScratchSiteDirectory((scratchRoot) => {
            const siteDirectory = path.join(scratchRoot, SITE_DIRECTORY);
            writeScratchFile(siteDirectory, "support.html", "<html/>");
            writeScratchFile(siteDirectory, "index.html", "<html/>");
            writeScratchFile(siteDirectory, "reports/one/index.html", "<html/>");
            writeScratchFile(siteDirectory, "education/index.html", "<html/>");
            writeScratchFile(siteDirectory, "assets/notes.txt", "not html");
            writeScratchFile(siteDirectory, "assets/styles.css", "body {}");
            // Dotfile with no stem has no extension in both Rust and Node.
            writeScratchFile(siteDirectory, ".html", "dotfile");

            assert.deepEqual(listSitePages(siteDirectory), [
                "education/index.html",
                "index.html",
                "reports/one/index.html",
                "support.html",
            ]);
        });
    });

    it("should_refuse_an_empty_or_non_html_site_directory", () => {
        withScratchSiteDirectory((scratchRoot) => {
            const siteDirectory = path.join(scratchRoot, SITE_DIRECTORY);
            writeScratchFile(siteDirectory, "assets/logo.svg", "<svg/>");

            assert.throws(() => listSitePages(siteDirectory), /no pages found/);
        });
    });

    it("should_refuse_a_missing_site_directory", () => {
        withScratchSiteDirectory((scratchRoot) => {
            const missingSiteDirectory = path.join(scratchRoot, "missing-site");
            assert.throws(() => listSitePages(missingSiteDirectory), /cannot list/);
        });
    });
});
