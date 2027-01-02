// Discovers the pages of the public website in one deterministic order so
// `site-layout` and `check-site-links` agree on which files are pages.

import fs from "node:fs";
import path from "node:path";

import { compareStringsLexicographically } from "./cli_support.mjs";

// The published website relative to the repository root; the Pages workflow
// uploads this directory verbatim.
export const SITE_DIRECTORY = "site";

/**
 * Returns every `.html` file under `siteDirectory` as `/`-separated paths
 * relative to `siteDirectory`, sorted lexicographically.
 */
export function listSitePages(siteDirectory) {
    const pagePaths = [];
    collectSitePages(siteDirectory, siteDirectory, pagePaths);
    pagePaths.sort(compareStringsLexicographically);
    if (pagePaths.length === 0) {
        throw new Error(`no pages found under ${siteDirectory}`);
    }
    return pagePaths;
}

function collectSitePages(siteDirectory, currentFolder, pagePaths) {
    let entryNames;
    try {
        entryNames = fs.readdirSync(currentFolder);
    } catch (readError) {
        throw new Error(`cannot list ${currentFolder}: ${readError.message}`);
    }
    for (const entryName of entryNames) {
        const entryPath = path.join(currentFolder, entryName);
        let entryStats;
        try {
            entryStats = fs.statSync(entryPath);
        } catch (statError) {
            throw new Error(`cannot list ${currentFolder}: ${statError.message}`);
        }
        if (entryStats.isDirectory()) {
            collectSitePages(siteDirectory, entryPath, pagePaths);
        } else if (path.extname(entryName) === ".html") {
            pagePaths.push(siteRelativePath(siteDirectory, entryPath));
        }
    }
}

function siteRelativePath(siteDirectory, pageFilePath) {
    const relativePath = path.relative(siteDirectory, pageFilePath);
    return relativePath.split(path.sep).join("/");
}
