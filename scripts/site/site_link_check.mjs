// Checks that every relative `href` or `src` in a page of the public website
// resolves to a file published with it under `site/`.
//
// External addresses (`https:`, `mailto:`, etc.) and same-page fragments
// (`#section`) are skipped so the check stays offline and deterministic in CI.

import fs from "node:fs";
import path from "node:path";

import { SITE_DIRECTORY, listSitePages } from "./site_pages.mjs";

const USAGE = "usage: cargo xtask check-site-links";
const SKIPPED_ADDRESS_PREFIXES = Object.freeze([
    "http://",
    "https://",
    "mailto:",
    "data:",
    "javascript:",
]);
const LINK_ATTRIBUTE_PREFIXES = Object.freeze(['href="', 'src="']);

/**
 * Extracts the value of every double-quoted `href` and `src` attribute in
 * page order via a direct text scan matching the hand-written static HTML.
 */
export function linkTargets(pageHtml) {
    const foundTargets = [];
    let searchOffset = 0;
    while (searchOffset < pageHtml.length) {
        const nextAttribute = nextLinkAttribute(pageHtml, searchOffset);
        if (nextAttribute === null) {
            break;
        }
        const valueStart = nextAttribute.attributeStart + nextAttribute.prefixLength;
        const closingQuoteIndex = pageHtml.indexOf('"', valueStart);
        if (closingQuoteIndex === -1) {
            break;
        }
        foundTargets.push(pageHtml.slice(valueStart, closingQuoteIndex));
        searchOffset = closingQuoteIndex + 1;
    }
    return foundTargets;
}

function nextLinkAttribute(pageHtml, searchOffset) {
    let nearestAttribute = null;
    for (const attributePrefix of LINK_ATTRIBUTE_PREFIXES) {
        const attributeStart = pageHtml.indexOf(attributePrefix, searchOffset);
        if (attributeStart === -1) {
            continue;
        }
        if (nearestAttribute === null || attributeStart < nearestAttribute.attributeStart) {
            nearestAttribute = {
                attributeStart,
                prefixLength: attributePrefix.length,
            };
        }
    }
    return nearestAttribute;
}

export function isSkippedLink(linkTarget) {
    return (
        linkTarget.length === 0 ||
        linkTarget.startsWith("#") ||
        SKIPPED_ADDRESS_PREFIXES.some((addressPrefix) => linkTarget.startsWith(addressPrefix))
    );
}

/**
 * Decodes percent-escapes (`%20`, multi-byte UTF-8) or returns `null` for a
 * malformed escape or invalid UTF-8 byte sequence.
 */
export function decodePercentEscapes(encodedText) {
    try {
        return decodeURIComponent(encodedText);
    } catch {
        return null;
    }
}

// A leading `/` resolves from the site root, matching GitHub Pages; relative
// paths resolve from the directory of the page holding the link.
function resolveLinkTarget(siteDirectory, pagePath, decodedTarget) {
    if (decodedTarget.startsWith("/")) {
        return path.join(siteDirectory, decodedTarget.slice(1));
    }
    const pageFolder = path.posix.dirname(pagePath);
    return path.join(siteDirectory, pageFolder === "." ? "" : pageFolder, decodedTarget);
}

/**
 * Returns a description of why `linkTarget` from `pagePath` does not resolve
 * under `siteDirectory`, or `null` when it resolves cleanly.
 */
export function linkProblem(siteDirectory, pagePath, linkTarget) {
    const targetPath = linkTarget.split(/[?#]/, 1)[0] ?? "";
    const decodedTarget = decodePercentEscapes(targetPath);
    if (decodedTarget === null) {
        return `percent-encoded target does not decode: ${linkTarget}`;
    }
    const resolvedPath = resolveLinkTarget(siteDirectory, pagePath, decodedTarget);
    if (!fs.existsSync(resolvedPath)) {
        return `broken link target "${linkTarget}"`;
    }
    if (fs.statSync(resolvedPath).isDirectory() && !fs.existsSync(path.join(resolvedPath, "index.html"))) {
        return `directory target "${linkTarget}" has no index.html`;
    }
    return null;
}

export function runCheckSiteLinks(repositoryRoot, commandArguments = []) {
    if (commandArguments.length > 0) {
        throw new Error(USAGE);
    }
    const siteDirectory = path.join(repositoryRoot, SITE_DIRECTORY);
    let isExistingDirectory = false;
    try {
        isExistingDirectory = fs.statSync(siteDirectory).isDirectory();
    } catch {
        isExistingDirectory = false;
    }
    if (!isExistingDirectory) {
        throw new Error("static site directory does not exist: site/");
    }
    console.log("[check-site-links] status=start site_dir=site/");
    const pagePaths = listSitePages(siteDirectory);
    let checkedLinkCount = 0;
    const violations = [];
    for (const pagePath of pagePaths) {
        let pageHtml;
        try {
            pageHtml = fs.readFileSync(path.join(siteDirectory, pagePath), "utf8");
        } catch (readError) {
            throw new Error(`cannot read site/${pagePath}: ${readError.message}`);
        }
        for (const linkTarget of linkTargets(pageHtml)) {
            if (isSkippedLink(linkTarget)) {
                continue;
            }
            checkedLinkCount += 1;
            const problem = linkProblem(siteDirectory, pagePath, linkTarget);
            if (problem !== null) {
                violations.push(`${pagePath}: ${problem}`);
            }
        }
    }
    console.log(
        `[check-site-links] status=summary html_files=${pagePaths.length} links_checked=${checkedLinkCount} violations=${violations.length}`,
    );
    for (const violation of violations) {
        console.error(`[check-site-links] violation: ${violation}`);
    }
    if (violations.length > 0) {
        throw new Error(`[check-site-links] status=failed violations=${violations.length}`);
    }
}
