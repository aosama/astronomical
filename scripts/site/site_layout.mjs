// Writes the shared header and footer into every page of the public website
// under `site/`, or with `--check` refuses any page whose copy differs.
//
// Each page keeps a plain `<header class="site-header">` and
// `<footer class="site-footer">` element, and this command replaces exactly
// those two elements so the rest of each page stays hand-written static HTML.

import fs from "node:fs";
import path from "node:path";

import { logLine, parseCheckOnlyFlag } from "./cli_support.mjs";
import { SITE_DIRECTORY, listSitePages } from "./site_pages.mjs";

const USAGE = "usage: cargo xtask site-layout [--check]";

// Shown under the brand in every footer.
export const SITE_TAGLINE = "Local language, vision, and image models for Apple silicon.";

// Preserves the exact notice stamped into published static pages so check mode
// stays byte-for-byte compatible with the repository's existing pages.
const GENERATED_NOTICE =
    "<!-- Shared by every page: edit xtask/src/site_layout/site_header_and_footer.rs, then run `cargo xtask site-layout`. -->";

// The download stays one click away on every page so visitors arriving on a
// field note or the model list do not have to scroll back to a hero section.
const HEADER_DOWNLOAD_BUTTON =
    '<a class="button site-download" data-latest-disk-image href="https://github.com/aosama/astronomical/releases/latest">Download</a>';

function sitePageLink(label, sitePath, sectionFolder = null) {
    return Object.freeze({
        label,
        target: Object.freeze({ kind: "sitePage", sitePath }),
        sectionFolder,
    });
}

function externalLink(label, address) {
    return Object.freeze({
        label,
        target: Object.freeze({ kind: "external", address }),
        sectionFolder: null,
    });
}

// Header and footer list the same destinations in reading order so every
// visitor sees the complete navigation regardless of scroll position.
export const SITE_LINKS = Object.freeze([
    sitePageLink("Models", "models.html"),
    sitePageLink("Education", "education/", "education/"),
    sitePageLink("Field notes", "index.html#reports", "reports/"),
    sitePageLink("Local API", "local-api.html"),
    sitePageLink("Support", "support.html"),
    sitePageLink("Privacy", "privacy.html"),
    externalLink("Discord", "https://discord.gg/E8a5qmhRhr"),
    externalLink("Source", "https://github.com/aosama/astronomical"),
]);

/**
 * Returns `./` for a page at the site root, or `../` repeated per folder depth
 * so relative links also work when browsing the static files from disk.
 */
export function siteRootPrefix(pagePath) {
    let folderDepth = 0;
    for (let characterIndex = 0; characterIndex < pagePath.length; characterIndex += 1) {
        if (pagePath[characterIndex] === "/") {
            folderDepth += 1;
        }
    }
    return folderDepth === 0 ? "./" : "../".repeat(folderDepth);
}

/**
 * Returns the `aria-current` value for `siteLink` on `pagePath`: `"page"` on
 * the page it opens (including a folder link's `index.html`), `"true"` inside
 * the section it heads, or `null` elsewhere.
 */
export function currentMarker(siteLink, pagePath) {
    if (siteLink.target.kind === "sitePage") {
        const { sitePath } = siteLink.target;
        const isExactPageMatch = sitePath === pagePath;
        const isFolderIndexMatch =
            sitePath.endsWith("/") && pagePath === `${sitePath}index.html`;
        if (isExactPageMatch || isFolderIndexMatch) {
            return "page";
        }
    }
    if (siteLink.sectionFolder !== null && pagePath.startsWith(siteLink.sectionFolder)) {
        return "true";
    }
    return null;
}

function linkMarkup(siteLink, pagePath, shouldMarkCurrent) {
    const address =
        siteLink.target.kind === "sitePage"
            ? `${siteRootPrefix(pagePath)}${siteLink.target.sitePath}`
            : siteLink.target.address;
    const marker = currentMarker(siteLink, pagePath);
    const currentAttribute =
        shouldMarkCurrent && marker !== null ? ` aria-current="${marker}"` : "";
    return `<a href="${address}"${currentAttribute}>${siteLink.label}</a>`;
}

function brandMarkupLines(pagePath, markSizePixels, ariaLabelAttribute) {
    const prefix = siteRootPrefix(pagePath);
    return [
        `  <a class="brand" href="${prefix}index.html"${ariaLabelAttribute}>`,
        `    <img src="${prefix}assets/mark.svg" alt="" width="${markSizePixels}" height="${markSizePixels}">`,
        "    <span>astronomical</span>",
        "  </a>",
    ];
}

// Joins element lines so the opening tag replaces in place and continuation
// lines preserve the opening tag's indentation.
function indentLines(elementLines, indentation) {
    return elementLines.join(`\n${indentation}`);
}

export function renderSiteHeader(pagePath, indentation) {
    const headerLines = [
        '<header class="site-header">',
        `  ${GENERATED_NOTICE}`,
        ...brandMarkupLines(pagePath, 32, ' aria-label="Astronomical home"'),
        '  <nav class="site-nav" aria-label="Primary navigation">',
        ...SITE_LINKS.map((siteLink) => `    ${linkMarkup(siteLink, pagePath, true)}`),
        "  </nav>",
        `  ${HEADER_DOWNLOAD_BUTTON}`,
        "</header>",
    ];
    return indentLines(headerLines, indentation);
}

export function renderSiteFooter(pagePath, indentation) {
    const footerLines = [
        '<footer class="site-footer">',
        `  ${GENERATED_NOTICE}`,
        ...brandMarkupLines(pagePath, 26, ""),
        `  <p>${SITE_TAGLINE}</p>`,
        '  <nav aria-label="Site links">',
        ...SITE_LINKS.map((siteLink) => `    ${linkMarkup(siteLink, pagePath, false)}`),
        "  </nav>",
        "</footer>",
    ];
    return indentLines(footerLines, indentation);
}

const SHARED_ELEMENTS = Object.freeze([
    Object.freeze({
        openingTag: '<header class="site-header">',
        closingTag: "</header>",
        render: renderSiteHeader,
    }),
    Object.freeze({
        openingTag: '<footer class="site-footer">',
        closingTag: "</footer>",
        render: renderSiteFooter,
    }),
]);

function countNonOverlappingOccurrences(text, searchNeedle) {
    let occurrenceCount = 0;
    let searchIndex = 0;
    while (searchIndex <= text.length) {
        const matchIndex = text.indexOf(searchNeedle, searchIndex);
        if (matchIndex === -1) {
            break;
        }
        occurrenceCount += 1;
        searchIndex = matchIndex + searchNeedle.length;
    }
    return occurrenceCount;
}

function replaceSharedElement(pageHtml, pagePath, sharedElement) {
    const occurrenceCount = countNonOverlappingOccurrences(pageHtml, sharedElement.openingTag);
    if (occurrenceCount !== 1) {
        throw new Error(
            `[site-layout] site/${pagePath} must hold exactly one ${sharedElement.openingTag} element; found ${occurrenceCount}`,
        );
    }
    const elementStart = pageHtml.indexOf(sharedElement.openingTag);
    const closingTagIndex = pageHtml.indexOf(sharedElement.closingTag, elementStart);
    if (closingTagIndex === -1) {
        throw new Error(
            `[site-layout] site/${pagePath} never closes its ${sharedElement.openingTag} element`,
        );
    }
    const elementEnd = closingTagIndex + sharedElement.closingTag.length;
    const previousNewlineIndex = elementStart === 0 ? -1 : pageHtml.lastIndexOf("\n", elementStart - 1);
    const lineStart = previousNewlineIndex === -1 ? 0 : previousNewlineIndex + 1;
    // An element sharing its line with other markup has no indentation of its
    // own to keep; its continuation lines start at column 0.
    const leadingText = pageHtml.slice(lineStart, elementStart);
    const indentation = /^\s*$/.test(leadingText) ? leadingText : "";
    const replacement = sharedElement.render(pagePath, indentation);
    return `${pageHtml.slice(0, elementStart)}${replacement}${pageHtml.slice(elementEnd)}`;
}

/**
 * Returns `pageHtml` with its shared header and footer landmarks replaced.
 */
export function applySharedLayout(pageHtml, pagePath) {
    let laidOutHtml = pageHtml;
    for (const sharedElement of SHARED_ELEMENTS) {
        laidOutHtml = replaceSharedElement(laidOutHtml, pagePath, sharedElement);
    }
    return laidOutHtml;
}

function reportOutcome(isCheckOnly, pageCount, driftedPagePaths) {
    const mode = isCheckOnly ? "check" : "write";
    logLine(
        `[site-layout] status=summary mode=${mode} pages=${pageCount} differing=${driftedPagePaths.length}`,
    );
    if (!isCheckOnly) {
        for (const pagePath of driftedPagePaths) {
            logLine(`[site-layout] updated=site/${pagePath}`);
        }
        return;
    }
    if (driftedPagePaths.length === 0) {
        return;
    }
    throw new Error(
        `[site-layout] these pages differ from the shared header and footer: ${driftedPagePaths.join(", ")}; run \`cargo xtask site-layout\` and commit the result`,
    );
}

export function runSiteLayout(repositoryRoot, commandArguments = []) {
    const isCheckOnly = parseCheckOnlyFlag(commandArguments, USAGE);
    const siteDirectory = path.join(repositoryRoot, SITE_DIRECTORY);
    const pagePaths = listSitePages(siteDirectory);
    const driftedPagePaths = [];
    for (const pagePath of pagePaths) {
        const pageFilePath = path.join(siteDirectory, pagePath);
        let pageHtml;
        try {
            pageHtml = fs.readFileSync(pageFilePath, "utf8");
        } catch (readError) {
            throw new Error(`[site-layout] cannot read site/${pagePath}: ${readError.message}`);
        }
        const laidOutHtml = applySharedLayout(pageHtml, pagePath);
        if (laidOutHtml === pageHtml) {
            continue;
        }
        driftedPagePaths.push(pagePath);
        if (!isCheckOnly) {
            try {
                fs.writeFileSync(pageFilePath, laidOutHtml, "utf8");
            } catch (writeError) {
                throw new Error(
                    `[site-layout] cannot write site/${pagePath}: ${writeError.message}`,
                );
            }
        }
    }
    reportOutcome(isCheckOnly, pagePaths.length, driftedPagePaths);
}
