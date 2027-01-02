// Release gate run before publishing the OpenCode plugin to npm: verifies that
// the pushed tag, `integrations/opencode/package.json`, and
// `integrations/opencode/CHANGELOG.md` agree on the exact release version, and
// optionally requires HEAD to be reachable from `origin/main`.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

import { splitLinesLikeRust } from "./cli_support.mjs";

// Plugin tags carry their own prefix so they never collide with app release
// tags (`v0.2.118`) used by the desktop updater and website download links.
export const OPENCODE_PLUGIN_TAG_PREFIX = "opencode-plugin-v";
const PACKAGE_MANIFEST_RELATIVE_PATH = "integrations/opencode/package.json";
const CHANGELOG_RELATIVE_PATH = "integrations/opencode/CHANGELOG.md";
const REQUIRE_ON_MAIN_FLAG = "--require-on-main";
const USAGE = "usage: cargo xtask opencode-plugin-release-check [--require-on-main] TAG";
const PLAIN_RELEASE_VERSION_PATTERN = /^\d+\.\d+\.\d+$/;

/**
 * Returns the `MAJOR.MINOR.PATCH` version named by a plugin release tag, or
 * `null` for any other tag or pre-release/build suffix.
 */
export function versionFromTag(tag) {
    if (!tag.startsWith(OPENCODE_PLUGIN_TAG_PREFIX)) {
        return null;
    }
    const version = tag.slice(OPENCODE_PLUGIN_TAG_PREFIX.length);
    return PLAIN_RELEASE_VERSION_PATTERN.test(version) ? version : null;
}

/**
 * Returns true when `changelogText` contains a `## VERSION` heading either
 * alone on its line or followed by a space (for example a release date).
 */
export function changelogHasVersionHeading(changelogText, version) {
    const heading = `## ${version}`;
    const headingWithSpace = `${heading} `;
    for (const changelogLine of splitLinesLikeRust(changelogText)) {
        if (changelogLine === heading || changelogLine.startsWith(headingWithSpace)) {
            return true;
        }
    }
    return false;
}

function packageManifestVersion(packageManifestText) {
    let packageManifest;
    try {
        packageManifest = JSON.parse(packageManifestText);
    } catch {
        return null;
    }
    if (
        packageManifest === null ||
        typeof packageManifest !== "object" ||
        Array.isArray(packageManifest) ||
        typeof packageManifest.version !== "string"
    ) {
        return null;
    }
    return packageManifest.version;
}

/**
 * Pure: returns every reason `tag` cannot be published, or an empty array when
 * the tag, manifest, and changelog agree.
 */
export function releaseProblems(tag, packageManifestText, changelogText) {
    const tagVersion = versionFromTag(tag);
    if (tagVersion === null) {
        return [`tag ${JSON.stringify(tag)} is not ${OPENCODE_PLUGIN_TAG_PREFIX}MAJOR.MINOR.PATCH`];
    }
    const problems = [];
    const manifestVersion = packageManifestVersion(packageManifestText);
    if (manifestVersion === null) {
        problems.push(`${PACKAGE_MANIFEST_RELATIVE_PATH} has no string "version"`);
    } else if (manifestVersion !== tagVersion) {
        problems.push(
            `tag names ${tagVersion} but ${PACKAGE_MANIFEST_RELATIVE_PATH} says ${manifestVersion}`,
        );
    }
    if (!changelogHasVersionHeading(changelogText, tagVersion)) {
        problems.push(`${CHANGELOG_RELATIVE_PATH} has no "## ${tagVersion}" heading`);
    }
    return problems;
}

/**
 * Parses `[--require-on-main] TAG` in either order; any unknown option or
 * wrong number of positional tags throws a usage error.
 */
export function parseReleaseCheckArguments(commandArguments) {
    let requiresCommitOnMain = false;
    const tags = [];
    for (const argument of commandArguments) {
        if (argument === REQUIRE_ON_MAIN_FLAG) {
            requiresCommitOnMain = true;
        } else if (argument.startsWith("-")) {
            throw new Error(`unknown option ${argument}; ${USAGE}`);
        } else {
            tags.push(argument);
        }
    }
    if (tags.length !== 1) {
        throw new Error(USAGE);
    }
    return {
        tag: tags[0],
        requiresCommitOnMain,
    };
}

function readRepositoryText(repositoryRoot, relativePath) {
    try {
        return fs.readFileSync(path.join(repositoryRoot, relativePath), "utf8");
    } catch (readError) {
        throw new Error(`${relativePath} could not be read: ${readError.message}`);
    }
}

// Returns true when HEAD is `origin/main` or one of its ancestors so a tag
// pushed on an unmerged branch cannot trigger a release publish.
function isCheckedOutCommitOnMain(repositoryRoot) {
    const mergeBaseResult = spawnSync(
        "git",
        ["merge-base", "--is-ancestor", "HEAD", "origin/main"],
        { cwd: repositoryRoot, stdio: "ignore" },
    );
    if (mergeBaseResult.error) {
        throw new Error(`git could not run: ${mergeBaseResult.error.message}`);
    }
    if (mergeBaseResult.status === 0) {
        return true;
    }
    if (mergeBaseResult.status === 1) {
        return false;
    }
    throw new Error(
        "git could not compare HEAD with origin/main; the check needs the full history",
    );
}

export function runOpenCodePluginReleaseCheck(repositoryRoot, commandArguments = []) {
    const request = parseReleaseCheckArguments(commandArguments);
    const { tag } = request;
    const problems = releaseProblems(
        tag,
        readRepositoryText(repositoryRoot, PACKAGE_MANIFEST_RELATIVE_PATH),
        readRepositoryText(repositoryRoot, CHANGELOG_RELATIVE_PATH),
    );
    if (request.requiresCommitOnMain && !isCheckedOutCommitOnMain(repositoryRoot)) {
        problems.push("the tagged commit is not on origin/main; tag a merged commit");
    }
    if (problems.length === 0) {
        console.error(`[opencode-plugin-release] status=success tag=${tag}`);
        return;
    }
    for (const problem of problems) {
        console.error(`[opencode-plugin-release] status=failed reason=${problem}`);
    }
    throw new Error(`${tag} cannot be published: ${problems.join("; ")}`);
}
