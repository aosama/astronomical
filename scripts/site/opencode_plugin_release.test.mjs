import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";

import {
    changelogHasVersionHeading,
    parseReleaseCheckArguments,
    releaseProblems,
    runOpenCodePluginReleaseCheck,
    versionFromTag,
} from "./opencode_plugin_release.mjs";

const MANIFEST_AT_0_2_0 = '{ "name": "opencode-astronomical", "version": "0.2.0" }';
const CHANGELOG_WITH_0_2_0 = "# Changelog\n\n## 0.2.0 (2026-11-19)\n\n- Options.\n";

function withScratchPluginRepository(manifestText, changelogText, callback) {
    const repositoryRoot = fs.mkdtempSync(path.join(os.tmpdir(), "astronomical-opencode-release-"));
    try {
        const pluginDirectory = path.join(repositoryRoot, "integrations/opencode");
        fs.mkdirSync(pluginDirectory, { recursive: true });
        if (manifestText !== null) {
            fs.writeFileSync(path.join(pluginDirectory, "package.json"), manifestText, "utf8");
        }
        if (changelogText !== null) {
            fs.writeFileSync(path.join(pluginDirectory, "CHANGELOG.md"), changelogText, "utf8");
        }
        return callback(repositoryRoot);
    } finally {
        fs.rmSync(repositoryRoot, { recursive: true, force: true });
    }
}

describe("opencode_plugin_release", () => {
    it("should_accept_a_tag_whose_version_matches_the_manifest_and_the_changelog", () => {
        assert.deepEqual(
            releaseProblems("opencode-plugin-v0.2.0", MANIFEST_AT_0_2_0, CHANGELOG_WITH_0_2_0),
            [],
        );
    });

    it("should_read_the_version_only_from_a_plugin_tag", () => {
        assert.equal(versionFromTag("opencode-plugin-v1.10.3"), "1.10.3");
        assert.equal(versionFromTag("v0.2.118"), null);
        assert.equal(versionFromTag("opencode-plugin-0.2.0"), null);
    });

    it("should_refuse_a_version_with_a_suffix_missing_part_or_letters", () => {
        for (const tag of [
            "opencode-plugin-v0.2.0-beta.1",
            "opencode-plugin-v0.2",
            "opencode-plugin-v0.2.0.1",
            "opencode-plugin-v0.x.0",
            "opencode-plugin-v",
            "opencode-plugin-v0..1",
        ]) {
            assert.equal(versionFromTag(tag), null, `should have refused ${tag}`);
        }
    });

    it("should_refuse_an_app_release_tag_with_one_clear_reason", () => {
        const problems = releaseProblems("v0.2.118", MANIFEST_AT_0_2_0, CHANGELOG_WITH_0_2_0);
        assert.equal(problems.length, 1);
        assert.ok(problems[0].includes("is not opencode-plugin-vMAJOR.MINOR.PATCH"));
    });

    it("should_report_both_a_manifest_mismatch_and_a_missing_changelog_heading", () => {
        const problems = releaseProblems(
            "opencode-plugin-v0.3.0",
            MANIFEST_AT_0_2_0,
            CHANGELOG_WITH_0_2_0,
        );
        assert.equal(problems.length, 2);
        assert.ok(
            problems[0].includes(
                "tag names 0.3.0 but integrations/opencode/package.json says 0.2.0",
            ),
        );
        assert.ok(problems[1].includes('has no "## 0.3.0" heading'));
    });

    it("should_report_a_manifest_without_a_string_version", () => {
        for (const manifestText of ["{}", '{ "version": 2 }', "not json", "[]"]) {
            const problems = releaseProblems(
                "opencode-plugin-v0.2.0",
                manifestText,
                CHANGELOG_WITH_0_2_0,
            );
            assert.deepEqual(problems, [
                'integrations/opencode/package.json has no string "version"',
            ]);
        }
    });

    it("should_match_a_changelog_heading_exactly_not_a_longer_version", () => {
        assert.equal(changelogHasVersionHeading("## 0.2.0\n", "0.2.0"), true);
        assert.equal(changelogHasVersionHeading("## 0.2.0 (2026-11-19)\n", "0.2.0"), true);
        assert.equal(changelogHasVersionHeading("## 0.2.01\n", "0.2.0"), false);
        assert.equal(changelogHasVersionHeading("## 10.2.0\n", "0.2.0"), false);
        assert.equal(changelogHasVersionHeading("### 0.2.0\n", "0.2.0"), false);
        assert.equal(changelogHasVersionHeading("- fixed in 0.2.0\n", "0.2.0"), false);
    });

    it("should_read_a_tag_with_or_without_the_main_requirement", () => {
        const plainRequest = parseReleaseCheckArguments(["opencode-plugin-v0.1.0"]);
        assert.deepEqual(plainRequest, {
            tag: "opencode-plugin-v0.1.0",
            requiresCommitOnMain: false,
        });

        for (const flagOrder of [
            ["--require-on-main", "opencode-plugin-v0.1.0"],
            ["opencode-plugin-v0.1.0", "--require-on-main"],
        ]) {
            const request = parseReleaseCheckArguments(flagOrder);
            assert.deepEqual(request, {
                tag: "opencode-plugin-v0.1.0",
                requiresCommitOnMain: true,
            });
        }
    });

    it("should_refuse_an_unknown_option_and_a_missing_or_second_tag", () => {
        assert.throws(
            () => parseReleaseCheckArguments(["--force", "opencode-plugin-v0.1.0"]),
            /unknown option --force/,
        );
        assert.throws(() => parseReleaseCheckArguments([]), /^Error: usage:/);
        assert.throws(() => parseReleaseCheckArguments(["--require-on-main"]), /^Error: usage:/);
        assert.throws(
            () => parseReleaseCheckArguments(["opencode-plugin-v0.1.0", "opencode-plugin-v0.2.0"]),
            /^Error: usage:/,
        );
    });

    it("should_succeed_or_fail_against_on_disk_manifest_and_changelog_files", () => {
        withScratchPluginRepository(MANIFEST_AT_0_2_0, CHANGELOG_WITH_0_2_0, (repositoryRoot) => {
            runOpenCodePluginReleaseCheck(repositoryRoot, ["opencode-plugin-v0.2.0"]);
            assert.throws(
                () => runOpenCodePluginReleaseCheck(repositoryRoot, ["opencode-plugin-v0.3.0"]),
                /opencode-plugin-v0\.3\.0 cannot be published/,
            );
        });

        withScratchPluginRepository(null, CHANGELOG_WITH_0_2_0, (repositoryRoot) => {
            assert.throws(
                () => runOpenCodePluginReleaseCheck(repositoryRoot, ["opencode-plugin-v0.2.0"]),
                /integrations\/opencode\/package\.json could not be read/,
            );
        });
    });
});
