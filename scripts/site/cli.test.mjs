import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

import {
    CLI_USAGE,
    dispatchCli,
    extractRepositoryRootOverride,
    resolveRepositoryRoot,
} from "./cli.mjs";

const LIVE_REPOSITORY_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

function withScratchDirectory(callback) {
    const scratchDirectory = fs.mkdtempSync(path.join(os.tmpdir(), "astronomical-site-cli-"));
    try {
        return callback(scratchDirectory);
    } finally {
        fs.rmSync(scratchDirectory, { recursive: true, force: true });
    }
}

describe("cli", () => {
    it("should_extract_repository_root_flag_from_before_or_after_subcommand", () => {
        const before = extractRepositoryRootOverride(
            ["--repository-root", "/tmp/example", "site-layout", "--check"],
            undefined,
        );
        assert.equal(before.repositoryRootOverride, path.resolve("/tmp/example"));
        assert.deepEqual(before.remainingArguments, ["site-layout", "--check"]);

        const after = extractRepositoryRootOverride(
            ["site-layout", "--repository-root", "/tmp/example", "--check"],
            undefined,
        );
        assert.equal(after.repositoryRootOverride, path.resolve("/tmp/example"));
        assert.deepEqual(after.remainingArguments, ["site-layout", "--check"]);

        const fromEnvironment = extractRepositoryRootOverride(
            ["check-site-links"],
            "/tmp/from-env",
        );
        assert.equal(fromEnvironment.repositoryRootOverride, path.resolve("/tmp/from-env"));
        assert.deepEqual(fromEnvironment.remainingArguments, ["check-site-links"]);
    });

    it("should_return_exit_code_2_for_missing_unknown_or_incomplete_global_arguments", () => {
        const errorLines = [];
        const captureError = (line) => errorLines.push(line);

        assert.equal(dispatchCli([], { writeErrorLine: captureError }), 2);
        assert.equal(dispatchCli(["unknown-command"], { writeErrorLine: captureError }), 2);
        assert.equal(dispatchCli(["--repository-root"], { writeErrorLine: captureError }), 2);
        assert.equal(errorLines.length, 3);
        assert.ok(errorLines.every((line) => line === CLI_USAGE));
    });

    it("should_return_exit_code_1_when_a_subcommand_or_check_all_fails", () => {
        withScratchDirectory((emptyDirectory) => {
            const errorLines = [];
            const exitCode = dispatchCli(
                ["--repository-root", emptyDirectory, "check-all"],
                { writeErrorLine: (line) => errorLines.push(line) },
            );
            assert.equal(exitCode, 1);
            assert.ok(
                errorLines.some((line) =>
                    line.includes(
                        "[check-all] status=failed failed_checks=site-layout,shared-palette,skill-site,check-site-links",
                    ),
                ),
            );
        });
    });

    it("should_refuse_unexpected_arguments_to_check_all", () => {
        const errorLines = [];
        const exitCode = dispatchCli(["check-all", "--check"], {
            fallbackRepositoryRoot: () => LIVE_REPOSITORY_ROOT,
            writeErrorLine: (line) => errorLines.push(line),
        });
        assert.equal(exitCode, 1);
        assert.ok(errorLines.some((line) => line.startsWith("usage:")));
    });

    it("should_resolve_live_workspace_root_and_pass_check_all", () => {
        assert.equal(resolveRepositoryRoot(LIVE_REPOSITORY_ROOT), LIVE_REPOSITORY_ROOT);
        const errorLines = [];
        const exitCode = dispatchCli(["--repository-root", LIVE_REPOSITORY_ROOT, "check-all"], {
            writeErrorLine: (line) => errorLines.push(line),
        });
        assert.equal(exitCode, 0, errorLines.join("\n"));
        assert.deepEqual(errorLines, []);
    });
});
