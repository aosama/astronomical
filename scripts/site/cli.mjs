#!/usr/bin/env node
// Unified zero-dependency CLI for the static website, shared palette, skill
// publishing, and OpenCode plugin release checks.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { runOpenCodePluginReleaseCheck } from "./opencode_plugin_release.mjs";
import { runSharedPalette } from "./shared_palette.mjs";
import { runSiteLayout } from "./site_layout.mjs";
import { runCheckSiteLinks } from "./site_link_check.mjs";
import { runSkillSite } from "./skill_site.mjs";

const DISPOSABLE_REPOSITORY_ROOT_ENV = "ASTRONOMICAL_DISPOSABLE_REPOSITORY_ROOT";

export const CLI_USAGE = [
    "usage: node scripts/site/cli.mjs [--repository-root PATH]",
    "site-layout [--check] |",
    "shared-palette [--check] |",
    "check-site-links |",
    "skill-site [--check] |",
    "opencode-plugin-release-check [--require-on-main] TAG |",
    "check-all",
].join(" ");

const CHECK_ALL_STEPS = Object.freeze([
    Object.freeze({ name: "site-layout", run: (root) => runSiteLayout(root, ["--check"]) }),
    Object.freeze({ name: "shared-palette", run: (root) => runSharedPalette(root, ["--check"]) }),
    Object.freeze({ name: "skill-site", run: (root) => runSkillSite(root, ["--check"]) }),
    Object.freeze({ name: "check-site-links", run: (root) => runCheckSiteLinks(root, []) }),
]);

export function runCheckAll(repositoryRoot, commandArguments = []) {
    if (commandArguments.length > 0) {
        throw new Error("usage: node scripts/site/cli.mjs [--repository-root PATH] check-all");
    }
    const failedStepNames = [];
    for (const checkStep of CHECK_ALL_STEPS) {
        try {
            checkStep.run(repositoryRoot);
        } catch (stepError) {
            failedStepNames.push(checkStep.name);
            console.error(stepError instanceof Error ? stepError.message : String(stepError));
        }
    }
    if (failedStepNames.length > 0) {
        throw new Error(
            `[check-all] status=failed failed_checks=${failedStepNames.join(",")}`,
        );
    }
    console.log(`[check-all] status=success checks=${CHECK_ALL_STEPS.length}`);
}

const COMMAND_RUNNERS = new Map([
    ["site-layout", runSiteLayout],
    ["shared-palette", runSharedPalette],
    ["check-site-links", runCheckSiteLinks],
    ["skill-site", runSkillSite],
    ["opencode-plugin-release-check", runOpenCodePluginReleaseCheck],
    ["check-all", runCheckAll],
]);

/**
 * Extracts `--repository-root PATH` from anywhere in `rawArguments`, matching
 * `xtask`'s command dispatch behavior so subcommands never see the global flag.
 */
export function extractRepositoryRootOverride(
    rawArguments,
    environmentOverride = process.env[DISPOSABLE_REPOSITORY_ROOT_ENV],
) {
    const remainingArguments = [...rawArguments];
    const rootFlagIndex = remainingArguments.indexOf("--repository-root");
    if (rootFlagIndex !== -1) {
        const rootPath = remainingArguments[rootFlagIndex + 1];
        if (rootPath === undefined || rootPath.length === 0) {
            throw new Error(CLI_USAGE);
        }
        remainingArguments.splice(rootFlagIndex, 2);
        return {
            repositoryRootOverride: path.resolve(rootPath),
            remainingArguments,
        };
    }
    if (typeof environmentOverride === "string" && environmentOverride.length > 0) {
        return {
            repositoryRootOverride: path.resolve(environmentOverride),
            remainingArguments,
        };
    }
    return {
        repositoryRootOverride: null,
        remainingArguments,
    };
}

function findWorkspaceRootUpward(startDirectory) {
    let candidateDirectory = path.resolve(startDirectory);
    while (true) {
        const cargoManifestPath = path.join(candidateDirectory, "Cargo.toml");
        if (fs.existsSync(cargoManifestPath)) {
            try {
                const manifestText = fs.readFileSync(cargoManifestPath, "utf8");
                const isWorkspaceRoot = manifestText
                    .split(/\r?\n/)
                    .some((manifestLine) => manifestLine.trim() === "[workspace]");
                if (isWorkspaceRoot) {
                    return candidateDirectory;
                }
            } catch {
                // Keep walking upward if an intermediate Cargo.toml cannot be read.
            }
        }
        const parentDirectory = path.dirname(candidateDirectory);
        if (parentDirectory === candidateDirectory) {
            return null;
        }
        candidateDirectory = parentDirectory;
    }
}

export function resolveRepositoryRoot(startDirectory = process.cwd()) {
    const fromWorkingDirectory = findWorkspaceRootUpward(startDirectory);
    if (fromWorkingDirectory !== null) {
        return fromWorkingDirectory;
    }
    const scriptDirectory = path.dirname(fileURLToPath(import.meta.url));
    const fromScriptDirectory = findWorkspaceRootUpward(scriptDirectory);
    if (fromScriptDirectory !== null) {
        return fromScriptDirectory;
    }
    throw new Error("no workspace root found above the working directory");
}

/**
 * Dispatches one CLI invocation and returns the process exit code:
 * 0 on success, 2 on missing/unknown command or malformed global flag, 1 on
 * command validation or I/O failure.
 */
export function dispatchCli(
    rawArguments,
    {
        environmentOverride = process.env[DISPOSABLE_REPOSITORY_ROOT_ENV],
        fallbackRepositoryRoot = resolveRepositoryRoot,
        writeErrorLine = console.error,
    } = {},
) {
    let parsedGlobalArguments;
    try {
        parsedGlobalArguments = extractRepositoryRootOverride(rawArguments, environmentOverride);
    } catch (usageError) {
        writeErrorLine(usageError instanceof Error ? usageError.message : String(usageError));
        return 2;
    }
    const [commandName, ...commandArguments] = parsedGlobalArguments.remainingArguments;
    if (!commandName) {
        writeErrorLine(CLI_USAGE);
        return 2;
    }
    const commandRunner = COMMAND_RUNNERS.get(commandName);
    if (!commandRunner) {
        writeErrorLine(CLI_USAGE);
        return 2;
    }
    try {
        const repositoryRoot =
            parsedGlobalArguments.repositoryRootOverride ?? fallbackRepositoryRoot();
        commandRunner(repositoryRoot, commandArguments);
        return 0;
    } catch (commandError) {
        writeErrorLine(
            commandError instanceof Error ? commandError.message : String(commandError),
        );
        return 1;
    }
}

function isDirectExecution() {
    if (!process.argv[1]) {
        return false;
    }
    return path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
}

if (isDirectExecution()) {
    process.exitCode = dispatchCli(process.argv.slice(2));
}
