// Publishes the Astronomical skill from `skill/astronomical` to
// `site/skill/astronomical` with a SHA-256 `site/skill/manifest.json`, and
// verifies every static invariant of the skill's files (CLI help references,
// engine embedding list, and Agent Skills index rules).

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

import {
    compareStringsLexicographically,
    parseCheckOnlyFlag,
    splitLinesLikeRust,
} from "./cli_support.mjs";

const SKILL_SOURCE_DIRECTORY = "skill/astronomical";
const SKILL_RELEASE_FILE = "skill/release.json";
const SITE_SKILL_DIRECTORY = "site/skill";
const SITE_SKILL_FILES_FOLDER = "astronomical";
const SITE_MANIFEST_FILE_NAME = "manifest.json";
const SKILL_INDEX_FILE_NAME = "SKILL.md";
const REFERENCES_FOLDER_NAME = "references";
const PROBLEM_PREFIX = "[skill-site]";
const USAGE = "usage: cargo xtask skill-site [--check]";

// ── CLI help reference validation ────────────────────────────────────────────

export const CLI_HELP_TEXT_FILE = "apps/astronomical-cli/src/arguments/help_text.txt";
const COMMAND_PREFIX = "astronomical ";
const PATH_OR_WORD_CHARACTER_PATTERN = /[\p{L}\p{N}/.~-]/u;
const SUBCOMMAND_WORD_PATTERN = /^[a-z-]+$/;

function bareFlag(word) {
    const flag = word.replace(/[.,:;)]+$/, "");
    return flag.startsWith("--") && flag.length > 2 ? flag : null;
}

function isSubcommandWord(word) {
    return word.length > 0 && SUBCOMMAND_WORD_PATTERN.test(word);
}

// Extracts the command text after each `astronomical ` invocation up to the
// end of its code span or line, skipping occurrences embedded in paths or URLs.
function commandSnippets(skillText) {
    const snippets = [];
    let searchIndex = 0;
    while (searchIndex < skillText.length) {
        const matchIndex = skillText.indexOf(COMMAND_PREFIX, searchIndex);
        if (matchIndex === -1) {
            break;
        }
        searchIndex = matchIndex + COMMAND_PREFIX.length;
        if (matchIndex > 0) {
            // Look at the full Unicode code point right before `matchIndex`.
            const precedingCharacter = [...skillText.slice(Math.max(0, matchIndex - 2), matchIndex)].at(-1);
            if (precedingCharacter !== undefined && PATH_OR_WORD_CHARACTER_PATTERN.test(precedingCharacter)) {
                continue;
            }
        }
        const commandText = skillText.slice(matchIndex + COMMAND_PREFIX.length);
        const backtickIndex = commandText.indexOf("`");
        const newlineIndex = commandText.indexOf("\n");
        let snippetEnd = commandText.length;
        if (backtickIndex !== -1 && backtickIndex < snippetEnd) {
            snippetEnd = backtickIndex;
        }
        if (newlineIndex !== -1 && newlineIndex < snippetEnd) {
            snippetEnd = newlineIndex;
        }
        snippets.push(commandText.slice(0, snippetEnd));
    }
    return snippets;
}

function buildHelpVocabulary(helpText) {
    const usageByVerb = new Map();
    for (const helpLine of splitLinesLikeRust(helpText)) {
        const trimmedLine = helpLine.trimStart().replace(/^(?:Usage: )+/, "");
        if (!trimmedLine.startsWith(COMMAND_PREFIX)) {
            continue;
        }
        const usage = trimmedLine.slice(COMMAND_PREFIX.length);
        const firstWord = usage.trim().split(/\s+/)[0];
        if (!firstWord || firstWord.startsWith("-")) {
            continue;
        }
        const existingUsage = usageByVerb.get(firstWord) ?? "";
        usageByVerb.set(firstWord, `${existingUsage} ${usage} `);
    }
    const knownFlags = new Set();
    // Help lines group flag alternatives such as `(--string|--int|--double)`.
    for (const helpWord of helpText.split(/[\s|]+/)) {
        const flag = helpWord.replace(/^[\[\](),]+|[\[\](),]+$/g, "");
        if (flag.startsWith("--") && flag.length > 2) {
            knownFlags.add(flag);
        }
    }
    return { usageByVerb, knownFlags };
}

function snippetProblems(helpVocabulary, commandSnippet) {
    const problems = [];
    const snippetWords = commandSnippet.trim().split(/\s+/).filter((word) => word.length > 0);
    const firstWord = snippetWords[0] ?? "";
    if (bareFlag(firstWord) === null) {
        const verbUsage = helpVocabulary.usageByVerb.get(firstWord);
        if (verbUsage === undefined) {
            problems.push(`unknown command \`astronomical ${firstWord}\``);
        } else {
            const secondWord = snippetWords[1];
            if (
                secondWord !== undefined &&
                isSubcommandWord(secondWord) &&
                !verbUsage.includes(` ${secondWord} `) &&
                !verbUsage.includes(`|${secondWord} `)
            ) {
                problems.push(`unknown subcommand \`astronomical ${firstWord} ${secondWord}\``);
            }
        }
    }
    for (const snippetWord of snippetWords) {
        const flag = bareFlag(snippetWord);
        if (flag !== null && !helpVocabulary.knownFlags.has(flag)) {
            problems.push(`unknown flag \`${flag}\` in \`astronomical ${commandSnippet}\``);
        }
    }
    return problems;
}

function standaloneFlagProblems(helpVocabulary, skillText) {
    const problems = [];
    const codeSpanSegments = skillText.split("`");
    for (let spanIndex = 1; spanIndex < codeSpanSegments.length; spanIndex += 2) {
        const firstWord = codeSpanSegments[spanIndex].trim().split(/\s+/)[0];
        if (!firstWord) {
            continue;
        }
        const flag = bareFlag(firstWord);
        if (flag !== null && !helpVocabulary.knownFlags.has(flag)) {
            problems.push(`unknown flag \`${flag}\``);
        }
    }
    return problems;
}

/**
 * Pure: returns every command, subcommand, or flag named in `skillText` that
 * is absent from `helpText`.
 */
export function skillTextProblems(skillText, helpText) {
    const helpVocabulary = buildHelpVocabulary(helpText);
    const problems = [];
    for (const commandSnippet of commandSnippets(skillText)) {
        problems.push(...snippetProblems(helpVocabulary, commandSnippet));
    }
    problems.push(...standaloneFlagProblems(helpVocabulary, skillText));
    return problems;
}

// ── Engine embedded skill file list validation ───────────────────────────────

export const EMBEDDING_SOURCE_FILE = "apps/daemon-supervisor/src/astronomical_skill.rs";
const EMBEDDED_FILE_MACRO = 'skill_file!("';
const EMBEDDED_LIST_DECLARATION = "EMBEDDED_SKILL_FILES: [(&str, &str); ";

/**
 * Parses `EMBEDDED_SKILL_FILES` entries and declared array length from the
 * daemon-supervisor source text.
 */
export function parseEmbeddedSkillList(embeddingSourceText) {
    const filePaths = new Set();
    let searchIndex = 0;
    while (searchIndex < embeddingSourceText.length) {
        const macroStart = embeddingSourceText.indexOf(EMBEDDED_FILE_MACRO, searchIndex);
        if (macroStart === -1) {
            break;
        }
        const pathStart = macroStart + EMBEDDED_FILE_MACRO.length;
        const pathEnd = embeddingSourceText.indexOf('"', pathStart);
        if (pathEnd === -1) {
            break;
        }
        filePaths.add(embeddingSourceText.slice(pathStart, pathEnd));
        searchIndex = pathEnd + 1;
    }
    return {
        filePaths: new Set([...filePaths].sort(compareStringsLexicographically)),
        declaredLength: parseDeclaredEmbeddedLength(embeddingSourceText),
    };
}

function parseDeclaredEmbeddedLength(embeddingSourceText) {
    const declarationStart = embeddingSourceText.indexOf(EMBEDDED_LIST_DECLARATION);
    if (declarationStart === -1) {
        return null;
    }
    const lengthStart = declarationStart + EMBEDDED_LIST_DECLARATION.length;
    const lengthEnd = embeddingSourceText.indexOf("]", lengthStart);
    if (lengthEnd === -1) {
        return null;
    }
    const rawLength = embeddingSourceText.slice(lengthStart, lengthEnd).trim();
    if (!/^\d+$/.test(rawLength)) {
        return null;
    }
    return Number(rawLength);
}

/**
 * Pure: returns every mismatch between the engine's embedded skill list and
 * `skillFilePaths`.
 */
export function embeddedListProblems(embeddedList, skillFilePaths) {
    const problems = [];
    const sortedSkillPaths = [...skillFilePaths].sort(compareStringsLexicographically);
    const sortedEmbeddedPaths = [...embeddedList.filePaths].sort(compareStringsLexicographically);
    for (const skillPath of sortedSkillPaths) {
        if (!embeddedList.filePaths.has(skillPath)) {
            problems.push(
                `the engine does not embed skill/astronomical/${skillPath}: add it to EMBEDDED_SKILL_FILES in ${EMBEDDING_SOURCE_FILE}`,
            );
        }
    }
    for (const embeddedPath of sortedEmbeddedPaths) {
        if (!skillFilePaths.has(embeddedPath)) {
            problems.push(
                `the engine embeds skill/astronomical/${embeddedPath}, which is not in the skill: remove it from EMBEDDED_SKILL_FILES in ${EMBEDDING_SOURCE_FILE}`,
            );
        }
    }
    if (embeddedList.declaredLength !== embeddedList.filePaths.size) {
        const declaredText =
            embeddedList.declaredLength === null ? "None" : `Some(${embeddedList.declaredLength})`;
        problems.push(
            `EMBEDDED_SKILL_FILES in ${EMBEDDING_SOURCE_FILE} declares a length of ${declaredText} for ${embeddedList.filePaths.size} files`,
        );
    }
    return problems;
}

// ── Agent Skills index (`SKILL.md`) rules ────────────────────────────────────

const SKILL_NAME = "astronomical";
// Agent Skills caps descriptions at 1,024 Unicode characters; editors warn past it.
const MAXIMUM_DESCRIPTION_CHARACTERS = 1024;
// Keep the entry-point index concise so detailed guidance stays in reference files.
const MAXIMUM_INDEX_LINES = 150;
// Issue #2397 evidence tests showed agents only reach for the skill when the
// description explicitly names the core user-facing abilities.
const ABILITIES_THE_DESCRIPTION_NAMES = Object.freeze([
    "draw",
    "read text aloud",
    "describe pictures",
    "decision",
    "coding tool",
]);
const REFERENCE_LINK_PREFIX = "`references/";

function frontmatterValue(indexText, key) {
    if (!indexText.startsWith("---\n")) {
        return null;
    }
    const frontmatter = indexText.slice("---\n".length).split("\n---\n", 1)[0];
    const keyPrefix = `${key}: `;
    for (const frontmatterLine of splitLinesLikeRust(frontmatter)) {
        if (frontmatterLine.startsWith(keyPrefix)) {
            return frontmatterLine.slice(keyPrefix.length);
        }
    }
    return null;
}

function frontmatterProblems(indexText) {
    const problems = [];
    if (frontmatterValue(indexText, "name") !== SKILL_NAME) {
        problems.push(`SKILL.md's frontmatter must name the skill \`${SKILL_NAME}\``);
    }
    const description = frontmatterValue(indexText, "description") ?? "";
    if (description.trim().length === 0) {
        problems.push("SKILL.md's frontmatter needs a description");
        return problems;
    }
    // Count Unicode scalar values (code points) rather than UTF-16 code units
    // so the 1,024-character cap matches Rust's `str::chars().count()`.
    const descriptionCharacterCount = [...description].length;
    if (descriptionCharacterCount > MAXIMUM_DESCRIPTION_CHARACTERS) {
        problems.push(
            `SKILL.md's description has ${descriptionCharacterCount} characters, more than ${MAXIMUM_DESCRIPTION_CHARACTERS}`,
        );
    }
    for (const ability of ABILITIES_THE_DESCRIPTION_NAMES) {
        if (!description.includes(ability)) {
            problems.push(`SKILL.md's description must mention "${ability}"`);
        }
    }
    return problems;
}

function referenceLinkProblems(indexText, referenceFileNames) {
    const problems = [];
    const sortedReferenceNames = [...referenceFileNames].sort(compareStringsLexicographically);
    for (const referenceFileName of sortedReferenceNames) {
        if (!indexText.includes(`${REFERENCE_LINK_PREFIX}${referenceFileName}\``)) {
            problems.push(`SKILL.md never points to references/${referenceFileName}`);
        }
    }
    let searchIndex = 0;
    while (searchIndex < indexText.length) {
        const matchIndex = indexText.indexOf(REFERENCE_LINK_PREFIX, searchIndex);
        if (matchIndex === -1) {
            break;
        }
        const linkStart = matchIndex + REFERENCE_LINK_PREFIX.length;
        searchIndex = linkStart;
        const linkEnd = indexText.indexOf("`", linkStart);
        if (linkEnd === -1) {
            problems.push("SKILL.md has a reference link without its closing backtick");
            continue;
        }
        const linkedFileName = indexText.slice(linkStart, linkEnd);
        if (!referenceFileNames.has(linkedFileName)) {
            problems.push(`SKILL.md points to a missing references/${linkedFileName}`);
        }
    }
    return problems;
}

/**
 * Pure: returns every Agent Skills rule `indexText` breaks given the set of
 * files in `references/`.
 */
export function indexProblems(indexText, referenceFileNames) {
    const problems = frontmatterProblems(indexText);
    const indexLineCount = splitLinesLikeRust(indexText).length;
    if (indexLineCount > MAXIMUM_INDEX_LINES) {
        problems.push(
            `SKILL.md has ${indexLineCount} lines, more than ${MAXIMUM_INDEX_LINES}; move detail to a reference file`,
        );
    }
    problems.push(...referenceLinkProblems(indexText, referenceFileNames));
    return problems;
}

// ── Combined skill checks and site publishing ────────────────────────────────

function readRepositoryText(repositoryRoot, relativePath) {
    try {
        return fs.readFileSync(path.join(repositoryRoot, relativePath), "utf8");
    } catch (readError) {
        throw new Error(`cannot read ${relativePath}: ${readError.message}`);
    }
}

export function collectSkillProblems(repositoryRoot, skillFiles) {
    const embeddingSourceText = readRepositoryText(repositoryRoot, EMBEDDING_SOURCE_FILE);
    const helpText = readRepositoryText(repositoryRoot, CLI_HELP_TEXT_FILE);
    const skillFilePaths = new Set();
    const referenceFileNames = new Set();
    const referencesPrefix = `${REFERENCES_FOLDER_NAME}/`;
    const problems = [];

    for (const [skillFilePath, fileBytes] of skillFiles) {
        skillFilePaths.add(skillFilePath);
        if (skillFilePath.startsWith(referencesPrefix)) {
            referenceFileNames.add(skillFilePath.slice(referencesPrefix.length));
        }
        const skillText = fileBytes.toString("utf8");
        for (const textProblem of skillTextProblems(skillText, helpText)) {
            problems.push(`${PROBLEM_PREFIX} ${skillFilePath}: ${textProblem}`);
        }
    }

    const indexBytes = skillFiles.get(SKILL_INDEX_FILE_NAME);
    const indexText = indexBytes ? indexBytes.toString("utf8") : "";
    for (const indexProblem of indexProblems(indexText, referenceFileNames)) {
        problems.push(`${PROBLEM_PREFIX} ${indexProblem}`);
    }

    const embeddedList = parseEmbeddedSkillList(embeddingSourceText);
    for (const embeddingProblem of embeddedListProblems(embeddedList, skillFilePaths)) {
        problems.push(`${PROBLEM_PREFIX} ${embeddingProblem}`);
    }

    return problems;
}

function readSkillSourceFiles(skillSourceDirectory) {
    const relativePaths = [SKILL_INDEX_FILE_NAME];
    const referencesDirectory = path.join(skillSourceDirectory, REFERENCES_FOLDER_NAME);
    let referenceEntryNames;
    try {
        referenceEntryNames = fs.readdirSync(referencesDirectory);
    } catch (readError) {
        throw new Error(`cannot list ${referencesDirectory}: ${readError.message}`);
    }
    for (const referenceEntryName of referenceEntryNames) {
        relativePaths.push(`${REFERENCES_FOLDER_NAME}/${referenceEntryName}`);
    }
    relativePaths.sort(compareStringsLexicographically);

    const skillFiles = new Map();
    for (const relativePath of relativePaths) {
        let fileBytes;
        try {
            fileBytes = fs.readFileSync(path.join(skillSourceDirectory, relativePath));
        } catch (readError) {
            throw new Error(`cannot read skill file ${relativePath}: ${readError.message}`);
        }
        skillFiles.set(relativePath, fileBytes);
    }
    return skillFiles;
}

/**
 * Pure: builds the stable pretty-printed `site/skill/manifest.json` content.
 * Top-level keys are ordered alphabetically (`files`, `minimum_app_version`,
 * `skill_version`) to stay byte-for-byte identical to Rust's `serde_json`
 * BTreeMap serialization.
 */
export function buildManifestText(releaseText, skillFiles) {
    let release;
    try {
        release = JSON.parse(releaseText);
    } catch (parseError) {
        throw new Error(`${SKILL_RELEASE_FILE} is not JSON: ${parseError.message}`);
    }
    if (
        release === null ||
        typeof release !== "object" ||
        typeof release.skill_version !== "number" ||
        !Number.isInteger(release.skill_version) ||
        release.skill_version < 0
    ) {
        throw new Error(`${SKILL_RELEASE_FILE} needs a whole-number skill_version`);
    }
    if (typeof release.minimum_app_version !== "string") {
        throw new Error(`${SKILL_RELEASE_FILE} needs a minimum_app_version`);
    }

    const sortedSkillPaths = [...skillFiles.keys()].sort(compareStringsLexicographically);
    const fileDigests = {};
    for (const relativePath of sortedSkillPaths) {
        const digest = crypto
            .createHash("sha256")
            .update(skillFiles.get(relativePath))
            .digest("hex");
        fileDigests[relativePath] = digest;
    }

    const manifest = {
        files: fileDigests,
        minimum_app_version: release.minimum_app_version,
        skill_version: release.skill_version,
    };
    return `${JSON.stringify(manifest, null, 2)}\n`;
}

function buildPublishedFiles(repositoryRoot, skillFiles) {
    let releaseText;
    try {
        releaseText = fs.readFileSync(path.join(repositoryRoot, SKILL_RELEASE_FILE), "utf8");
    } catch (readError) {
        throw new Error(`cannot read ${SKILL_RELEASE_FILE}: ${readError.message}`);
    }
    const manifestText = buildManifestText(releaseText, skillFiles);
    const publishedEntries = [];
    for (const [relativePath, fileBytes] of skillFiles) {
        publishedEntries.push([`${SITE_SKILL_FILES_FOLDER}/${relativePath}`, fileBytes]);
    }
    publishedEntries.push([SITE_MANIFEST_FILE_NAME, Buffer.from(manifestText, "utf8")]);
    publishedEntries.sort(([leftPath], [rightPath]) =>
        compareStringsLexicographically(leftPath, rightPath),
    );
    return new Map(publishedEntries);
}

function findDifferingSitePaths(siteSkillDirectory, publishedFiles) {
    const differingPaths = [];
    for (const [relativePath, expectedBytes] of publishedFiles) {
        let siteBytes = null;
        try {
            siteBytes = fs.readFileSync(path.join(siteSkillDirectory, relativePath));
        } catch {
            siteBytes = null;
        }
        if (siteBytes === null || !siteBytes.equals(expectedBytes)) {
            differingPaths.push(relativePath);
        }
    }
    return differingPaths;
}

function collectRelativeFilePaths(rootDirectory, relativeDirectory, relativeFilePaths) {
    const targetDirectory =
        relativeDirectory.length === 0
            ? rootDirectory
            : path.join(rootDirectory, relativeDirectory);
    if (!fs.existsSync(targetDirectory)) {
        return;
    }
    let entryNames;
    try {
        entryNames = fs.readdirSync(targetDirectory);
    } catch {
        return;
    }
    for (const entryName of entryNames) {
        const entryRelativePath =
            relativeDirectory.length === 0 ? entryName : `${relativeDirectory}/${entryName}`;
        const fullEntryPath = path.join(rootDirectory, entryRelativePath);
        let entryStats;
        try {
            entryStats = fs.statSync(fullEntryPath);
        } catch (statError) {
            throw new Error(`cannot list site/skill: ${statError.message}`);
        }
        if (entryStats.isDirectory()) {
            collectRelativeFilePaths(rootDirectory, entryRelativePath, relativeFilePaths);
        } else {
            relativeFilePaths.push(entryRelativePath);
        }
    }
}

function findStaleSitePaths(siteSkillDirectory, publishedFiles) {
    const sitePaths = [];
    collectRelativeFilePaths(siteSkillDirectory, "", sitePaths);
    sitePaths.sort(compareStringsLexicographically);
    return sitePaths.filter((sitePath) => !publishedFiles.has(sitePath));
}

function writeSiteCopy(siteSkillDirectory, publishedFiles, stalePaths) {
    for (const [relativePath, fileBytes] of publishedFiles) {
        const siteFilePath = path.join(siteSkillDirectory, relativePath);
        const parentDirectory = path.dirname(siteFilePath);
        try {
            fs.mkdirSync(parentDirectory, { recursive: true });
        } catch (createError) {
            throw new Error(`cannot create ${parentDirectory}: ${createError.message}`);
        }
        try {
            fs.writeFileSync(siteFilePath, fileBytes);
        } catch (writeError) {
            throw new Error(`cannot write ${siteFilePath}: ${writeError.message}`);
        }
    }
    for (const stalePath of stalePaths) {
        try {
            fs.unlinkSync(path.join(siteSkillDirectory, stalePath));
        } catch (removeError) {
            throw new Error(`cannot remove site/skill/${stalePath}: ${removeError.message}`);
        }
    }
}

function reportCheckOutcome(differingPaths, stalePaths, skillProblems) {
    if (differingPaths.length === 0 && stalePaths.length === 0 && skillProblems.length === 0) {
        console.log("[skill-site] status=current");
        return;
    }
    const problems = [...skillProblems];
    if (differingPaths.length === 0 && stalePaths.length === 0) {
        throw new Error(problems.join("\n"));
    }
    for (const differingPath of differingPaths) {
        problems.push(`[skill-site] differs: site/skill/${differingPath}`);
    }
    for (const stalePath of stalePaths) {
        problems.push(`[skill-site] no longer in the skill: site/skill/${stalePath}`);
    }
    problems.push("the published skill is out of date; run `cargo xtask skill-site`");
    throw new Error(problems.join("\n"));
}

export function runSkillSite(repositoryRoot, commandArguments = []) {
    const isCheckOnly = parseCheckOnlyFlag(commandArguments, USAGE);
    const skillFiles = readSkillSourceFiles(path.join(repositoryRoot, SKILL_SOURCE_DIRECTORY));
    const skillProblems = collectSkillProblems(repositoryRoot, skillFiles);
    const publishedFiles = buildPublishedFiles(repositoryRoot, skillFiles);
    const siteSkillDirectory = path.join(repositoryRoot, SITE_SKILL_DIRECTORY);
    const stalePaths = findStaleSitePaths(siteSkillDirectory, publishedFiles);
    const differingPaths = findDifferingSitePaths(siteSkillDirectory, publishedFiles);
    if (isCheckOnly) {
        reportCheckOutcome(differingPaths, stalePaths, skillProblems);
        return;
    }
    writeSiteCopy(siteSkillDirectory, publishedFiles, stalePaths);
    console.log(
        `[skill-site] status=written files=${publishedFiles.size} changed=${differingPaths.length} removed=${stalePaths.length}`,
    );
    // Publish the site copy even when skill checks fail so the author sees
    // every problem alongside the updated files in one run.
    if (skillProblems.length > 0) {
        throw new Error(skillProblems.join("\n"));
    }
}
