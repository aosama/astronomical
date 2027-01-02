// Writes the tokens of `apps/shared-palette.yaml` into the marked regions of
// the stylesheets that share them, or with `--check` refuses any stylesheet
// whose region differs.
//
// Thin Talk and Observatory are served independently, so each keeps its own
// stylesheet and stamps the shared palette at commit time rather than fetching
// a runtime CSS file from the other surface.

import fs from "node:fs";
import path from "node:path";

import { logLine, parseCheckOnlyFlag, splitLinesLikeRust } from "./cli_support.mjs";

const USAGE = "usage: cargo xtask shared-palette [--check]";
export const PALETTE_SOURCE_PATH = "apps/shared-palette.yaml";

// Each stylesheet must carry at least one light and one dark marked region so
// an accidentally deleted marker fails loudly instead of silently drifting.
export const PALETTE_STYLESHEET_PATHS = Object.freeze([
    "apps/thin-talk/web/src/tokens.css",
    "apps/daemon-observatory/console/console.css",
]);
const APPEARANCES = Object.freeze(["light", "dark"]);

// Unquoted YAML scalars that serde_yaml decodes as non-strings (numbers,
// booleans, null) rather than CSS token strings.
const YAML_NON_STRING_SCALAR_PATTERN =
    /^(?:null|~|true|false|yes|no|on|off|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|0x[0-9a-fA-F]+|0o[0-7]+)$/i;

/**
 * Parses a double-quoted YAML scalar beginning at index 0 of `rawValue`,
 * validating that only whitespace or a `# comment` follows the closing quote.
 */
function parseDoubleQuotedScalar(rawValue, lineNumber) {
    let parsedCharacters = "";
    let characterIndex = 1;
    while (characterIndex < rawValue.length) {
        const currentCharacter = rawValue[characterIndex];
        if (currentCharacter === "\\") {
            characterIndex += 1;
            if (characterIndex >= rawValue.length) {
                throw new Error(`unterminated escape on line ${lineNumber}`);
            }
            const escapedCharacter = rawValue[characterIndex];
            switch (escapedCharacter) {
                case '"':
                    parsedCharacters += '"';
                    break;
                case "\\":
                    parsedCharacters += "\\";
                    break;
                case "n":
                    parsedCharacters += "\n";
                    break;
                case "r":
                    parsedCharacters += "\r";
                    break;
                case "t":
                    parsedCharacters += "\t";
                    break;
                case "/":
                    parsedCharacters += "/";
                    break;
                default:
                    throw new Error(
                        `unsupported escape \\${escapedCharacter} on line ${lineNumber}`,
                    );
            }
            characterIndex += 1;
            continue;
        }
        if (currentCharacter === '"') {
            const trailingText = rawValue.slice(characterIndex + 1).trim();
            if (trailingText.length > 0 && !trailingText.startsWith("#")) {
                throw new Error(`unexpected trailing content on line ${lineNumber}`);
            }
            return parsedCharacters;
        }
        parsedCharacters += currentCharacter;
        characterIndex += 1;
    }
    throw new Error(`unterminated double-quoted string on line ${lineNumber}`);
}

/**
 * Parses a single-quoted YAML scalar beginning at index 0 of `rawValue`,
 * handling YAML's `''` escaped single-quote convention.
 */
function parseSingleQuotedScalar(rawValue, lineNumber) {
    let parsedCharacters = "";
    let characterIndex = 1;
    while (characterIndex < rawValue.length) {
        const currentCharacter = rawValue[characterIndex];
        if (currentCharacter === "'") {
            if (rawValue[characterIndex + 1] === "'") {
                parsedCharacters += "'";
                characterIndex += 2;
                continue;
            }
            const trailingText = rawValue.slice(characterIndex + 1).trim();
            if (trailingText.length > 0 && !trailingText.startsWith("#")) {
                throw new Error(`unexpected trailing content on line ${lineNumber}`);
            }
            return parsedCharacters;
        }
        parsedCharacters += currentCharacter;
        characterIndex += 1;
    }
    throw new Error(`unterminated single-quoted string on line ${lineNumber}`);
}

function stripUnquotedInlineComment(rawValue) {
    if (rawValue.startsWith("#")) {
        return "";
    }
    const commentStart = rawValue.search(/\s+#/);
    const withoutComment = commentStart === -1 ? rawValue : rawValue.slice(0, commentStart);
    return withoutComment.trim();
}

function parseYamlValue(rawValue, lineNumber) {
    const trimmedValue = rawValue.trim();
    if (trimmedValue.length === 0) {
        return null;
    }
    if (trimmedValue.startsWith('"')) {
        return parseDoubleQuotedScalar(trimmedValue, lineNumber);
    }
    if (trimmedValue.startsWith("'")) {
        return parseSingleQuotedScalar(trimmedValue, lineNumber);
    }
    const unquotedValue = stripUnquotedInlineComment(trimmedValue);
    if (unquotedValue.length === 0) {
        return null;
    }
    if (unquotedValue.startsWith("[") || unquotedValue.startsWith("{")) {
        throw new Error(`flow collections are not valid token values on line ${lineNumber}`);
    }
    if (YAML_NON_STRING_SCALAR_PATTERN.test(unquotedValue)) {
        // Non-string scalar (number, boolean, null): represented as null so the
        // caller emits the same missing-string-value validation error as serde_yaml.
        return null;
    }
    return unquotedValue;
}

function parseYamlKey(rawKey, lineNumber) {
    const trimmedKey = rawKey.trim();
    if (trimmedKey.length === 0) {
        throw new Error(`missing mapping key on line ${lineNumber}`);
    }
    if (trimmedKey.startsWith('"')) {
        return parseDoubleQuotedScalar(trimmedKey, lineNumber);
    }
    if (trimmedKey.startsWith("'")) {
        return parseSingleQuotedScalar(trimmedKey, lineNumber);
    }
    if (YAML_NON_STRING_SCALAR_PATTERN.test(trimmedKey)) {
        return null;
    }
    return trimmedKey;
}

function splitKeyAndValue(trimmedLine, lineNumber) {
    if (trimmedLine.startsWith('"') || trimmedLine.startsWith("'")) {
        const quoteCharacter = trimmedLine[0];
        let scanIndex = 1;
        while (scanIndex < trimmedLine.length) {
            const currentCharacter = trimmedLine[scanIndex];
            if (quoteCharacter === '"' && currentCharacter === "\\") {
                scanIndex += 2;
                continue;
            }
            if (quoteCharacter === "'" && currentCharacter === "'" && trimmedLine[scanIndex + 1] === "'") {
                scanIndex += 2;
                continue;
            }
            if (currentCharacter === quoteCharacter) {
                const afterQuote = trimmedLine.slice(scanIndex + 1);
                if (!afterQuote.startsWith(":")) {
                    throw new Error(`expected ':' after quoted key on line ${lineNumber}`);
                }
                const separatorRemainder = afterQuote.slice(1);
                if (separatorRemainder.length > 0 && !/^\s/.test(separatorRemainder)) {
                    throw new Error(`expected whitespace after ':' on line ${lineNumber}`);
                }
                return {
                    rawKey: trimmedLine.slice(0, scanIndex + 1),
                    rawValue: separatorRemainder,
                };
            }
            scanIndex += 1;
        }
        throw new Error(`unterminated quoted key on line ${lineNumber}`);
    }
    const colonIndex = trimmedLine.indexOf(":");
    if (colonIndex === -1) {
        throw new Error(`expected 'key: value' mapping entry on line ${lineNumber}`);
    }
    const afterColon = trimmedLine.slice(colonIndex + 1);
    if (afterColon.length > 0 && !/^\s/.test(afterColon)) {
        throw new Error(`expected whitespace after ':' on line ${lineNumber}`);
    }
    return {
        rawKey: trimmedLine.slice(0, colonIndex),
        rawValue: afterColon,
    };
}

/**
 * Parses the two-level mapping subset used by `apps/shared-palette.yaml` into a
 * Map of top-level appearance names to ordered `[tokenName, tokenValue]` pairs
 * (or `null` when a section value is not a mapping).
 */
export function parsePaletteYamlMapping(sourceText) {
    const sourceLines = splitLinesLikeRust(sourceText);
    const sections = new Map();
    let currentSectionName = null;
    let currentSectionIndent = null;

    function finalizeEmptySection() {
        if (currentSectionName !== null && currentSectionIndent === null) {
            sections.set(currentSectionName, null);
        }
    }

    for (let lineIndex = 0; lineIndex < sourceLines.length; lineIndex += 1) {
        const lineNumber = lineIndex + 1;
        const rawLine = sourceLines[lineIndex];
        const trimmedLine = rawLine.trim();
        if (trimmedLine.length === 0 || trimmedLine.startsWith("#")) {
            continue;
        }
        if (trimmedLine === "---" || trimmedLine === "...") {
            continue;
        }
        const leadingWhitespace = rawLine.slice(0, rawLine.length - rawLine.trimStart().length);
        if (leadingWhitespace.includes("\t")) {
            throw new Error(`tab indentation is not valid YAML on line ${lineNumber}`);
        }
        const indentWidth = leadingWhitespace.length;

        if (indentWidth === 0) {
            finalizeEmptySection();
            if (trimmedLine.startsWith("- ") || trimmedLine === "-") {
                throw new Error(`expected a top-level mapping, found sequence on line ${lineNumber}`);
            }
            const { rawKey, rawValue } = splitKeyAndValue(trimmedLine, lineNumber);
            const sectionKey = parseYamlKey(rawKey, lineNumber);
            if (sectionKey === null) {
                throw new Error(`top-level key must be a string on line ${lineNumber}`);
            }
            if (sections.has(sectionKey)) {
                throw new Error(`duplicate top-level key '${sectionKey}' on line ${lineNumber}`);
            }
            const remainderWithoutComment = stripUnquotedInlineComment(rawValue.trim());
            if (remainderWithoutComment.length > 0) {
                if (remainderWithoutComment === "{}") {
                    sections.set(sectionKey, []);
                    currentSectionName = null;
                    currentSectionIndent = null;
                    continue;
                }
                // A scalar or sequence at the top level is valid YAML but not a
                // mapping for this appearance; store null so the appearance check
                // reports the same missing-tokens diagnostic as serde_yaml.
                sections.set(sectionKey, null);
                currentSectionName = null;
                currentSectionIndent = null;
                continue;
            }
            sections.set(sectionKey, []);
            currentSectionName = sectionKey;
            currentSectionIndent = null;
            continue;
        }

        if (currentSectionName === null) {
            throw new Error(`indented entry without a parent section on line ${lineNumber}`);
        }
        if (currentSectionIndent === null) {
            currentSectionIndent = indentWidth;
        } else if (indentWidth !== currentSectionIndent) {
            throw new Error(
                `inconsistent indentation (${indentWidth} spaces, expected ${currentSectionIndent}) on line ${lineNumber}`,
            );
        }
        if (trimmedLine.startsWith("- ") || trimmedLine === "-") {
            // A sequence under an appearance key is not a mapping of tokens.
            sections.set(currentSectionName, null);
            continue;
        }
        const sectionEntries = sections.get(currentSectionName);
        if (sectionEntries === null) {
            throw new Error(`unexpected mapping entry inside non-mapping section on line ${lineNumber}`);
        }
        const { rawKey, rawValue } = splitKeyAndValue(trimmedLine, lineNumber);
        const tokenName = parseYamlKey(rawKey, lineNumber);
        const tokenValue = parseYamlValue(rawValue, lineNumber);
        if (tokenName !== null && sectionEntries.some(([existingName]) => existingName === tokenName)) {
            throw new Error(
                `duplicate token '${tokenName}' in '${currentSectionName}' on line ${lineNumber}`,
            );
        }
        sectionEntries.push([tokenName, tokenValue]);
    }

    finalizeEmptySection();
    return sections;
}

/**
 * Pure: returns the source's appearances (`light`, `dark`), each with its
 * ordered `[tokenName, tokenValue]` pairs. Both appearances must name the same
 * tokens in the same order so dark mode never silently inherits a light value.
 */
export function parsePaletteSource(sourceText) {
    let sourceDocument;
    try {
        sourceDocument = parsePaletteYamlMapping(sourceText);
    } catch (parseError) {
        throw new Error(
            `[shared-palette] ${PALETTE_SOURCE_PATH} is not valid: ${parseError.message}`,
        );
    }
    const palettes = [];
    for (const appearance of APPEARANCES) {
        const appearanceEntries = sourceDocument.get(appearance);
        if (!Array.isArray(appearanceEntries)) {
            throw new Error(
                `[shared-palette] ${PALETTE_SOURCE_PATH} has no \`${appearance}\` tokens`,
            );
        }
        palettes.push({
            appearance,
            tokens: validateTokenPairs(appearance, appearanceEntries),
        });
    }
    const lightTokenNames = palettes[0].tokens.map(([tokenName]) => tokenName);
    const darkTokenNames = palettes[1].tokens.map(([tokenName]) => tokenName);
    const hasSameTokensInSameOrder =
        lightTokenNames.length === darkTokenNames.length &&
        lightTokenNames.every((tokenName, tokenIndex) => tokenName === darkTokenNames[tokenIndex]);
    if (!hasSameTokensInSameOrder) {
        throw new Error(
            `[shared-palette] ${PALETTE_SOURCE_PATH}: light and dark must name the same tokens in the same order`,
        );
    }
    return palettes;
}

function validateTokenPairs(appearance, appearanceEntries) {
    const validatedTokens = [];
    for (const [tokenName, tokenValue] of appearanceEntries) {
        if (typeof tokenName !== "string" || typeof tokenValue !== "string") {
            throw new Error(
                `[shared-palette] ${PALETTE_SOURCE_PATH}: every \`${appearance}\` token needs a name and a quoted value`,
            );
        }
        if (
            !tokenName.startsWith("--") ||
            tokenValue.trim().length === 0 ||
            tokenValue.includes(";")
        ) {
            throw new Error(
                `[shared-palette] ${PALETTE_SOURCE_PATH}: \`${appearance}\` token \`${tokenName}\` must start with \`--\` and hold one value`,
            );
        }
        validatedTokens.push([tokenName, tokenValue]);
    }
    return validatedTokens;
}

/**
 * The comment line that opens a shared palette region for `appearance`.
 */
export function regionStartLine(appearance) {
    return `/* Shared palette (${appearance}), written by \`cargo xtask shared-palette\` from ${PALETTE_SOURCE_PATH}: change it there. */`;
}

/**
 * The comment line that closes a shared palette region for `appearance`.
 */
export function regionEndLine(appearance) {
    return `/* End of the shared palette (${appearance}). */`;
}

/**
 * Pure: returns `stylesheetText` with every marked region rewritten from
 * `palettes`, matching each opening marker's indentation.
 */
export function writePaletteRegions(stylesheetText, palettes) {
    let writtenText = stylesheetText;
    for (const palette of palettes) {
        const { rewrittenText, regionCount } = writeAppearanceRegions(writtenText, palette);
        if (regionCount === 0) {
            throw new Error(`no ${palette.appearance} region; add its start and end lines`);
        }
        writtenText = rewrittenText;
    }
    return writtenText;
}

function writeAppearanceRegions(stylesheetText, palette) {
    const startLine = regionStartLine(palette.appearance);
    const endLine = regionEndLine(palette.appearance);
    const writtenLines = [];
    let regionCount = 0;
    let openRegionIndentation = null;

    for (const stylesheetLine of splitLinesLikeRust(stylesheetText)) {
        const trimmedLine = stylesheetLine.trim();
        if (openRegionIndentation !== null) {
            if (trimmedLine === endLine) {
                for (const [tokenName, tokenValue] of palette.tokens) {
                    writtenLines.push(`${openRegionIndentation}${tokenName}: ${tokenValue};`);
                }
                writtenLines.push(stylesheetLine);
                openRegionIndentation = null;
            } else if (trimmedLine === startLine) {
                throw new Error(`a ${palette.appearance} region opens inside another`);
            }
            continue;
        }
        if (trimmedLine === startLine) {
            regionCount += 1;
            const indentationWidth = stylesheetLine.length - stylesheetLine.trimStart().length;
            openRegionIndentation = stylesheetLine.slice(0, indentationWidth);
        } else if (trimmedLine === endLine) {
            throw new Error(`a ${palette.appearance} region closes without opening`);
        }
        writtenLines.push(stylesheetLine);
    }

    if (openRegionIndentation !== null) {
        throw new Error(`a ${palette.appearance} region never closes`);
    }

    let rewrittenText = writtenLines.join("\n");
    if (stylesheetText.endsWith("\n")) {
        rewrittenText += "\n";
    }
    return { rewrittenText, regionCount };
}

export function runSharedPalette(repositoryRoot, commandArguments = []) {
    const isCheckOnly = parseCheckOnlyFlag(commandArguments, USAGE);
    const sourceFilePath = path.join(repositoryRoot, PALETTE_SOURCE_PATH);
    let sourceText;
    try {
        sourceText = fs.readFileSync(sourceFilePath, "utf8");
    } catch (readError) {
        throw new Error(
            `[shared-palette] cannot read ${PALETTE_SOURCE_PATH}: ${readError.message}`,
        );
    }
    const palettes = parsePaletteSource(sourceText);
    const driftedStylesheetPaths = [];
    for (const stylesheetPath of PALETTE_STYLESHEET_PATHS) {
        const stylesheetFilePath = path.join(repositoryRoot, stylesheetPath);
        let stylesheetText;
        try {
            stylesheetText = fs.readFileSync(stylesheetFilePath, "utf8");
        } catch (readError) {
            throw new Error(`[shared-palette] cannot read ${stylesheetPath}: ${readError.message}`);
        }
        let writtenText;
        try {
            writtenText = writePaletteRegions(stylesheetText, palettes);
        } catch (regionError) {
            throw new Error(`[shared-palette] ${stylesheetPath}: ${regionError.message}`);
        }
        if (writtenText === stylesheetText) {
            continue;
        }
        if (isCheckOnly) {
            driftedStylesheetPaths.push(stylesheetPath);
        } else {
            try {
                fs.writeFileSync(stylesheetFilePath, writtenText, "utf8");
            } catch (writeError) {
                throw new Error(
                    `[shared-palette] cannot write ${stylesheetPath}: ${writeError.message}`,
                );
            }
            logLine(`[shared-palette] status=written file=${stylesheetPath}`);
        }
    }
    if (driftedStylesheetPaths.length > 0) {
        throw new Error(
            `[shared-palette] status=failed reason=stylesheet-differs-from-source files=${driftedStylesheetPaths.join(",")} hint="run cargo xtask shared-palette and commit the result"`,
        );
    }
    logLine("[shared-palette] status=success");
}
