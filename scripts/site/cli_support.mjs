// Shared CLI primitives for the site and skill maintenance commands: check-mode
// flag parsing, timestamped step logs, Rust-compatible line splitting, and
// code-point string ordering so every command formats output and sorts paths
// identically across platforms.

/**
 * Formats a Date in the shell runner's `date '+%Y-%m-%dT%H:%M:%S%z'` shape so
 * log readers and CI greps written against xtask output keep parsing unchanged.
 */
export function localTimestamp(now = new Date()) {
    const year = String(now.getFullYear()).padStart(4, "0");
    const month = String(now.getMonth() + 1).padStart(2, "0");
    const day = String(now.getDate()).padStart(2, "0");
    const hours = String(now.getHours()).padStart(2, "0");
    const minutes = String(now.getMinutes()).padStart(2, "0");
    const seconds = String(now.getSeconds()).padStart(2, "0");
    // Date#getTimezoneOffset returns minutes behind UTC (positive west of UTC),
    // which is the opposite sign of RFC/ISO `+HHMM` offsets.
    const offsetMinutesEast = -now.getTimezoneOffset();
    const offsetSign = offsetMinutesEast < 0 ? "-" : "+";
    const absoluteOffsetMinutes = Math.abs(offsetMinutesEast);
    const offsetHours = String(Math.floor(absoluteOffsetMinutes / 60)).padStart(2, "0");
    const offsetMinutes = String(absoluteOffsetMinutes % 60).padStart(2, "0");
    return `${year}-${month}-${day}T${hours}:${minutes}:${seconds}${offsetSign}${offsetHours}${offsetMinutes}`;
}

export function logLine(logText, writeLine = console.log) {
    writeLine(`${localTimestamp()} ${logText}`);
}

/**
 * Parses the shared write-or-check argument contract: no arguments to write, or
 * a lone `--check` to verify without modifying files. Any other argument list
 * is rejected with the command's usage string.
 */
export function parseCheckOnlyFlag(commandArguments, usageMessage) {
    if (commandArguments.length === 0) {
        return false;
    }
    if (commandArguments.length === 1 && commandArguments[0] === "--check") {
        return true;
    }
    throw new Error(usageMessage);
}

/**
 * Splits text into lines identically to Rust's `str::lines()`: treats both
 * `\n` and `\r\n` as line terminators and omits a single trailing newline
 * rather than yielding an extra empty element.
 */
export function splitLinesLikeRust(text) {
    if (text.length === 0) {
        return [];
    }
    let withoutTrailingNewline = text;
    if (text.endsWith("\r\n")) {
        withoutTrailingNewline = text.slice(0, -2);
    } else if (text.endsWith("\n")) {
        withoutTrailingNewline = text.slice(0, -1);
    }
    return withoutTrailingNewline.split(/\r?\n/);
}

/**
 * Lexicographical code-point comparator matching Rust's `Ord` for `String`,
 * avoiding locale-dependent collation drift between macOS and Linux CI.
 */
export function compareStringsLexicographically(leftText, rightText) {
    if (leftText < rightText) {
        return -1;
    }
    if (leftText > rightText) {
        return 1;
    }
    return 0;
}
