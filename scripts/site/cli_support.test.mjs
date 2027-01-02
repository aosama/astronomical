import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
    compareStringsLexicographically,
    localTimestamp,
    logLine,
    parseCheckOnlyFlag,
    splitLinesLikeRust,
} from "./cli_support.mjs";

describe("cli_support", () => {
    it("should_format_local_timestamp_with_iso_date_time_and_numeric_offset", () => {
        const formatted = localTimestamp(new Date(2026, 0, 5, 9, 4, 3));
        assert.match(formatted, /^2026-01-05T09:04:03[+-]\d{4}$/);
    });

    it("should_prefix_logged_lines_with_timestamp", () => {
        const capturedLines = [];
        logLine("[example] status=ok", (line) => capturedLines.push(line));
        assert.equal(capturedLines.length, 1);
        assert.match(capturedLines[0], /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{4} \[example\] status=ok$/);
    });

    it("should_parse_empty_and_check_flag_arguments_and_refuse_others", () => {
        assert.equal(parseCheckOnlyFlag([], "usage: example [--check]"), false);
        assert.equal(parseCheckOnlyFlag(["--check"], "usage: example [--check]"), true);
        assert.throws(
            () => parseCheckOnlyFlag(["--write"], "usage: example [--check]"),
            /^Error: usage: example \[--check\]$/,
        );
        assert.throws(
            () => parseCheckOnlyFlag(["--check", "--extra"], "usage: example [--check]"),
            /^Error: usage: example \[--check\]$/,
        );
    });

    it("should_split_lines_like_rust_across_empty_crlf_and_trailing_newline_boundaries", () => {
        assert.deepEqual(splitLinesLikeRust(""), []);
        assert.deepEqual(splitLinesLikeRust("\n"), [""]);
        assert.deepEqual(splitLinesLikeRust("\r\n"), [""]);
        assert.deepEqual(splitLinesLikeRust("alpha"), ["alpha"]);
        assert.deepEqual(splitLinesLikeRust("alpha\n"), ["alpha"]);
        assert.deepEqual(splitLinesLikeRust("alpha\r\nbeta\r\n"), ["alpha", "beta"]);
        assert.deepEqual(splitLinesLikeRust("alpha\n\n"), ["alpha", ""]);
    });

    it("should_order_strings_lexicographically_by_code_point", () => {
        const unsorted = ["references/a.md", "SKILL.md", "Z.md", "a.md"];
        assert.deepEqual(
            [...unsorted].sort(compareStringsLexicographically),
            ["SKILL.md", "Z.md", "a.md", "references/a.md"],
        );
        assert.equal(compareStringsLexicographically("same", "same"), 0);
    });
});
