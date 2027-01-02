import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

import {
    PALETTE_SOURCE_PATH,
    PALETTE_STYLESHEET_PATHS,
    parsePaletteSource,
    parsePaletteYamlMapping,
    regionEndLine,
    regionStartLine,
    runSharedPalette,
    writePaletteRegions,
} from "./shared_palette.mjs";

const TWO_TOKEN_SOURCE = [
    "light:",
    '  --ground: "#f5f4f1"',
    '  --ink: "#1c1b19"',
    "dark:",
    '  --ground: "#181817"',
    '  --ink: "#eceae4"',
    "",
].join("\n");

function twoTokenPalettes() {
    return parsePaletteSource(TWO_TOKEN_SOURCE);
}

// Mirrors Observatory's stylesheet layout: one light region and two dark
// regions holding stale values alongside hand-written tokens outside them.
function stylesheetWithStaleRegions() {
    return [
        ":root {",
        `    ${regionStartLine("light")}`,
        "    --ground: #000000;",
        `    ${regionEndLine("light")}`,
        "    --line: #dedcd6;",
        "}",
        "@media (prefers-color-scheme: dark) {",
        "  :root {",
        `    ${regionStartLine("dark")}`,
        `    ${regionEndLine("dark")}`,
        "  }",
        "}",
        ':root[data-theme="dark"] {',
        `  ${regionStartLine("dark")}`,
        `  ${regionEndLine("dark")}`,
        "}",
        "",
    ].join("\n");
}

function withScratchRepository(callback) {
    const repositoryRoot = fs.mkdtempSync(path.join(os.tmpdir(), "astronomical-shared-palette-"));
    try {
        return callback(repositoryRoot);
    } finally {
        fs.rmSync(repositoryRoot, { recursive: true, force: true });
    }
}

describe("shared_palette", () => {
    it("should_read_both_appearances_in_source_order", () => {
        const palettes = twoTokenPalettes();
        assert.equal(palettes[0].appearance, "light");
        assert.deepEqual(palettes[0].tokens, [
            ["--ground", "#f5f4f1"],
            ["--ink", "#1c1b19"],
        ]);
        assert.deepEqual(palettes[1].tokens[1], ["--ink", "#eceae4"]);
    });

    it("should_parse_yaml_comments_single_quotes_escapes_and_crlf_cleanly", () => {
        const yamlWithExtras = [
            "---",
            "# Header comment",
            "light: # inline comment",
            '  --ground: "#f6f6fb" # trailing comment',
            "  --font: 'Inter''s \"mono\"'",
            '  --escaped: "rgb(20 22 38 / 5%)"',
            "",
            "dark:",
            '  --ground: "#0f111c"',
            "  --font: 'Inter''s \"mono\"'",
            '  --escaped: "rgb(232 235 250 / 6%)"',
            "...",
            "",
        ].join("\r\n");

        const palettes = parsePaletteSource(yamlWithExtras);
        assert.deepEqual(palettes[0].tokens, [
            ["--ground", "#f6f6fb"],
            ["--font", 'Inter\'s "mono"'],
            ["--escaped", "rgb(20 22 38 / 5%)"],
        ]);
    });

    it("should_refuse_malformed_yaml_syntax_tabs_duplicates_and_non_string_scalars", () => {
        for (const invalidYaml of [
            "light:\n\t--ground: \"#fff\"\ndark:\n\t--ground: \"#000\"\n",
            "light:\n  --ground: \"#fff\ndark:\n  --ground: \"#000\"\n",
            "light:\n  --ground: '#fff\ndark:\n  --ground: '#000'\n",
            "light:\n  --ground: \"#fff\" trailing\ndark:\n  --ground: \"#000\"\n",
            "light:\n  --ground: \"#fff\"\n    --ink: \"#111\"\ndark:\n  --ground: \"#000\"\n",
            "light:\n  --ground: \"#fff\"\n  --ground: \"#eee\"\ndark:\n  --ground: \"#000\"\n",
            "light:\n  --ground: \"#fff\"\nlight:\n  --ground: \"#eee\"\n",
            "  --orphan: \"#fff\"\n",
            "- item1\n- item2\n",
            "light:\n  not-a-mapping-entry\n",
        ]) {
            assert.throws(
                () => parsePaletteYamlMapping(invalidYaml),
                undefined,
                `expected YAML parser to reject:\n${invalidYaml}`,
            );
        }

        // Valid YAML scalars that are not strings (numbers, booleans, null) must be refused.
        for (const nonStringSource of [
            "light:\n  --ground: 123\ndark:\n  --ground: 456\n",
            "light:\n  --ground: true\ndark:\n  --ground: false\n",
            "light:\n  --ground:\ndark:\n  --ground: \"#000\"\n",
        ]) {
            assert.throws(
                () => parsePaletteSource(nonStringSource),
                /needs a name and a quoted value/,
            );
        }
    });

    it("should_refuse_an_empty_or_non_mapping_appearance_section", () => {
        assert.throws(
            () => parsePaletteSource('light:\ndark:\n  --ground: "#181817"\n'),
            /has no `light` tokens/,
        );
        assert.throws(
            () => parsePaletteSource('light: "scalar"\ndark:\n  --ground: "#181817"\n'),
            /has no `light` tokens/,
        );
        assert.throws(
            () => parsePaletteSource('light:\n  - "#fff"\ndark:\n  --ground: "#181817"\n'),
            /has no `light` tokens/,
        );
    });

    it("should_write_every_region_at_its_own_indentation_and_keep_the_rest", () => {
        const writtenText = writePaletteRegions(stylesheetWithStaleRegions(), twoTokenPalettes());
        assert.ok(writtenText.includes("    --ground: #f5f4f1;\n    --ink: #1c1b19;\n"));
        assert.equal(writtenText.includes("#000000"), false);
        assert.ok(writtenText.includes("    --line: #dedcd6;\n"));
        assert.equal(writtenText.match(/--ground: #181817;/g)?.length ?? 0, 2);
        assert.ok(writtenText.includes("\n  --ground: #181817;\n  --ink: #eceae4;\n  /* End"));
    });

    it("should_leave_a_stylesheet_already_in_step_unchanged", () => {
        const palettes = twoTokenPalettes();
        const writtenOnce = writePaletteRegions(stylesheetWithStaleRegions(), palettes);
        const writtenTwice = writePaletteRegions(writtenOnce, palettes);
        assert.equal(writtenTwice, writtenOnce);
    });

    it("should_refuse_a_dark_palette_that_names_other_tokens_or_wrong_order", () => {
        assert.throws(
            () =>
                parsePaletteSource(
                    'light:\n  --ground: "#f5f4f1"\n  --ink: "#1c1b19"\ndark:\n  --ground: "#181817"\n',
                ),
            /same tokens/,
        );
        assert.throws(
            () =>
                parsePaletteSource(
                    'light:\n  --ground: "#f5f4f1"\n  --ink: "#1c1b19"\ndark:\n  --ink: "#eceae4"\n  --ground: "#181817"\n',
                ),
            /same tokens/,
        );
    });

    it("should_refuse_a_token_without_the_custom_property_prefix_or_with_two_values", () => {
        for (const malformedSource of [
            'light:\n  ground: "#f5f4f1"\ndark:\n  ground: "#181817"\n',
            'light:\n  --ground: "#f5f4f1; color: red"\ndark:\n  --ground: "#181817"\n',
            'light:\n  --ground: ""\ndark:\n  --ground: "#181817"\n',
        ]) {
            assert.throws(
                () => parsePaletteSource(malformedSource),
                /must start with `--` and hold one value/,
            );
        }
    });

    it("should_refuse_a_source_without_a_dark_palette", () => {
        assert.throws(
            () => parsePaletteSource('light:\n  --ground: "#f5f4f1"\n'),
            /`dark`/,
        );
    });

    it("should_refuse_a_stylesheet_with_missing_nested_unclosed_or_unopened_regions", () => {
        const lightOnlyStylesheet = `:root {\n  ${regionStartLine("light")}\n  ${regionEndLine("light")}\n}\n`;
        assert.throws(
            () => writePaletteRegions(lightOnlyStylesheet, twoTokenPalettes()),
            /no dark region/,
        );

        const unclosedStylesheet = `:root {\n  ${regionStartLine("light")}\n}\n`;
        assert.throws(
            () => writePaletteRegions(unclosedStylesheet, twoTokenPalettes()),
            /never closes/,
        );

        const unopenedStylesheet = `:root {\n  ${regionEndLine("light")}\n}\n`;
        assert.throws(
            () => writePaletteRegions(unopenedStylesheet, twoTokenPalettes()),
            /closes without opening/,
        );

        const nestedStylesheet = `:root {\n  ${regionStartLine("light")}\n  ${regionStartLine("light")}\n  ${regionEndLine("light")}\n}\n`;
        assert.throws(
            () => writePaletteRegions(nestedStylesheet, twoTokenPalettes()),
            /opens inside another/,
        );
    });

    it("should_find_the_repositorys_stylesheets_in_step_with_the_source", () => {
        const repositoryRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
        runSharedPalette(repositoryRoot, ["--check"]);
    });

    it("should_report_a_drifted_stylesheet_in_check_mode_and_rewrite_it_otherwise", () => {
        withScratchRepository((scratchRoot) => {
            fs.mkdirSync(path.join(scratchRoot, "apps/thin-talk/web/src"), { recursive: true });
            fs.mkdirSync(path.join(scratchRoot, "apps/daemon-observatory/console"), {
                recursive: true,
            });
            fs.writeFileSync(path.join(scratchRoot, PALETTE_SOURCE_PATH), TWO_TOKEN_SOURCE, "utf8");
            for (const stylesheetPath of PALETTE_STYLESHEET_PATHS) {
                fs.writeFileSync(
                    path.join(scratchRoot, stylesheetPath),
                    stylesheetWithStaleRegions(),
                    "utf8",
                );
            }

            assert.throws(
                () => runSharedPalette(scratchRoot, ["--check"]),
                /tokens\.css.*console\.css/,
            );
            runSharedPalette(scratchRoot, []);
            runSharedPalette(scratchRoot, ["--check"]);
        });
    });

    it("should_refuse_an_unknown_argument", () => {
        assert.throws(() => runSharedPalette(".", ["--write"]), /^Error: usage:/);
    });
});
