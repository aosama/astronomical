import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";

import {
    CLI_HELP_TEXT_FILE,
    EMBEDDING_SOURCE_FILE,
    buildManifestText,
    embeddedListProblems,
    indexProblems,
    parseEmbeddedSkillList,
    runSkillSite,
    skillTextProblems,
} from "./skill_site.mjs";

const DESCRIPTION =
    "Run models on this Mac: draw, read text aloud, describe pictures, make a decision, connect a coding tool.";

const INDEX_TEXT = [
    "---",
    "name: astronomical",
    `description: ${DESCRIPTION}`,
    "---",
    "# Astronomical",
    "",
    "Run `astronomical status`. Drawing: `references/images.md`.",
    "",
].join("\n");

const CLI_HELP_TEXT = [
    "Usage: astronomical status",
    "       astronomical image PROMPT [--seed N]",
    "",
].join("\n");

const DETAILED_HELP_TEXT = [
    "Astronomical",
    "",
    "Usage: astronomical launch [tool]",
    "       astronomical launch claude [--model MODEL_ID] [-- CLAUDE_ARGUMENT...]",
    "       astronomical image PROMPT [--size WIDTHxHEIGHT] [--model MODEL_ID]",
    "       astronomical models list | supported | download MODEL_ID",
    "       astronomical schema object --name NAME (--string|--int) PROPERTY...",
    "",
    "Options:",
    "  -h, --help           Show this help",
    "",
].join("\n");

const ENGINE_SOURCE_TEXT = `
macro_rules! skill_file {
    ($relative_path:literal) => {
        ($relative_path, include_str!(concat!("../../../skill/astronomical/", $relative_path)))
    };
}

pub(crate) const EMBEDDED_SKILL_FILES: [(&str, &str); 2] = [
    skill_file!("SKILL.md"),
    skill_file!("references/images.md"),
];
`;

function sha256Hex(text) {
    return crypto.createHash("sha256").update(Buffer.from(text, "utf8")).digest("hex");
}

function makeIndexText(name, description, body) {
    return `---\nname: ${name}\ndescription: ${description}\n---\n# Astronomical\n${body}`;
}

function writeEngineEmbedding(repositoryRoot, embeddedPaths, declaredLength) {
    const lines = [
        `pub(crate) const EMBEDDED_SKILL_FILES: [(&str, &str); ${declaredLength}] = [`,
        ...embeddedPaths.map((embeddedPath) => `    skill_file!("${embeddedPath}"),`),
        "];",
        "",
    ];
    const sourcePath = path.join(repositoryRoot, EMBEDDING_SOURCE_FILE);
    fs.mkdirSync(path.dirname(sourcePath), { recursive: true });
    fs.writeFileSync(sourcePath, lines.join("\n"), "utf8");
}

function withSkillRepository(callback) {
    const repositoryRoot = fs.mkdtempSync(path.join(os.tmpdir(), "astronomical-skill-site-"));
    try {
        const referencesDirectory = path.join(repositoryRoot, "skill/astronomical/references");
        fs.mkdirSync(referencesDirectory, { recursive: true });
        fs.writeFileSync(path.join(repositoryRoot, "skill/astronomical/SKILL.md"), INDEX_TEXT, "utf8");
        fs.writeFileSync(path.join(referencesDirectory, "images.md"), "# Drawing\n", "utf8");
        writeEngineEmbedding(repositoryRoot, ["SKILL.md", "references/images.md"], 2);

        const helpPath = path.join(repositoryRoot, CLI_HELP_TEXT_FILE);
        fs.mkdirSync(path.dirname(helpPath), { recursive: true });
        fs.writeFileSync(helpPath, CLI_HELP_TEXT, "utf8");

        fs.writeFileSync(
            path.join(repositoryRoot, "skill/release.json"),
            '{"skill_version": 3, "minimum_app_version": "0.2.123"}',
            "utf8",
        );
        return callback(repositoryRoot);
    } finally {
        fs.rmSync(repositoryRoot, { recursive: true, force: true });
    }
}

function addSpeechPage(repositoryRoot) {
    fs.writeFileSync(
        path.join(repositoryRoot, "skill/astronomical/references/speech.md"),
        "# Speech\n",
        "utf8",
    );
    fs.writeFileSync(
        path.join(repositoryRoot, "skill/astronomical/SKILL.md"),
        `${INDEX_TEXT}Speech: \`references/speech.md\`.\n`,
        "utf8",
    );
}

function readSiteManifest(repositoryRoot) {
    return JSON.parse(
        fs.readFileSync(path.join(repositoryRoot, "site/skill/manifest.json"), "utf8"),
    );
}

describe("skill_site: cli references", () => {
    it("should_refuse_a_command_subcommand_or_flag_the_cli_does_not_have", () => {
        const inventedText =
            'Run `astronomical teleport now`, then `astronomical image "a cat" --colour red`, ' +
            "then `astronomical models erase SOME_MODEL`, and pass `--turbo` for speed.";
        const problems = skillTextProblems(inventedText, DETAILED_HELP_TEXT);
        assert.equal(problems.length, 4);
        assert.ok(problems[0].includes("teleport"));
        assert.ok(problems[1].includes("--colour"));
        assert.ok(problems[2].includes("models erase"));
        assert.ok(problems[3].includes("--turbo"));
    });

    it("should_accept_real_commands_and_ignore_the_name_in_links_and_paths", () => {
        const realText =
            'Run `astronomical models download MODEL_ID`, `astronomical launch claude -- -p "hi"`, ' +
            "see https://github.com/aosama/astronomical, open `astronomical://models/huggingface/a/b`, " +
            "and read `~/.astronomical-dev/logs`.";
        assert.deepEqual(skillTextProblems(realText, DETAILED_HELP_TEXT), []);
    });

    it("should_accept_flags_the_help_groups_as_alternatives_and_trailing_punctuation", () => {
        assert.deepEqual(
            skillTextProblems(
                "Use `astronomical schema object --name Point --int x`, or `--string` alone.",
                DETAILED_HELP_TEXT,
            ),
            [],
        );
        assert.deepEqual(
            skillTextProblems(
                "Pass `astronomical image PROMPT --size 512x512`, then `--model`.",
                DETAILED_HELP_TEXT,
            ),
            [],
        );
    });

    it("should_find_nothing_in_empty_text_or_plain_words", () => {
        assert.deepEqual(skillTextProblems("", DETAILED_HELP_TEXT), []);
        assert.deepEqual(
            skillTextProblems("Plain words and a lone `--` marker.", DETAILED_HELP_TEXT),
            [],
        );
    });
});

describe("skill_site: embedded skill files", () => {
    it("should_read_every_embedded_path_and_the_declared_length", () => {
        const embeddedList = parseEmbeddedSkillList(ENGINE_SOURCE_TEXT);
        assert.deepEqual([...embeddedList.filePaths], ["SKILL.md", "references/images.md"]);
        assert.equal(embeddedList.declaredLength, 2);
        assert.deepEqual(
            embeddedListProblems(embeddedList, new Set(["SKILL.md", "references/images.md"])),
            [],
        );
    });

    it("should_report_missing_extra_and_mismatched_declared_length_entries", () => {
        const embeddedList = parseEmbeddedSkillList(ENGINE_SOURCE_TEXT);
        const extraProblems = embeddedListProblems(embeddedList, new Set(["SKILL.md"]));
        assert.equal(extraProblems.length, 1);
        assert.ok(
            extraProblems[0].includes(
                "embeds skill/astronomical/references/images.md, which is not in the skill",
            ),
        );

        const wrongLengthSource = ENGINE_SOURCE_TEXT.replace("; 2]", "; 3]");
        const lengthProblems = embeddedListProblems(
            parseEmbeddedSkillList(wrongLengthSource),
            new Set(["SKILL.md", "references/images.md"]),
        );
        assert.equal(lengthProblems.length, 1);
        assert.ok(lengthProblems[0].includes("declares a length of Some(3) for 2 files"));

        const emptyList = parseEmbeddedSkillList("fn main() {}\n");
        assert.equal(emptyList.declaredLength, null);
        const missingProblems = embeddedListProblems(emptyList, new Set(["SKILL.md"]));
        assert.equal(missingProblems.length, 2);
        assert.ok(missingProblems[1].includes("declares a length of None for 0 files"));
    });
});

describe("skill_site: index rules", () => {
    it("should_accept_an_index_that_keeps_every_rule", () => {
        const index = makeIndexText("astronomical", DESCRIPTION, "See `references/images.md`.\n");
        assert.deepEqual(indexProblems(index, new Set(["images.md"])), []);
    });

    it("should_refuse_wrong_name_missing_description_missing_frontmatter_and_missing_abilities", () => {
        const badNameProblems = indexProblems(makeIndexText("astro", "", ""), new Set());
        assert.equal(badNameProblems.length, 2);
        assert.ok(badNameProblems[0].includes("name the skill `astronomical`"));
        assert.ok(badNameProblems[1].includes("needs a description"));

        assert.equal(indexProblems("# Astronomical\n", new Set()).length, 2);

        const missingAbilities = indexProblems(
            makeIndexText("astronomical", "Run models: draw and decision.", ""),
            new Set(),
        );
        assert.equal(missingAbilities.length, 3);
        assert.ok(missingAbilities[0].includes("read text aloud"));
    });

    it("should_enforce_exact_description_length_and_line_count_boundaries", () => {
        const paddingLength = 1024 - [...DESCRIPTION].length;
        const atCharLimit = `${DESCRIPTION}${"x".repeat(paddingLength)}`;
        assert.deepEqual(
            indexProblems(makeIndexText("astronomical", atCharLimit, ""), new Set()),
            [],
        );
        const pastCharLimitProblems = indexProblems(
            makeIndexText("astronomical", `${atCharLimit}x`, ""),
            new Set(),
        );
        assert.equal(pastCharLimitProblems.length, 1);
        assert.ok(pastCharLimitProblems[0].includes("1025 characters"));

        const headerLines = makeIndexText("astronomical", DESCRIPTION, "").split("\n").length - 1;
        const atLineLimit = makeIndexText(
            "astronomical",
            DESCRIPTION,
            "line\n".repeat(150 - headerLines),
        );
        assert.deepEqual(indexProblems(atLineLimit, new Set()), []);
        const pastLineLimitProblems = indexProblems(`${atLineLimit}line\n`, new Set());
        assert.equal(pastLineLimitProblems.length, 1);
        assert.ok(pastLineLimitProblems[0].includes("151 lines"));
    });

    it("should_refuse_unlinked_missing_and_unclosed_reference_links", () => {
        const index = makeIndexText("astronomical", DESCRIPTION, "See `references/speech.md`.\n");
        const problems = indexProblems(index, new Set(["images.md"]));
        assert.equal(problems.length, 2);
        assert.ok(problems[0].includes("never points to references/images.md"));
        assert.ok(problems[1].includes("missing references/speech.md"));

        const unclosedIndex = makeIndexText(
            "astronomical",
            DESCRIPTION,
            "See `references/images.md",
        );
        const unclosedProblems = indexProblems(unclosedIndex, new Set(["images.md"]));
        assert.ok(
            unclosedProblems.some((problem) => problem.includes("without its closing backtick")),
        );
    });
});

describe("skill_site: publishing and checking", () => {
    it("should_publish_the_files_and_manifest_with_alphabetical_keys_and_digests", () => {
        withSkillRepository((repositoryRoot) => {
            runSkillSite(repositoryRoot, []);
            assert.equal(
                fs.readFileSync(
                    path.join(repositoryRoot, "site/skill/astronomical/references/images.md"),
                    "utf8",
                ),
                "# Drawing\n",
            );
            const rawManifestText = fs.readFileSync(
                path.join(repositoryRoot, "site/skill/manifest.json"),
                "utf8",
            );
            assert.ok(rawManifestText.endsWith("\n"));
            const manifest = readSiteManifest(repositoryRoot);
            assert.deepEqual(Object.keys(manifest), [
                "files",
                "minimum_app_version",
                "skill_version",
            ]);
            assert.equal(manifest.skill_version, 3);
            assert.equal(manifest.minimum_app_version, "0.2.123");
            assert.equal(manifest.files["SKILL.md"], sha256Hex(INDEX_TEXT));
            assert.equal(typeof manifest.files["references/images.md"], "string");
            runSkillSite(repositoryRoot, ["--check"]);
        });
    });

    it("should_refuse_unembedded_page_and_pass_once_embedded", () => {
        withSkillRepository((repositoryRoot) => {
            addSpeechPage(repositoryRoot);
            assert.throws(() => runSkillSite(repositoryRoot, []), /does not embed/);
            assert.throws(
                () => runSkillSite(repositoryRoot, ["--check"]),
                /does not embed skill\/astronomical\/references\/speech\.md/,
            );

            writeEngineEmbedding(
                repositoryRoot,
                ["SKILL.md", "references/images.md", "references/speech.md"],
                3,
            );
            runSkillSite(repositoryRoot, []);
            runSkillSite(repositoryRoot, ["--check"]);
        });
    });

    it("should_refuse_missing_engine_source_invented_flag_and_unlinked_reference", () => {
        withSkillRepository((repositoryRoot) => {
            runSkillSite(repositoryRoot, []);
            fs.unlinkSync(path.join(repositoryRoot, EMBEDDING_SOURCE_FILE));
            assert.throws(
                () => runSkillSite(repositoryRoot, ["--check"]),
                /cannot read apps\/daemon-supervisor\/src\/astronomical_skill\.rs/,
            );
        });

        withSkillRepository((repositoryRoot) => {
            fs.writeFileSync(
                path.join(repositoryRoot, "skill/astronomical/references/images.md"),
                "Run `astronomical image PROMPT --colour red`.\n",
                "utf8",
            );
            assert.throws(() => runSkillSite(repositoryRoot, []), /unknown flag `--colour`/);
            assert.throws(
                () => runSkillSite(repositoryRoot, ["--check"]),
                /\[skill-site\] references\/images\.md: unknown flag `--colour`/,
            );
        });

        withSkillRepository((repositoryRoot) => {
            writeEngineEmbedding(
                repositoryRoot,
                ["SKILL.md", "references/images.md", "references/speech.md"],
                3,
            );
            fs.writeFileSync(
                path.join(repositoryRoot, "skill/astronomical/references/speech.md"),
                "# Speech\n",
                "utf8",
            );
            assert.throws(
                () => runSkillSite(repositoryRoot, ["--check"]),
                /SKILL\.md never points to references\/speech\.md/,
            );
        });
    });

    it("should_detect_drift_remove_stale_files_and_refuse_invalid_release_or_flags", () => {
        withSkillRepository((repositoryRoot) => {
            assert.throws(() => runSkillSite(repositoryRoot, ["--check"]));
            assert.equal(fs.existsSync(path.join(repositoryRoot, "site/skill")), false);

            runSkillSite(repositoryRoot, []);
            fs.writeFileSync(
                path.join(repositoryRoot, "skill/astronomical/SKILL.md"),
                `${INDEX_TEXT}One more line.\n`,
                "utf8",
            );
            assert.throws(
                () => runSkillSite(repositoryRoot, ["--check"]),
                /differs: site\/skill\/astronomical\/SKILL\.md[\s\S]*differs: site\/skill\/manifest\.json[\s\S]*cargo xtask skill-site/,
            );

            // Retire images.md and ensure write mode deletes the stale site file.
            fs.unlinkSync(path.join(repositoryRoot, "skill/astronomical/references/images.md"));
            fs.writeFileSync(
                path.join(repositoryRoot, "skill/astronomical/SKILL.md"),
                INDEX_TEXT.replace(" Drawing: `references/images.md`.", ""),
                "utf8",
            );
            writeEngineEmbedding(repositoryRoot, ["SKILL.md"], 1);
            assert.throws(
                () => runSkillSite(repositoryRoot, ["--check"]),
                /no longer in the skill: site\/skill\/astronomical\/references\/images\.md/,
            );
            runSkillSite(repositoryRoot, []);
            assert.equal(
                fs.existsSync(
                    path.join(repositoryRoot, "site/skill/astronomical/references/images.md"),
                ),
                false,
            );
            assert.equal(readSiteManifest(repositoryRoot).files["references/images.md"], undefined);
        });

        assert.throws(
            () => buildManifestText('{"minimum_app_version": "0.2.123"}', new Map()),
            /skill_version/,
        );
        assert.throws(
            () => buildManifestText('{"skill_version": -1, "minimum_app_version": "0.2.123"}', new Map()),
            /skill_version/,
        );
        assert.throws(() => buildManifestText('{"skill_version": 1}', new Map()), /minimum_app_version/);
        assert.throws(() => buildManifestText("not json", new Map()), /is not JSON/);

        withSkillRepository((repositoryRoot) => {
            assert.throws(
                () => runSkillSite(repositoryRoot, ["--force"]),
                /^Error: usage: cargo xtask skill-site/,
            );
        });
    });
});
