// Observatory N-Gram SQL Database view unit & component tests (#3578).
// Covers positive, boundary, and negative cases across SQL synthesis, binary
// gigabyte formatting, overview cards, SHA-256 disk integrity / compile status
// presentation, and 72-byte 4-bit row bar scaling.

const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");

const { createConsoleContext } = require("./console-test-support.js");

function evaluate(scriptContext, expressionText, inputs = {}) {
    Object.assign(scriptContext, inputs);
    return JSON.parse(JSON.stringify(vm.runInContext(expressionText, scriptContext)));
}

test("should_format_ngram_bytes_in_binary_gigabytes_and_clamp_negative_inputs", () => {
    const context = createConsoleContext();
    assert.equal(evaluate(context, "formatNgramGigabytes(1073741824)"), "1.00 GB");
    assert.equal(evaluate(context, "formatNgramGigabytes(11520258048)"), "10.73 GB");
    assert.equal(evaluate(context, "formatNgramGigabytes(-500)"), "0.00 GB");
});

test("should_build_escaped_insert_sql_for_triples_and_phrase_facts_and_reject_blank_fields", () => {
    const context = createConsoleContext();
    const tripleSql = evaluate(
        context,
        "buildGuidedInsertSql('triple', 'Rust', \"nightly's version\", '1.103.0 as of 18 March, 2027')"
    );
    assert.equal(
        tripleSql,
        "INSERT INTO facts (entity, relation, value) VALUES ('Rust', 'nightly''s version', '1.103.0 as of 18 March, 2027');"
    );

    const phraseSql = evaluate(
        context,
        "buildGuidedInsertSql('phrase_fact', 'Project Zephyr', '', 'Port 9471 in Zurich')"
    );
    assert.equal(
        phraseSql,
        "INSERT INTO facts (phrase, fact_text) VALUES ('Project Zephyr', 'Port 9471 in Zurich');"
    );

    // Negative / boundary cases: missing required fields must return null.
    assert.equal(evaluate(context, "buildGuidedInsertSql('triple', 'Valdoria', '   ', 'Aurelia')"), null);
    assert.equal(evaluate(context, "buildGuidedInsertSql('phrase_fact', '', '', 'Port 9471')"), null);
});

test("should_present_overview_cards_and_distinct_labels_for_custom_and_readonly_base_models", () => {
    const context = createConsoleContext();
    const cards = evaluate(context, "ngramOverviewCardsModel(overviewForTest)", {
        overviewForTest: {
            model_id: "Qwen4-35B-A3B-Custom",
            base_model_id: "Qwen4-35B-A3B-Base",
            is_custom_ngram_model: true,
            ngram_layer_index: 1,
            head_count: 16,
            row_stride_bytes: 72,
            total_padded_rows: 160_003_584,
            shard_count: 128,
            ssd_ngram_bytes: 11_520_258_048,
            active_fact_count: 4,
            modified_row_count: 264
        }
    });

    assert.equal(cards.length, 4);
    assert.equal(cards[0].label, "Layer-1 Prime Table");
    assert.match(cards[0].value, /160,003,584 rows/);
    assert.equal(cards[1].value, "10.73 GB");
    assert.equal(cards[2].value, "4");
    assert.match(cards[2].note, /264 edited 72-byte rows/);
    assert.equal(cards[3].value, "Qwen4-35B-A3B-Custom");
    assert.match(cards[3].note, /Cloned from Qwen4-35B-A3B-Base/);

    assert.equal(
        evaluate(context, "suggestCustomNgramModelName('Qwen4-35B-A3B')"),
        "Qwen4-35B-A3B-ngram"
    );
    assert.equal(
        evaluate(context, "formatNgramModelOptionLabel({ model_id: 'Qwen4-Base', is_custom_ngram_model: false })"),
        "Qwen4-Base · Base (read-only)"
    );
    assert.equal(
        evaluate(context, "formatNgramModelOptionLabel({ model_id: 'Qwen4-Custom', is_custom_ngram_model: true, active_fact_count: 4 })"),
        "Qwen4-Custom · Custom N-Gram (4 facts)"
    );
});

test("should_map_locked_refining_and_corrupted_fact_rows_with_default_probe_questions", () => {
    const context = createConsoleContext();
    const rows = evaluate(context, "mapVerifiedFactRows(payloadForTest)", {
        payloadForTest: {
            facts: [
                {
                    all_disk_rows_intact: true,
                    stored: {
                        id: 9,
                        revision: 9,
                        compile_status: "locked",
                        target_probability: 0.993,
                        fact: {
                            shape: "triple",
                            entity: "Rust",
                            relation: "nightly version",
                            value: "1.103.0 as of 18 March, 2027"
                        },
                        touched_rows: new Array(88).fill({}),
                        verified_phrasings: [
                            { passed: true }, { passed: true }, { passed: true },
                            { passed: true }, { passed: true }, { passed: true }
                        ]
                    }
                },
                {
                    all_disk_rows_intact: false,
                    stored: {
                        id: 8,
                        revision: 1,
                        compile_status: "locked",
                        target_probability: 0.95,
                        fact: {
                            shape: "phrase_fact",
                            phrase: "Project Zephyr",
                            fact_text: "Port 9471 in Zurich"
                        },
                        touched_rows: [{}],
                        verified_phrasings: []
                    }
                },
                {
                    all_disk_rows_intact: true,
                    stored: {
                        id: 10,
                        revision: 1,
                        compile_status: "refining",
                        target_probability: 0.88,
                        fact: {
                            shape: "triple",
                            entity: "Valdoria",
                            relation: "capital",
                            value: "Aurelia"
                        },
                        touched_rows: [{}],
                        verified_phrasings: [{ passed: true }, { passed: false }]
                    }
                }
            ]
        }
    });

    assert.equal(rows.length, 3);
    assert.equal(rows[0].idLabel, "#9 (r9)");
    assert.equal(rows[0].phrasingsText, "6/6 passed");
    assert.equal(rows[0].statusTone, "ok");
    assert.equal(rows[0].defaultQuestion, "What is the nightly version of Rust?");

    // Negative disk integrity check surfaces danger tone and mismatch text.
    assert.equal(rows[1].relationText, "(phrase fact)");
    assert.match(rows[1].rowsText, /Hash mismatch/);
    assert.equal(rows[1].statusTone, "danger");
    assert.equal(rows[1].defaultQuestion, "What is Project Zephyr?");

    // Staged background refinement surfaces warn tone and partial pass count.
    assert.equal(rows[2].statusText, "Refining paraphrases");
    assert.equal(rows[2].statusTone, "warn");
    assert.equal(rows[2].phrasingsText, "1/2 passed");
});

test("should_scale_72_byte_row_magnitudes_and_handle_all_zero_boundary", () => {
    const context = createConsoleContext();
    assert.deepEqual(evaluate(context, "normalizeRowMagnitudes([0, 0, 0])"), [0, 0, 0]);
    assert.deepEqual(evaluate(context, "normalizeRowMagnitudes([])"), []);
    assert.deepEqual(evaluate(context, "normalizeRowMagnitudes([-0.5, 0.25, 1.0])"), [50, 25, 100]);
    assert.equal(evaluate(context, "formatByteSliceHex([0, 15, 255])"), "00 0f ff");
});
