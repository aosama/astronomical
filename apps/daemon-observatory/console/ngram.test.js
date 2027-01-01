// Standalone N-Gram Studio console unit & component tests.
// Covers positive, boundary, and negative cases across multi-page routing,
// SQL synthesis, binary gigabyte formatting, overview cards, SHA-256 integrity
// + held-out phrasing breakdown, search/shard filtering, and 72-byte row scaling.

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const progressPath = path.join(__dirname, "ngram-progress.js");
const renderPath = path.join(__dirname, "ngram-render.js");
const inspectRenderPath = path.join(__dirname, "ngram-inspect-render.js");
const activityPath = path.join(__dirname, "ngram-activity.js");
const formsPath = path.join(__dirname, "ngram-forms.js");
const controllerPath = path.join(__dirname, "ngram.js");
const progressScript = fs.readFileSync(progressPath, "utf8");
const renderScript = fs.readFileSync(renderPath, "utf8");
const inspectRenderScript = fs.readFileSync(inspectRenderPath, "utf8");
const activityScript = fs.readFileSync(activityPath, "utf8");
const formsScript = fs.readFileSync(formsPath, "utf8");
const controllerScript = fs.readFileSync(controllerPath, "utf8");

function createNgramStudioContext() {
    const context = vm.createContext({
        console: { log() {} },
        window: { location: { pathname: "/ngram" }, addEventListener() {}, scrollTo() {} },
        history: { pushState() {}, replaceState() {} }
    });
    vm.runInContext(progressScript, context, { filename: progressPath });
    vm.runInContext(renderScript, context, { filename: renderPath });
    vm.runInContext(inspectRenderScript, context, { filename: inspectRenderPath });
    vm.runInContext(activityScript, context, { filename: activityPath });
    vm.runInContext(formsScript, context, { filename: formsPath });
    vm.runInContext(controllerScript, context, { filename: controllerPath });
    return context;
}

function evaluate(scriptContext, expressionText, inputs = {}) {
    Object.assign(scriptContext, inputs);
    return JSON.parse(JSON.stringify(vm.runInContext(expressionText, scriptContext)));
}

test("should_resolve_standalone_multi_page_ngram_studio_routes_and_default_unknown_paths", () => {
    const context = createNgramStudioContext();
    assert.equal(evaluate(context, "resolveNgramStudioPage('/ngram')"), "models");
    assert.equal(evaluate(context, "resolveNgramStudioPage('/ngram/')"), "models");
    assert.equal(evaluate(context, "resolveNgramStudioPage('/ngram/facts')"), "facts");
    assert.equal(evaluate(context, "resolveNgramStudioPage('/ngram/teach/')"), "teach");
    assert.equal(evaluate(context, "resolveNgramStudioPage('/ngram/sql')"), "sql");
    assert.equal(evaluate(context, "resolveNgramStudioPage('/ngram/verify')"), "verify");
    assert.equal(evaluate(context, "resolveNgramStudioPage('/ngram/xray')"), "xray");
    assert.equal(evaluate(context, "resolveNgramStudioPage('/ngram/ablate')"), "ablate");
    assert.equal(evaluate(context, "resolveNgramStudioPage('/ngram/shards')"), "shards");
    // Boundary & negative cases fall back safely to models.
    assert.equal(evaluate(context, "resolveNgramStudioPage('/ngram/does-not-exist')"), "models");
    assert.equal(evaluate(context, "resolveNgramStudioPage('/overview')"), "models");
    assert.equal(evaluate(context, "buildNgramStudioPath('ablate')"), "/ngram/ablate");
    assert.equal(evaluate(context, "buildNgramStudioPath('invalid')"), "/ngram/models");
});

test("should_format_ngram_bytes_in_binary_gigabytes_and_clamp_negative_inputs", () => {
    const context = createNgramStudioContext();
    assert.equal(evaluate(context, "formatNgramGigabytes(1073741824)"), "1.00 GB");
    assert.equal(evaluate(context, "formatNgramGigabytes(11520258048)"), "10.73 GB");
    assert.equal(evaluate(context, "formatNgramGigabytes(-500)"), "0.00 GB");
});

test("should_build_escaped_insert_sql_for_triples_and_phrase_facts_and_reject_blank_fields", () => {
    const context = createNgramStudioContext();
    const tripleSql = evaluate(
        context,
        "buildGuidedInsertSql('triple', 'Project Zephyr', \"primary's port\", '9471 in Zurich')"
    );
    assert.equal(
        tripleSql,
        "INSERT INTO facts (entity, relation, value) VALUES ('Project Zephyr', 'primary''s port', '9471 in Zurich');"
    );

    const phraseSql = evaluate(
        context,
        "buildGuidedInsertSql('phrase_fact', 'Lonely Runner Conjecture', '', 'proved for 8 runners in 2025 by Matthieu Rosenfeld')"
    );
    assert.equal(
        phraseSql,
        "INSERT INTO facts (phrase, fact_text) VALUES ('Lonely Runner Conjecture', 'proved for 8 runners in 2025 by Matthieu Rosenfeld');"
    );

    // Negative / boundary cases: missing required fields must return null.
    assert.equal(evaluate(context, "buildGuidedInsertSql('triple', 'Boreal', '   ', 'Nordhaven')"), null);
    assert.equal(evaluate(context, "buildGuidedInsertSql('phrase_fact', '', '', 'Port 9471')"), null);
});

test("should_present_overview_cards_and_distinct_labels_for_custom_and_readonly_base_models", () => {
    const context = createNgramStudioContext();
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
    assert.equal(cards[0].label, "Memory Table Size");
    assert.match(cards[0].value, /160,003,584 rows/);
    assert.equal(cards[1].value, "10.73 GB");
    assert.equal(cards[2].value, "4");
    assert.match(cards[2].note, /264 edited memory rows/);
    assert.equal(cards[3].value, "Qwen4-35B-A3B-Custom");

    assert.equal(
        evaluate(context, "suggestCustomNgramModelName('Qwen4-35B-A3B')"),
        "Qwen4-35B-A3B-ngram"
    );
    assert.equal(
        evaluate(context, "formatNgramModelOptionLabel({ model_id: 'Qwen4-Base', is_custom_ngram_model: false })"),
        "Qwen4-Base · Original (read-only)"
    );
    assert.equal(
        evaluate(context, "formatNgramModelOptionLabel({ model_id: 'Qwen4-Custom', is_custom_ngram_model: true, active_fact_count: 4 })"),
        "Qwen4-Custom · Custom (4 facts)"
    );
});

test("should_map_and_filter_facts_with_supervised_held_out_and_integrity_states", () => {
    const context = createNgramStudioContext();
    const rows = evaluate(context, "mapVerifiedFactRows(payloadForTest)", {
        payloadForTest: {
            facts: [
                {
                    all_disk_rows_intact: true,
                    stored: {
                        id: 1,
                        revision: 2,
                        compile_status: "locked",
                        target_probability: 0.99,
                        fact: {
                            shape: "phrase_fact",
                            phrase: "Lonely Runner Conjecture",
                            fact_text: "proved for 8 runners in 2025 by Matthieu Rosenfeld"
                        },
                        touched_rows: new Array(40).fill({}),
                        verified_phrasings: [
                            { passed: true, suite_role: "template" },
                            { passed: true, suite_role: "generated_supervised" },
                            { passed: true, suite_role: "generated_held_out" },
                            { passed: false, suite_role: "generated_held_out" }
                        ],
                        locality_check: { probed_fact_ids: [], regressions: [], completed: true }
                    }
                },
                {
                    all_disk_rows_intact: false,
                    overwritten_row_count: 1,
                    colliding_fact_ids: [4],
                    stored: {
                        id: 2,
                        revision: 1,
                        compile_status: "locked",
                        target_probability: 0.95,
                        fact: {
                            shape: "triple",
                            entity: "Project Zephyr",
                            relation: "port",
                            value: "9471 in Zurich"
                        },
                        touched_rows: [{ global_row_id: 77 }],
                        verified_phrasings: []
                    }
                },
                {
                    all_disk_rows_intact: true,
                    stored: {
                        id: 3,
                        revision: 1,
                        compile_status: "refining",
                        target_probability: 0.88,
                        fact: {
                            shape: "phrase_fact",
                            phrase: "Kervaire invariant problem",
                            fact_text: "solved in dimension 126"
                        },
                        touched_rows: [{ global_row_id: 12 }],
                        verified_phrasings: [
                            { passed: true, suite_role: "template" },
                            { passed: false, suite_role: "template" }
                        ]
                    }
                },
                {
                    // Boundary & negative: a `refining` fact whose rows were overwritten on disk
                    // MUST classify as `Overwritten` (`danger`), never masked as `Needs Polish`.
                    all_disk_rows_intact: false,
                    overwritten_row_count: 1,
                    colliding_fact_ids: [1],
                    stored: {
                        id: 4,
                        revision: 1,
                        compile_status: "refining",
                        target_probability: 0.91,
                        fact: {
                            shape: "triple",
                            entity: "Firstness-Firstness relation",
                            relation: "math model",
                            value: "stochastic gradient search"
                        },
                        touched_rows: [{ global_row_id: 77 }],
                        verified_phrasings: [
                            { passed: true, suite_role: "template" }
                        ]
                    }
                }
            ]
        }
    });

    assert.equal(rows.length, 4);
    assert.equal(rows[0].phrasingsText, "2/2 test questions passed");
    assert.equal(rows[0].heldOutNote, "1/2 new phrasings passed");
    assert.equal(rows[0].statusKey, "ready");
    assert.equal(rows[0].statusText, "Ready");
    assert.equal(rows[0].statusTone, "ok");
    assert.equal(rows[0].defaultQuestion, "What do you know about Lonely Runner Conjecture?");

    // Negative: disk mismatch yields Overwritten (danger) with exact sibling attribution,
    // and empty verified_phrasings reports "Not verified yet".
    assert.equal(rows[1].statusKey, "overwritten");
    assert.equal(rows[1].statusText, "Overwritten");
    assert.equal(rows[1].statusTone, "danger");
    assert.equal(rows[1].rowsText, "1/1 rows overwritten by #4");
    assert.match(rows[1].phrasingsText, /^Not verified yet/);
    assert.equal(rows[1].defaultQuestion, "What is the port of Project Zephyr?");

    // Resting partial recall yields "Needs Polish" (never misleading "Finishing…").
    assert.equal(rows[2].statusKey, "needs-polish");
    assert.equal(rows[2].statusTone, "warn");
    assert.equal(rows[2].statusText, "Needs Polish");

    // Refining + !all_disk_rows_intact must surface as Overwritten (never masked by Refining).
    assert.equal(rows[3].statusKey, "overwritten");
    assert.equal(rows[3].statusText, "Overwritten");
    assert.equal(rows[3].statusTone, "danger");
    assert.equal(rows[3].rowsText, "1/1 rows overwritten by #1");

    // Status summary counts form a strict partition: ready + needsPolish + overwritten === total.
    const counts = evaluate(context, "summarizeFactCounts(rowsForFilter)", { rowsForFilter: rows });
    assert.equal(counts.total, 4);
    assert.equal(counts.readyCount, 1);
    assert.equal(counts.needsPolishCount, 1);
    assert.equal(counts.overwrittenCount, 2);
    assert.equal(counts.readyCount + counts.needsPolishCount + counts.overwrittenCount, counts.total);

    const readyOnly = evaluate(context, "filterVerifiedFactRows(rowsForFilter, '', 'ready')", { rowsForFilter: rows });
    assert.equal(readyOnly.length, 1);
    assert.equal(readyOnly[0].id, 1);

    const needsPolishOnly = evaluate(context, "filterVerifiedFactRows(rowsForFilter, '', 'needs-polish')", { rowsForFilter: rows });
    assert.equal(needsPolishOnly.length, 1);
    assert.equal(needsPolishOnly[0].id, 3);

    const overwrittenOnly = evaluate(context, "filterVerifiedFactRows(rowsForFilter, '', 'overwritten')", { rowsForFilter: rows });
    assert.deepEqual(overwrittenOnly.map((item) => item.id), [2, 4]);

    const filtered = evaluate(context, "filterVerifiedFactRows(rowsForFilter, 'zurich')", { rowsForFilter: rows });
    assert.equal(filtered.length, 1);
    assert.equal(filtered[0].id, 2);
    const byOverwriter = evaluate(context, "filterVerifiedFactRows(rowsForFilter, 'overwritten by #4')", { rowsForFilter: rows });
    assert.equal(byOverwriter.length, 1);
    assert.equal(byOverwriter[0].id, 2);
    const emptyFilter = evaluate(context, "filterVerifiedFactRows(rowsForFilter, 'nonexistent')", { rowsForFilter: rows });
    assert.equal(emptyFilter.length, 0);

    // Render signature stays stable when unchanged (preventing scroll-resetting DOM replacement)
    // and changes whenever status, filter, or fact content changes.
    const sigA = evaluate(context, "buildFactsRenderSignature(rowsForFilter, rowsForFilter, 'all', '')", { rowsForFilter: rows });
    const sigB = evaluate(context, "buildFactsRenderSignature(rowsForFilter, rowsForFilter, 'all', '  ')", { rowsForFilter: rows });
    const sigReady = evaluate(context, "buildFactsRenderSignature(rowsForFilter, readyRows, 'ready', '')", { rowsForFilter: rows, readyRows: readyOnly });
    assert.equal(sigA, sigB);
    assert.notEqual(sigA, sigReady);
});

test("should_scale_72_byte_row_magnitudes_and_filter_modified_shards", () => {
    const context = createNgramStudioContext();
    assert.deepEqual(evaluate(context, "normalizeRowMagnitudes([0, 0, 0])"), [0, 0, 0]);
    assert.deepEqual(evaluate(context, "normalizeRowMagnitudes([])"), []);
    assert.deepEqual(evaluate(context, "normalizeRowMagnitudes([-0.5, 0.25, 1.0])"), [50, 25, 100]);
    assert.equal(evaluate(context, "formatByteSliceHex([0, 15, 255])"), "00 0f ff");

    const shards = [
        { shard_index: 0, modified_row_count: 0 },
        { shard_index: 1, modified_row_count: 4 },
        { shard_index: 2, modified_row_count: 0 }
    ];
    assert.equal(evaluate(context, "filterShardAtlasEntries(shardsForTest, false).length", { shardsForTest: shards }), 3);
    const modifiedOnly = evaluate(context, "filterShardAtlasEntries(shardsForTest, true)", { shardsForTest: shards });
    assert.equal(modifiedOnly.length, 1);
    assert.equal(modifiedOnly[0].shard_index, 1);
});

test("should_parse_worker_progress_percent_step_fractions_eta_and_elapsed_time", () => {
    const context = createNgramStudioContext();
    const warmup = evaluate(
        context,
        "parseNgramProgressMessage('[stage-1a warmup 46%] Step 11/24 loss=1.24 (ETA 15.9s, total 13.8s)')"
    );
    assert.equal(warmup.percent, 46);
    assert.equal(warmup.etaText, "ETA 15.9s");

    const ste = evaluate(
        context,
        "parseNgramProgressMessage('[stage-1c 4bit-STE] Step 3/5 loss=0.0684 mean_prob=93.4%')"
    );
    assert.equal(ste.percent, 60);
    assert.equal(ste.etaText, "");

    const verify = evaluate(
        context,
        "parseNgramProgressMessage('[verify 7/10 PASS] What do you know about X?')"
    );
    assert.equal(verify.percent, 70);

    // Boundary & negative: plain text keeps progress indeterminate (null), negative seconds clamp to 0:00.
    const plain = evaluate(context, "parseNgramProgressMessage('Restoring original 72-byte rows…')");
    assert.equal(plain.percent, null);
    assert.equal(evaluate(context, "parseNgramProgressMessage('')").percent, null);
    assert.equal(evaluate(context, "formatElapsedSeconds(0)"), "0:00");
    assert.equal(evaluate(context, "formatElapsedSeconds(83)"), "1:23");
    assert.equal(evaluate(context, "formatElapsedSeconds(-12)"), "0:00");
});

test("should_advance_compile_progress_monotonically_across_stages_with_smoothed_eta", () => {
    const context = createNgramStudioContext();
    const updates = evaluate(context, `(() => {
        const tracker = createNgramActivityTracker("compile");
        const timeline = [
            [1, "Preparing Qwen 4 GPU worker for Layer-1 N-gram compilation…"],
            [4, "[shards 50%] Mapped shard 8/16 (model-00008.safetensors, elapsed 3.0s, ETA 3.0s)"],
            [8, "[bind 100%] Bound 40/40 Qwen4 decoder layers (ETA 0.0s)"],
            [10, "[expressions] Generating natural question paraphrases for 'Kervaire'…"],
            [15, "[expressions] 'Kervaire': 6/6 valid rewrites (3 supervised, 3 held-out)"],
            [20, "[stage-1a warmup 50%] Step 6/12 loss=0.81 mean_prob=79.5% worst_tok=44.2% (ETA 10.0s, total 5.0s)"],
            [32, "[stage-1a joint 50%] Step 9/18 loss=0.14 mean_prob=95.2% worst_tok=74.8% (ETA 12.0s, total 17.0s)"],
            [44, "[stage-1b allocate] Mapped 1 cluster(s) across 40 N-gram rows in 1.20ms"],
            [50, "[stage-1c 4bit-STE] Step 3/5 loss=0.05 mean_prob=98.1% worst_tok=88.3% (ETA 4.0s)"],
            [58, "[verify 5/10 PASS] 'What do you know about Kervaire?' -> 'solved in dimension 126'"],
            [64, "[polish round 1] Refining 1 phrasing(s) across 16 N-gram rows…"],
            [68, "[compile 50% FP32] Step 6/12 loss=0.08 mean_prob=97.0% worst_tok=82.0% (ETA 6.0s)"],
            [74, "[verify 10/10 PASS] 'Tell me about Kervaire' -> 'solved in dimension 126'"],
            [77, "[locality] Battery probed 2 candidate fact group(s); 0 regression(s)"],
            [79, "[sync 100%] Compiled rows saved to disk; refreshing serving engine and astro_ssd_prompt_cache…"]
        ];
        return timeline.map(([secs, line]) => advanceNgramActivityTracker(tracker, line, secs));
    })()`);

    assert.equal(updates.length, 15);
    // Monotonicity: percent must never jump backwards across stage transitions.
    for (let idx = 1; idx < updates.length; idx++) {
        assert.ok(
            updates[idx].percent >= updates[idx - 1].percent,
            "expected monotonic percent at step " + idx + ": " + updates[idx - 1].percent + " -> " + updates[idx].percent
        );
        assert.ok(updates[idx].percent <= 99, "in-flight progress must stay <= 99%");
    }
    assert.equal(updates[1].stageBadge, "Step 1/5");
    assert.equal(updates[1].etaText, "Step ~3s");
    assert.equal(updates[4].stageBadge, "Step 2/5");
    assert.equal(updates[5].stageBadge, "Step 3/5");
    assert.match(updates[5].detailText, /confidence 79\.5%.*weakest word 44\.2%/);
    assert.match(updates[6].etaText, /^~(?:\d+m \d+s|\d+s) left$/);
    assert.equal(updates[9].stageBadge, "Step 4/5");
    assert.equal(updates[13].stageBadge, "Step 5/5");
    assert.equal(updates[14].percent, 98);

    // Boundary & negative: empty lines, negative ETA, and non-compile SQL verb check.
    assert.equal(evaluate(context, "formatEtaDuration(0, '')"), "");
    assert.equal(evaluate(context, "formatEtaDuration(-4, 'Stage')"), "");
    assert.equal(evaluate(context, "formatEtaDuration(75, '')"), "~1m 15s left");
    assert.equal(evaluate(context, "isCompileSqlStatement('INSERT INTO facts (phrase, fact_text) VALUES (1, 2);')"), true);
    assert.equal(evaluate(context, "isCompileSqlStatement('  update facts set value = 1;')"), true);
    assert.equal(evaluate(context, "isCompileSqlStatement('DELETE FROM facts WHERE id = 9;')"), false);
    assert.equal(evaluate(context, "isCompileSqlStatement('SELECT * FROM facts;')"), false);
});

test("should_format_verification_replies_and_build_rich_teach_compile_report_model", () => {
    const context = createNgramStudioContext();
    const cleanedFail = evaluate(
        context,
        "formatVerificationReplyForDisplay(\"off(ok=false, p1=14%): 'It is an open problem.' | high(ok=false, mt=false): 'It is an open problem.'\")"
    );
    assert.equal(cleanedFail.replyText, "It is an open problem.");
    assert.equal(cleanedFail.confidenceNote, "1st-token 14%");

    const cleanedPass = evaluate(context, "formatVerificationReplyForDisplay('Solved in dimension 126.')");
    assert.equal(cleanedPass.replyText, "Solved in dimension 126.");
    assert.equal(cleanedPass.confidenceNote, "");
    assert.equal(evaluate(context, "formatVerificationReplyForDisplay('')").replyText, "(empty reply)");

    const lockedReport = evaluate(context, "buildTeachReportModel(lockedOutcome)", {
        lockedOutcome: {
            kind: "mutated",
            compile_status: "locked",
            status_message: "Compiled 1 fact(s) in 82.3s (7/7 supervised passed).",
            affected_facts: [
                {
                    id: 20,
                    revision: 1,
                    compile_status: "locked",
                    compile_elapsed_ms: 82340,
                    target_probability: 0.986,
                    fact: {
                        shape: "phrase_fact",
                        phrase: "Kervaire invariant problem",
                        fact_text: "solved in dimension 126 in 2024 by Lin, Wang, and Xu"
                    },
                    touched_rows: new Array(40).fill({ global_row_id: 100, shard_index: 1 }),
                    verified_phrasings: [
                        { question: "What do you know about Kervaire invariant problem?", reply_text: "Solved in dimension 126.", passed: true, suite_role: "template" },
                        { question: "Who solved Kervaire invariant problem?", reply_text: "Lin, Wang, and Xu.", passed: true, suite_role: "generated_held_out" }
                    ],
                    locality_check: { probed_fact_ids: [13, 19], regressions: [], completed: true }
                }
            ]
        }
    });
    assert.equal(lockedReport.hasFact, true);
    assert.equal(lockedReport.isRefining, false);
    assert.equal(lockedReport.statusTone, "ok");
    assert.match(lockedReport.headline, /Fact #20 learned and saved/);
    assert.equal(lockedReport.kpis.length, 4);
    assert.equal(lockedReport.kpis[0].value, "#20 (v1)");
    assert.equal(lockedReport.kpis[1].value, "82.3s");
    assert.equal(lockedReport.kpis[2].value, "1/1 test questions passed");
    assert.equal(lockedReport.kpis[2].note, "1/1 new phrasings passed");
    assert.equal(lockedReport.kpis[3].value, "40 rows");
    assert.match(lockedReport.kpis[3].note, /0 other facts affected \(2 checked\)/);
    assert.equal(lockedReport.defaultQuestion, "What do you know about Kervaire invariant problem?");

    // Negative / boundary: missing affected_facts falls back cleanly without crashing.
    const emptyReport = evaluate(context, "buildTeachReportModel({ compile_status: 'refining', status_message: 'Queued' })");
    assert.equal(emptyReport.hasFact, false);
    assert.equal(emptyReport.isRefining, true);
    assert.equal(emptyReport.statusPillText, "Needs Polish");
    assert.equal(emptyReport.statusTone, "warn");
});
