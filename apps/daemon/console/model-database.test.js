const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const modelDatabaseScriptPath = path.join(__dirname, "model-database.js");
const modelDatabaseScript = fs.readFileSync(modelDatabaseScriptPath, "utf8");
const { createConsoleContext } = require("./console-test-support.js");

function createFakeElement(tagName) {
    return {
        tagName: String(tagName || "div").toUpperCase(),
        id: "",
        className: "",
        textContent: "",
        hidden: false,
        value: "",
        checked: true,
        disabled: false,
        tabIndex: 0,
        scope: "",
        dataset: {},
        attributes: {},
        children: [],
        listeners: {},
        setAttribute(name, val) { this.attributes[name] = String(val); },
        getAttribute(name) { return this.attributes[name]; },
        removeAttribute(name) { delete this.attributes[name]; },
        addEventListener(name, fn) { this.listeners[name] = fn; },
        appendChild(child) { this.children.push(child); return child; },
        append(...nodes) { nodes.forEach((n) => this.children.push(n)); },
        replaceChildren(...nodes) { this.children = [...nodes]; },
        focus() { this.focused = true; }
    };
}

function createStudioVm() {
    const byId = new Map();
    const queryMap = new Map();
    const ensureId = (id) => {
        if (!byId.has(id)) {
            const el = createFakeElement("div");
            el.id = id;
            byId.set(id, el);
        }
        return byId.get(id);
    };
    const context = vm.createContext({
        console: { log() {} },
        fetch: async () => ({ ok: false, json: async () => ({}) }),
        document: {
            getElementById: (id) => ensureId(id),
            createElement: (tag) => createFakeElement(tag),
            querySelectorAll: (sel) => queryMap.get(sel) || []
        }
    });
    vm.runInContext(modelDatabaseScript, context, { filename: modelDatabaseScriptPath });
    return { context, ensureId, queryMap };
}

test("should_format_binary_gigabytes_and_handle_zero_or_negative_boundaries", () => {
    const { context } = createStudioVm();

    assert.equal(context.formatModelDatabaseBinaryBytes(0), "0 B");
    assert.equal(context.formatModelDatabaseBinaryBytes(-42), "0 B");
    assert.equal(context.formatModelDatabaseBinaryBytes(Number.NaN), "0 B");
    assert.equal(context.formatModelDatabaseBinaryBytes(512), "512 B");
    assert.equal(context.formatModelDatabaseBinaryBytes(2 * 1048576), "2.0 MB");
    assert.equal(context.formatModelDatabaseBinaryBytes(21.4 * 1073741824), "21.40 GB");
});

test("should_map_model_database_destination_in_observatory_navigation", () => {
    const consoleCtx = createConsoleContext();
    const pathMap = vm.runInContext("OBSERVATORY_PATH_MAP", consoleCtx);
    const reverseMap = vm.runInContext("OBSERVATORY_PATH_TO_DESTINATION_MAP", consoleCtx);

    assert.equal(pathMap["model-database"], "/model-database");
    assert.equal(reverseMap["/model-database"], "model-database");
});

test("should_render_all_three_progressive_disclosure_levels_and_dim_non_tour_tables", () => {
    const { context, ensureId } = createStudioVm();
    const sampleSchemaDoc = {
        model_id: "Qwen4-Test",
        is_loaded: true,
        pack_summary: { entry_count: 2, attached: true },
        schema: {
            architecture_family: "Qwen 4 MoE (4-lane HyperConnections)",
            layer_count: 40,
            routed_experts_per_layer: 256,
            active_experts_per_token: 8,
            maximum_context_tokens: 1048576,
            residual_lane_count: 4,
            footprint: {
                total_checkpoint_bytes: 33 * 1073741824,
                resident_text_bytes: 21 * 1073741824,
                ssd_ngram_table_bytes: 12 * 1073741824,
                kv_state_bytes_per_token: 20480
            },
            tables: [
                {
                    tier: "frozen_catalog",
                    table_name: "catalog.routed_experts",
                    plain_title: "Specialist Knowledge Shards",
                    plain_summary: "256 specialist shards per layer.",
                    tour_topics: ["facts_vs_reasoning", "knowledge_packs"],
                    sql_role: "SHARD ROUTER LIMIT 8",
                    formal_memory_area: "astro_expert_cache",
                    row_count_description: "40 layers x 256 experts",
                    quantization_summary: "4-bit affine",
                    storage_bytes: 18 * 1073741824,
                    columns: [{ column_name: "expert_id", sql_type: "UINT16", constraint: "PRIMARY KEY", comment: "Shard ID" }],
                    partitioning_note: "PARTITION BY LIST (layer_id, expert_id)"
                },
                {
                    tier: "mutable_session",
                    table_name: "session.deltanet_state",
                    plain_title: "Rolling Conversation Summary",
                    plain_summary: "Fixed-size summary across 30 layers.",
                    tour_topics: ["million_token_memory"],
                    sql_role: "ROLLING UPSERT",
                    formal_memory_area: "astro_decoder_state_cache",
                    row_count_description: "30 linear layers",
                    quantization_summary: "FP32",
                    columns: []
                }
            ]
        }
    };

    context. sampleDoc = sampleSchemaDoc;
    vm.runInContext(
        "mdbState.schemaDoc = sampleDoc; mdbState.selectedTableName = 'catalog.routed_experts'; mdbState.activeTour = 'knowledge_packs'; renderModelDatabaseHeaderBadges(sampleDoc); renderModelDatabaseMetrics(sampleDoc.schema); renderModelDatabaseSchemaTiers(); renderModelDatabaseInspector();",
        context
    );

    assert.equal(ensureId("mdb-pack-pill").textContent, "Knowledge Pack: 2 entries · Attached to Chat");
    assert.equal(ensureId("mdb-metric-active-ram").textContent, "21.00 GB");
    const tiers = ensureId("mdb-tiers-container").children;
    assert.equal(tiers.length, 2);
    assert.equal(tiers[0].children[1].children[0].dataset.tourDimmed, "false");
    assert.equal(tiers[1].children[1].children[0].dataset.tourDimmed, "true");

    // Level 1: Plain English
    assert.equal(ensureId("mdb-inspector-body").children[0].textContent, "256 specialist shards per layer.");

    // Level 2: SQL Analogy
    vm.runInContext("mdbState.disclosureLevel = 'sql'; renderModelDatabaseInspector();", context);
    assert.match(ensureId("mdb-inspector-body").children[0].textContent, /SHARD ROUTER LIMIT 8/);

    // Level 3: Raw SQL DDL
    vm.runInContext("mdbState.disclosureLevel = 'ddl'; renderModelDatabaseInspector();", context);
    assert.match(ensureId("mdb-inspector-body").children[0].textContent, /CREATE TABLE catalog\.routed_experts/);
    assert.match(ensureId("mdb-inspector-body").children[0].textContent, /astro_expert_cache/);
});

test("should_render_ask_and_inspect_provenance_and_flag_empty_prompt_validation", async () => {
    const { context, ensureId, queryMap } = createStudioVm();
    const packStep = createFakeElement("div");
    packStep.dataset.mdbStage = "pack";
    queryMap.set("[data-mdb-stage]", [packStep]);

    // Negative test: empty prompt sets aria-invalid without calling fetch.
    ensureId("mdb-query-input").value = "   ";
    await context.runModelDatabaseQuery();
    assert.equal(ensureId("mdb-query-input").attributes["aria-invalid"], "true");

    // Positive test: uncertain result reveals Teach shortcut; Knowledge Pack result lights up stage 2.
    context.renderModelDatabaseQueryResult({
        answer: "I do not have information about Zotopia.",
        knowledge_pack_applied: false,
        prompt_tokens: 18,
        generated_tokens: 10,
        astro_ssd_prompt_cache_restored_tokens: 0,
        provenance: { kind: "uncertain_low_confidence", summary: "Model abstained" }
    });
    assert.equal(ensureId("mdb-teach-shortcut").hidden, false);
    assert.equal(packStep.dataset.active, "false");

    context.renderModelDatabaseQueryResult({
        answer: "The king of Zotopia is Rakoon.",
        knowledge_pack_applied: true,
        prompt_tokens: 42,
        generated_tokens: 8,
        astro_ssd_prompt_cache_restored_tokens: 24,
        provenance: { kind: "knowledge_pack_active", summary: "Entries [1]" }
    });
    assert.equal(ensureId("mdb-teach-shortcut").hidden, true);
    assert.equal(packStep.dataset.active, "true");
    assert.match(ensureId("mdb-query-tokens").textContent, /24 tokens restored from SSD snapshot/);
});
