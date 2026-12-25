// Observatory Model Database & Knowledge Studio (#3520):
// Guided Schema Explorer, 3-Level Progressive Disclosure, 3 Plain-English Tours,
// and Ask & Inspect X-Ray. All text is written via textContent / createElement.

const MDB_MODELS_URL = "/v1/model-database/models";
const MDB_SCHEMA_URL = "/v1/model-database/schema";
const MDB_QUERY_URL = "/v1/model-database/query";
const MDB_BINARY_GIB = 1073741824;
const MDB_BINARY_MIB = 1048576;

const MDB_GUIDED_TOURS = {
    all: {
        title: "All Model Tables — Complete Four-Tier Architecture",
        body: "Click any table card to inspect what it does in Plain English, how it maps to a SQL database operator, or its raw CREATE TABLE schema and binary-GB memory footprint."
    },
    facts_vs_reasoning: {
        title: "Guided Tour 1: Where Facts vs. Reasoning Live",
        body: "Facts and reasoning are physically separated: Phrase Lookup Shards and Specialist Knowledge Shards store domain facts (only a handful wake up per word), while the Always-On Reasoning & Grammar Core runs on every single word to handle deduction and sentence structure."
    },
    million_token_memory: {
        title: "Guided Tour 2: How a 1M-Token Chat Fits in Memory",
        body: "Three-quarters of the layers compress history into a fixed-size Rolling Conversation Summary that never grows, while only one-quarter keep an Indexed Verbatim History—backed by Saved Prefix Snapshots on your SSD and the Draft-and-Verify Accelerator."
    },
    knowledge_packs: {
        title: "Guided Tour 3: How Knowledge Packs Work Without Changing Model Files",
        body: "Your model files stay 100% read-only. A Knowledge Pack compiles facts, 1:N collections, IF-THEN rules, and retractions into Indexed Verbatim History and Saved Prefix Snapshots on SSD so repeat chats restore them in milliseconds."
    }
};

const MDB_TIER_META = [
    { key: "frozen_catalog", title: "1. Model Knowledge Tables", subtitle: "Read-only checkpoint tables in memory and on SSD" },
    { key: "mutable_session", title: "2. Conversation Memory Tables", subtitle: "Live per-chat summaries, verbatim history, and SSD snapshots" },
    { key: "in_flight_pipeline", title: "3. Active Step Working Highway", subtitle: "Temporary working buffers recycled after every step" },
    { key: "speculative_savepoint", title: "4. Draft-and-Verify Accelerator", subtitle: "Lossless multi-word drafting verified in one pass" }
];

let mdbState = {
    models: [],
    readyModelId: null,
    selectedModelId: null,
    schemaDoc: null,
    selectedTableName: null,
    disclosureLevel: "plain",
    activeTour: "all",
    activeSubtab: "schema",
    initialized: false
};

function formatModelDatabaseBinaryBytes(byteCount) {
    if (typeof byteCount !== "number" || !Number.isFinite(byteCount) || byteCount <= 0) {
        return "0 B";
    }
    if (byteCount >= MDB_BINARY_GIB) {
        return (byteCount / MDB_BINARY_GIB).toFixed(2) + " GB";
    }
    if (byteCount >= MDB_BINARY_MIB) {
        return (byteCount / MDB_BINARY_MIB).toFixed(1) + " MB";
    }
    if (byteCount >= 1024) {
        return (byteCount / 1024).toFixed(1) + " KB";
    }
    return Math.round(byteCount) + " B";
}

function wireModelDatabaseStudio() {
    if (mdbState.initialized) return;
    const root = document.getElementById("model-database-view");
    if (!root) return;
    mdbState.initialized = true;
    wireModelDatabaseSubtabs();
    wireModelDatabaseTourChips();
    wireModelDatabaseDisclosureButtons();
    wireModelDatabaseModelSelect();
    wireModelDatabaseQueryForm();
    if (typeof wireModelDatabaseComposer === "function") {
        wireModelDatabaseComposer();
    }
    refreshModelDatabaseCatalog();
}

function wireModelDatabaseSubtabs() {
    const tabs = Array.from(document.querySelectorAll("[data-mdb-tab]"));
    tabs.forEach((tab, idx) => {
        tab.addEventListener("click", () => selectModelDatabaseSubtab(tab.dataset.mdbTab));
        tab.addEventListener("keydown", (event) => {
            if (event.key !== "ArrowRight" && event.key !== "ArrowLeft" && event.key !== "Home" && event.key !== "End") {
                return;
            }
            event.preventDefault();
            let nextIndex = idx;
            if (event.key === "ArrowRight") nextIndex = (idx + 1) % tabs.length;
            if (event.key === "ArrowLeft") nextIndex = (idx - 1 + tabs.length) % tabs.length;
            if (event.key === "Home") nextIndex = 0;
            if (event.key === "End") nextIndex = tabs.length - 1;
            tabs[nextIndex].focus();
            selectModelDatabaseSubtab(tabs[nextIndex].dataset.mdbTab);
        });
    });
}

function selectModelDatabaseSubtab(subtabId) {
    mdbState.activeSubtab = subtabId;
    document.querySelectorAll("[data-mdb-tab]").forEach((tab) => {
        const isSelected = tab.dataset.mdbTab === subtabId;
        tab.setAttribute("aria-selected", isSelected ? "true" : "false");
        tab.tabIndex = isSelected ? 0 : -1;
    });
    document.querySelectorAll("[data-mdb-panel]").forEach((panel) => {
        panel.hidden = panel.dataset.mdbPanel !== subtabId;
    });
    if (subtabId === "pack" && typeof refreshModelDatabasePack === "function") {
        refreshModelDatabasePack();
    }
}

function wireModelDatabaseTourChips() {
    document.querySelectorAll("[data-mdb-tour]").forEach((button) => {
        button.addEventListener("click", () => {
            mdbState.activeTour = button.dataset.mdbTour;
            renderModelDatabaseTours();
            renderModelDatabaseSchemaTiers();
        });
    });
}

function wireModelDatabaseDisclosureButtons() {
    document.querySelectorAll("[data-mdb-level]").forEach((button) => {
        button.addEventListener("click", () => {
            mdbState.disclosureLevel = button.dataset.mdbLevel;
            renderModelDatabaseInspector();
        });
    });
}

function wireModelDatabaseModelSelect() {
    const select = document.getElementById("mdb-model-select");
    if (!select) return;
    select.addEventListener("change", () => {
        mdbState.selectedModelId = select.value || null;
        mdbState.selectedTableName = null;
        loadModelDatabaseSchema(mdbState.selectedModelId);
        if (typeof refreshModelDatabasePack === "function") {
            refreshModelDatabasePack();
        }
    });
}

async function refreshModelDatabaseCatalog() {
    try {
        const response = await fetch(MDB_MODELS_URL);
        if (!response.ok) return;
        const payload = await response.json();
        mdbState.models = Array.isArray(payload.models) ? payload.models : [];
        mdbState.readyModelId = payload.ready_model_id || null;
        if (!mdbState.selectedModelId || !mdbState.models.some((m) => m.model_id === mdbState.selectedModelId)) {
            mdbState.selectedModelId = mdbState.readyModelId
                || (mdbState.models[0] ? mdbState.models[0].model_id : null);
        }
        renderModelDatabasePicker();
        if (mdbState.selectedModelId) {
            await loadModelDatabaseSchema(mdbState.selectedModelId);
            if (typeof refreshModelDatabasePack === "function") {
                await refreshModelDatabasePack();
            }
        }
    } catch (_err) {
        setMdbText("mdb-empty-notice", "Waiting for the local Astronomical server…");
    }
}

function renderModelDatabasePicker() {
    const select = document.getElementById("mdb-model-select");
    const emptyNotice = document.getElementById("mdb-empty-notice");
    if (!select) return;
    select.replaceChildren();
    if (mdbState.models.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No downloaded chat models yet";
        select.appendChild(opt);
        if (emptyNotice) {
            emptyNotice.hidden = false;
            emptyNotice.textContent = "Download a chat model from the Download tab to explore its database schema and build Knowledge Packs.";
        }
        return;
    }
    if (emptyNotice) emptyNotice.hidden = true;
    mdbState.models.forEach((model) => {
        const opt = document.createElement("option");
        opt.value = model.model_id;
        const readyTag = model.is_loaded ? " · Loaded" : "";
        const sizeLabel = formatModelDatabaseBinaryBytes(model.model_size_bytes);
        opt.textContent = model.model_id + " (" + sizeLabel + readyTag + ")";
        opt.selected = model.model_id === mdbState.selectedModelId;
        select.appendChild(opt);
    });
}

async function loadModelDatabaseSchema(modelId) {
    if (!modelId) return;
    try {
        const url = MDB_SCHEMA_URL + "?model=" + encodeURIComponent(modelId);
        const response = await fetch(url);
        if (!response.ok) return;
        mdbState.schemaDoc = await response.json();
        const tables = (mdbState.schemaDoc.schema && mdbState.schemaDoc.schema.tables) || [];
        if (!mdbState.selectedTableName && tables.length > 0) {
            mdbState.selectedTableName = tables[0].table_name;
        }
        renderModelDatabaseHeaderBadges(mdbState.schemaDoc);
        renderModelDatabaseMetrics(mdbState.schemaDoc.schema);
        renderModelDatabaseTours();
        renderModelDatabaseSchemaTiers();
        renderModelDatabaseInspector();
    } catch (_err) {
        return;
    }
}

function renderModelDatabaseHeaderBadges(schemaDoc) {
    const loadedBadge = document.getElementById("mdb-loaded-pill");
    const packBadge = document.getElementById("mdb-pack-pill");
    if (loadedBadge) {
        loadedBadge.textContent = schemaDoc.is_loaded ? "Loaded in memory" : "On disk (loads on query)";
        loadedBadge.dataset.tone = schemaDoc.is_loaded ? "ok" : "neutral";
    }
    if (packBadge && schemaDoc.pack_summary) {
        const count = schemaDoc.pack_summary.entry_count || 0;
        const attached = Boolean(schemaDoc.pack_summary.attached);
        packBadge.textContent = count === 0
            ? "Knowledge Pack: 0 entries"
            : "Knowledge Pack: " + count + (count === 1 ? " entry" : " entries") + (attached ? " · Attached to Chat" : " · Draft");
        packBadge.dataset.tone = attached ? "active" : "neutral";
    }
}

function renderModelDatabaseMetrics(schema) {
    if (!schema || !schema.footprint) return;
    const fp = schema.footprint;
    setMdbText("mdb-metric-family", schema.architecture_family || "—");
    setMdbText(
        "mdb-metric-layers",
        schema.layer_count + " layers" + (schema.routed_experts_per_layer > 0
            ? " · top " + schema.active_experts_per_token + " of " + schema.routed_experts_per_layer + " specialists"
            : " · dense")
    );
    setMdbText("mdb-metric-active-ram", formatModelDatabaseBinaryBytes(fp.resident_text_bytes));
    setMdbText(
        "mdb-metric-ssd",
        fp.ssd_ngram_table_bytes > 0
            ? formatModelDatabaseBinaryBytes(fp.ssd_ngram_table_bytes) + " phrase shards on SSD"
            : "Total on disk: " + formatModelDatabaseBinaryBytes(fp.total_checkpoint_bytes)
    );
    setMdbText("mdb-metric-context", Number(schema.maximum_context_tokens || 0).toLocaleString("en-US") + " words/tokens");
    setMdbText(
        "mdb-metric-kv",
        formatModelDatabaseBinaryBytes(fp.kv_state_bytes_per_token) + "/token verbatim history"
    );
    setMdbText("mdb-metric-tables", ((schema.tables && schema.tables.length) || 0) + " logical tables");
    setMdbText("mdb-metric-lanes", (schema.residual_lane_count || 1) + "-lane working highway");
}

function renderModelDatabaseTours() {
    document.querySelectorAll("[data-mdb-tour]").forEach((btn) => {
        btn.setAttribute("aria-pressed", btn.dataset.mdbTour === mdbState.activeTour ? "true" : "false");
    });
    const story = MDB_GUIDED_TOURS[mdbState.activeTour] || MDB_GUIDED_TOURS.all;
    setMdbText("mdb-tour-story-title", story.title);
    setMdbText("mdb-tour-story-body", story.body);
}

function renderModelDatabaseSchemaTiers() {
    const container = document.getElementById("mdb-tiers-container");
    if (!container) return;
    container.replaceChildren();
    const tables = (mdbState.schemaDoc && mdbState.schemaDoc.schema && mdbState.schemaDoc.schema.tables) || [];
    MDB_TIER_META.forEach((tierMeta) => {
        const tierTables = tables.filter((t) => t.tier === tierMeta.key);
        if (tierTables.length === 0) return;
        const box = document.createElement("section");
        box.className = "mdb-tier-box";
        const heading = document.createElement("div");
        heading.className = "mdb-tier-heading";
        const h3 = document.createElement("h3");
        h3.textContent = tierMeta.title;
        const sub = document.createElement("p");
        sub.className = "mdb-tier-subtitle";
        sub.textContent = tierMeta.subtitle;
        heading.append(h3, sub);
        const grid = document.createElement("div");
        grid.className = "mdb-tier-cards";
        tierTables.forEach((table) => grid.appendChild(createTableCardButton(table)));
        box.append(heading, grid);
        container.appendChild(box);
    });
}

function createTableCardButton(table) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "mdb-table-card";
    btn.setAttribute("aria-pressed", table.table_name === mdbState.selectedTableName ? "true" : "false");
    const matchesTour = mdbState.activeTour === "all"
        || (Array.isArray(table.tour_topics) && table.tour_topics.includes(mdbState.activeTour));
    btn.dataset.tourDimmed = matchesTour ? "false" : "true";

    const title = document.createElement("span");
    title.className = "mdb-table-card-title";
    title.textContent = table.plain_title || table.table_name;
    const sqlName = document.createElement("code");
    sqlName.className = "mdb-table-card-sql";
    sqlName.textContent = table.table_name;
    const summary = document.createElement("span");
    summary.className = "mdb-table-card-summary";
    summary.textContent = table.plain_summary || table.sql_role;
    btn.append(title, sqlName, summary);
    btn.addEventListener("click", () => {
        mdbState.selectedTableName = table.table_name;
        renderModelDatabaseSchemaTiers();
        renderModelDatabaseInspector();
    });
    return btn;
}

function renderModelDatabaseInspector() {
    document.querySelectorAll("[data-mdb-level]").forEach((btn) => {
        btn.setAttribute("aria-pressed", btn.dataset.mdbLevel === mdbState.disclosureLevel ? "true" : "false");
    });
    const body = document.getElementById("mdb-inspector-body");
    if (!body) return;
    body.replaceChildren();
    const tables = (mdbState.schemaDoc && mdbState.schemaDoc.schema && mdbState.schemaDoc.schema.tables) || [];
    const table = tables.find((t) => t.table_name === mdbState.selectedTableName) || tables[0];
    if (!table) return;
    setMdbText("mdb-inspector-title", table.plain_title || table.table_name);
    setMdbText("mdb-inspector-table-id", table.table_name);

    if (mdbState.disclosureLevel === "plain") {
        renderPlainInspectorLevel(body, table);
    } else if (mdbState.disclosureLevel === "sql") {
        renderSqlInspectorLevel(body, table);
    } else {
        renderDdlInspectorLevel(body, table);
    }
}

function renderPlainInspectorLevel(container, table) {
    const lead = document.createElement("p");
    lead.textContent = table.plain_summary || table.sql_role;
    const list = document.createElement("dl");
    list.className = "overview-memory-limit-list";
    appendFactRow(list, "Rows / scale", table.row_count_description);
    if (typeof table.storage_bytes === "number" && table.storage_bytes > 0) {
        appendFactRow(list, "Footprint (binary GB)", formatModelDatabaseBinaryBytes(table.storage_bytes));
    }
    if (table.per_token_or_fixed_note) {
        appendFactRow(list, "Growth behavior", table.per_token_or_fixed_note);
    }
    container.append(lead, list);
}

function renderSqlInspectorLevel(container, table) {
    const role = document.createElement("p");
    role.textContent = "Database operator role: " + table.sql_role;
    const colTable = document.createElement("table");
    colTable.className = "mdb-columns-table";
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    ["Column", "SQL Type", "Purpose"].forEach((label) => {
        const th = document.createElement("th");
        th.scope = "col";
        th.textContent = label;
        headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    const tbody = document.createElement("tbody");
    (table.columns || []).forEach((col) => {
        const tr = document.createElement("tr");
        const tdName = document.createElement("td");
        tdName.textContent = col.column_name + (col.constraint ? " (" + col.constraint + ")" : "");
        const tdType = document.createElement("td");
        tdType.textContent = col.sql_type;
        const tdNote = document.createElement("td");
        tdNote.textContent = col.comment;
        tr.append(tdName, tdType, tdNote);
        tbody.appendChild(tr);
    });
    colTable.append(thead, tbody);
    container.append(role, colTable);
}

function renderDdlInspectorLevel(container, table) {
    const lines = [
        "-- Formal memory area: " + table.formal_memory_area,
        "-- Precision: " + table.quantization_summary,
        "CREATE TABLE " + table.table_name + " ("
    ];
    (table.columns || []).forEach((col, index, arr) => {
        const constraint = col.constraint ? " " + col.constraint : "";
        const comma = index + 1 < arr.length ? "," : "";
        lines.push("    " + col.column_name + " " + col.sql_type + constraint + comma + " -- " + col.comment);
    });
    lines.push(")" + (table.partitioning_note ? " " + table.partitioning_note : "") + ";");
    const pre = document.createElement("pre");
    pre.className = "mdb-ddl-pre";
    pre.textContent = lines.join("\n");
    container.appendChild(pre);
}

function appendFactRow(dl, term, value) {
    const row = document.createElement("div");
    row.className = "overview-memory-limit-row";
    const dt = document.createElement("dt");
    dt.textContent = term;
    const dd = document.createElement("dd");
    dd.textContent = value;
    row.append(dt, dd);
    dl.appendChild(row);
}

function wireModelDatabaseQueryForm() {
    const form = document.getElementById("mdb-query-form");
    const input = document.getElementById("mdb-query-input");
    document.querySelectorAll("[data-mdb-starter]").forEach((btn) => {
        btn.addEventListener("click", () => {
            if (input) {
                input.value = btn.dataset.mdbStarter;
                input.focus();
            }
        });
    });
    if (!form) return;
    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        await runModelDatabaseQuery();
    });
}

async function runModelDatabaseQuery() {
    const input = document.getElementById("mdb-query-input");
    const usePack = document.getElementById("mdb-query-use-pack");
    const submitBtn = document.getElementById("mdb-query-submit");
    const statusEl = document.getElementById("mdb-query-status");
    const prompt = input ? input.value.trim() : "";
    if (!prompt) {
        if (input) {
            input.setAttribute("aria-invalid", "true");
            input.focus();
        }
        if (statusEl) statusEl.textContent = "Enter a question first.";
        return;
    }
    if (input) input.removeAttribute("aria-invalid");
    if (submitBtn) submitBtn.disabled = true;
    if (statusEl) statusEl.textContent = "Running X-Ray query against the local worker…";
    try {
        const response = await fetch(MDB_QUERY_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                model: mdbState.selectedModelId,
                prompt,
                use_knowledge_pack: usePack ? Boolean(usePack.checked) : true
            })
        });
        const payload = await response.json();
        if (!response.ok) {
            const msg = (payload && payload.error && payload.error.message) || "Could not run the query.";
            if (statusEl) statusEl.textContent = msg;
            return;
        }
        if (statusEl) statusEl.textContent = "";
        renderModelDatabaseQueryResult(payload);
    } catch (_err) {
        if (statusEl) statusEl.textContent = "Could not reach the local server.";
    } finally {
        if (submitBtn) submitBtn.disabled = false;
    }
}

function renderModelDatabaseQueryResult(result) {
    const wrap = document.getElementById("mdb-query-result");
    if (wrap) wrap.hidden = false;
    const banner = document.getElementById("mdb-provenance-banner");
    const provKind = (result.provenance && result.provenance.kind) || "confident_base_knowledge";
    if (banner) banner.dataset.kind = provKind;

    const badgeLabels = {
        knowledge_pack_active: "Answered with Knowledge Pack",
        confident_base_knowledge: "Model Base Knowledge",
        uncertain_low_confidence: "Uncertain / Unknown Fact"
    };
    setMdbText("mdb-provenance-badge", badgeLabels[provKind] || "Model Reply");
    setMdbText("mdb-provenance-summary", (result.provenance && result.provenance.summary) || "");
    const restored = result.astro_ssd_prompt_cache_restored_tokens || 0;
    setMdbText(
        "mdb-query-tokens",
        result.prompt_tokens + " prompt tokens · " + result.generated_tokens + " reply tokens"
        + (restored > 0 ? " · " + restored + " tokens restored from SSD snapshot" : "")
    );
    setMdbText("mdb-query-answer", result.answer || "(Empty reply)");
    const teachBtn = document.getElementById("mdb-teach-shortcut");
    if (teachBtn) {
        teachBtn.hidden = provKind !== "uncertain_low_confidence";
        teachBtn.onclick = () => selectModelDatabaseSubtab("pack");
    }
    document.querySelectorAll("[data-mdb-stage]").forEach((step) => {
        const stage = step.dataset.mdbStage;
        const active = stage !== "pack" || Boolean(result.knowledge_pack_applied);
        step.dataset.active = active ? "true" : "false";
    });
}

function setMdbText(elementId, value) {
    const el = typeof document.getElementById === "function" ? document.getElementById(elementId) : null;
    if (el) el.textContent = value;
}
