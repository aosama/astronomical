// Observatory Guided Knowledge Composer, Paste-to-Extract, Conflict Dialog,
// 4-Check Verification Scorecard, and One-Click Chat Attachment (#3521).
// All DOM updates strictly use createElement and textContent; never innerHTML.

const MDB_PACK_URL = "/v1/model-database/pack";
const MDB_PACK_ENTRIES_URL = "/v1/model-database/pack/entries";
const MDB_PACK_ATTACH_URL = "/v1/model-database/pack/attachment";
const MDB_VERIFY_URL = "/v1/model-database/verify";

const MDB_KIND_CONFIG = {
    single_fact: {
        badge: "Single Fact (1:1)",
        subjectLabel: "Subject",
        subjectPlaceholder: "e.g. The king of Zotopia",
        relationLabel: "Relation",
        relationPlaceholder: "e.g. is",
        valueLabel: "Fact value",
        valuePlaceholder: "e.g. Rakoon",
        previewPrefix: "Stores one authoritative 1:1 fact: "
    },
    fact_collection: {
        badge: "Fact Collection (1:N)",
        subjectLabel: "Collection owner / subject",
        subjectPlaceholder: "e.g. Alden",
        relationLabel: "Collection relation",
        relationPlaceholder: "e.g. is the father of",
        valueLabel: "Item to add (keeps existing items)",
        valuePlaceholder: "e.g. Bram",
        previewPrefix: "Adds to 1:N collection without overwriting siblings: "
    },
    rule: {
        badge: "Rule / Policy (IF -> THEN)",
        subjectLabel: "When / Condition (IF)",
        subjectPlaceholder: "e.g. Every citizen of Zotopia",
        relationLabel: "Implies / Must",
        relationPlaceholder: "e.g. speaks the language",
        valueLabel: "Outcome (THEN)",
        valuePlaceholder: "e.g. Zotlish",
        previewPrefix: "Adds deductive reasoning rule: RULE: "
    },
    retraction: {
        badge: "Forget / Retract",
        subjectLabel: "Topic to retract",
        subjectPlaceholder: "e.g. Project Falcon launch code",
        relationLabel: "Relation",
        relationPlaceholder: "e.g. is",
        valueLabel: "Outdated value to suppress",
        valuePlaceholder: "e.g. 8841-ALPHA",
        previewPrefix: "Suppresses outdated answer and abstains cleanly on: "
    }
};

let mdbPackState = {
    packView: null,
    selectedKind: "single_fact",
    pendingConflictPayload: null,
    extractedBatch: [],
    wired: false
};

function wireModelDatabaseComposer() {
    if (mdbPackState.wired) return;
    const form = document.getElementById("mdb-composer-form");
    if (!form) return;
    mdbPackState.wired = true;

    document.querySelectorAll("input[name='mdb_entry_kind']").forEach((radio) => {
        radio.addEventListener("change", () => {
            if (radio.checked) {
                mdbPackState.selectedKind = radio.value;
                syncComposerFieldLabels();
                updateComposerLivePreview();
            }
        });
    });

    ["mdb-entry-subject", "mdb-entry-relation", "mdb-entry-value"].forEach((fieldId) => {
        const input = document.getElementById(fieldId);
        if (!input) return;
        input.addEventListener("input", () => {
            input.removeAttribute("aria-invalid");
            updateComposerLivePreview();
        });
    });

    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        await submitComposerEntry("abort");
    });

    wireConflictConfirmationDialog();
    wireAttachmentToggleControl();
    wirePasteToExtractControls();
    wireRunVerificationButton();
    syncComposerFieldLabels();
    updateComposerLivePreview();
}

function syncComposerFieldLabels() {
    const cfg = MDB_KIND_CONFIG[mdbPackState.selectedKind] || MDB_KIND_CONFIG.single_fact;
    setMdbText("mdb-label-subject", cfg.subjectLabel);
    setMdbText("mdb-label-relation", cfg.relationLabel);
    setMdbText("mdb-label-value", cfg.valueLabel);
    setPlaceholder("mdb-entry-subject", cfg.subjectPlaceholder);
    setPlaceholder("mdb-entry-relation", cfg.relationPlaceholder);
    setPlaceholder("mdb-entry-value", cfg.valuePlaceholder);
}

function setPlaceholder(elementId, text) {
    const el = document.getElementById(elementId);
    if (el) el.placeholder = text;
}

function buildComposerPreviewText(kind, subject, relation, value) {
    const cfg = MDB_KIND_CONFIG[kind] || MDB_KIND_CONFIG.single_fact;
    const s = (subject || "").trim() || "<subject>";
    const r = (relation || "").trim() || "<relation>";
    const v = (value || "").trim() || "<value>";
    return cfg.previewPrefix + s + " " + r + " " + v + ".";
}

function updateComposerLivePreview() {
    const subject = readInputValue("mdb-entry-subject");
    const relation = readInputValue("mdb-entry-relation");
    const value = readInputValue("mdb-entry-value");
    setMdbText(
        "mdb-composer-preview",
        buildComposerPreviewText(mdbPackState.selectedKind, subject, relation, value)
    );
}

function readInputValue(elementId) {
    const el = document.getElementById(elementId);
    return el ? String(el.value || "") : "";
}

async function refreshModelDatabasePack() {
    const modelId = mdbState.selectedModelId;
    if (!modelId) return;
    try {
        const response = await fetch(MDB_PACK_URL + "?model=" + encodeURIComponent(modelId));
        if (!response.ok) return;
        const packView = await response.json();
        applyLoadedPackView(packView);
    } catch (_err) {
        return;
    }
}

function applyLoadedPackView(packView) {
    mdbPackState.packView = packView;
    const records = (packView && packView.store && packView.store.records) || [];
    const attached = Boolean(packView && packView.attached) && records.length > 0;

    if (mdbState.schemaDoc) {
        mdbState.schemaDoc.pack_summary = {
            entry_count: records.length,
            attached,
            verified_all_passed: packView.last_verified_report ? packView.last_verified_report.all_passed : null
        };
        renderModelDatabaseHeaderBadges(mdbState.schemaDoc);
    }
    renderOverviewActivePackBadge(packView.model_id, records.length, attached);
    renderAttachmentBanner(records.length, attached);
    renderSavedPackEntries(records);
    setMdbText(
        "mdb-overlay-preview",
        packView.compiled_overlay_preview || "No entries in this Knowledge Pack yet."
    );
    if (packView.last_verified_report) {
        renderVerificationScorecard(packView.last_verified_report);
    } else {
        const wrap = document.getElementById("mdb-scorecard-results");
        if (wrap) wrap.replaceChildren();
        setMdbText("mdb-scorecard-summary-pill", "Not verified yet");
    }
}

function renderOverviewActivePackBadge(modelId, entryCount, attached) {
    const homeBadge = document.getElementById("overview-knowledge-pack-pill");
    if (!homeBadge) return;
    const matchesReady = !mdbState.readyModelId || mdbState.readyModelId === modelId;
    if (!matchesReady || entryCount === 0) {
        homeBadge.hidden = true;
        return;
    }
    homeBadge.hidden = false;
    homeBadge.dataset.tone = attached ? "active" : "neutral";
    homeBadge.textContent = attached
        ? "Knowledge Pack active (" + entryCount + (entryCount === 1 ? " entry)" : " entries)")
        : "Knowledge Pack draft (" + entryCount + ")";
}

function renderAttachmentBanner(entryCount, attached) {
    const toggle = document.getElementById("mdb-attach-toggle");
    if (toggle) {
        toggle.checked = attached;
        toggle.disabled = entryCount === 0;
    }
    setMdbText(
        "mdb-attach-caption",
        entryCount === 0
            ? "Add at least one entry below to enable live Chat & Local API attachment."
            : attached
                ? "Active in Chat & Local API — pinned at message index 0 for millisecond SSD snapshot reuse."
                : "Saved as draft — turn on to apply these entries automatically in Chat and Local API requests."
    );
}

async function submitComposerEntry(onConflictPolicy) {
    const subject = readInputValue("mdb-entry-subject").trim();
    const relation = readInputValue("mdb-entry-relation").trim();
    const value = readInputValue("mdb-entry-value").trim();
    if (!validateNonEmptyFields(subject, relation, value)) return;

    const payload = {
        model: mdbState.selectedModelId,
        entry_kind: mdbPackState.selectedKind,
        subject,
        relation,
        value,
        on_conflict: onConflictPolicy
    };
    await postPackEntryWithConflictHandling(payload, true);
}

function validateNonEmptyFields(subject, relation, value) {
    const checks = [
        ["mdb-entry-subject", subject],
        ["mdb-entry-relation", relation],
        ["mdb-entry-value", value]
    ];
    for (const [fieldId, text] of checks) {
        const el = document.getElementById(fieldId);
        if (!text) {
            if (el) {
                el.setAttribute("aria-invalid", "true");
                el.focus();
            }
            setMdbText("mdb-composer-feedback", "Fill in Subject, Relation, and Value before adding an entry.");
            return false;
        }
        if (el) el.removeAttribute("aria-invalid");
    }
    return true;
}

async function postPackEntryWithConflictHandling(payload, clearFormOnSuccess) {
    const submitBtn = document.getElementById("mdb-composer-submit");
    if (submitBtn) submitBtn.disabled = true;
    try {
        const response = await fetch(MDB_PACK_ENTRIES_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
        const body = await response.json();
        if (response.status === 409) {
            openConflictModal(payload, body && body.error);
            return false;
        }
        if (!response.ok) {
            setMdbText("mdb-composer-feedback", (body && body.error && body.error.message) || "Could not save entry.");
            return false;
        }
        applyLoadedPackView(body);
        setMdbText("mdb-composer-feedback", "Saved to Knowledge Pack. Run 4-Check Verification below to validate.");
        if (clearFormOnSuccess) clearComposerInputs();
        return true;
    } catch (_err) {
        setMdbText("mdb-composer-feedback", "Could not reach the local server.");
        return false;
    } finally {
        if (submitBtn) submitBtn.disabled = false;
    }
}

function clearComposerInputs() {
    ["mdb-entry-subject", "mdb-entry-relation", "mdb-entry-value"].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.value = "";
    });
    updateComposerLivePreview();
}

function wireConflictConfirmationDialog() {
    const dialog = document.getElementById("mdb-conflict-dialog");
    if (!dialog) return;
    dialog.addEventListener("close", async () => {
        const choice = dialog.returnValue;
        dialog.returnValue = "";
        const pending = mdbPackState.pendingConflictPayload;
        mdbPackState.pendingConflictPayload = null;
        if (choice === "replace" && pending) {
            pending.on_conflict = "update";
            await postPackEntryWithConflictHandling(pending, true);
        }
    });
}

function openConflictModal(payload, errorBody) {
    mdbPackState.pendingConflictPayload = payload;
    const msg = (errorBody && errorBody.message)
        || ("'" + payload.subject + " " + payload.relation + "' already has a different 1:1 value.");
    setMdbText(
        "mdb-conflict-detail",
        msg + " Replace it with '" + payload.value + "', or keep the existing record?"
    );
    const dialog = document.getElementById("mdb-conflict-dialog");
    if (dialog && typeof dialog.showModal === "function") {
        dialog.showModal();
    }
}

function wireAttachmentToggleControl() {
    const toggle = document.getElementById("mdb-attach-toggle");
    if (!toggle) return;
    toggle.addEventListener("change", async () => {
        await updatePackAttachmentState(Boolean(toggle.checked));
    });
}

async function updatePackAttachmentState(attached) {
    try {
        const response = await fetch(MDB_PACK_ATTACH_URL, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model: mdbState.selectedModelId, attached })
        });
        const body = await response.json();
        if (!response.ok) {
            setMdbText("mdb-composer-feedback", (body && body.error && body.error.message) || "Could not update attachment.");
            await refreshModelDatabasePack();
            return;
        }
        applyLoadedPackView(body);
    } catch (_err) {
        setMdbText("mdb-composer-feedback", "Could not reach the local server.");
    }
}

function parseBulkKnowledgeLines(rawText, fallbackKind) {
    const rows = [];
    const lines = String(rawText || "").split(/\r?\n/);
    for (const rawLine of lines) {
        const trimmed = rawLine.trim();
        if (!trimmed || trimmed.startsWith("#") || trimmed.startsWith("--")) continue;
        let kind = fallbackKind || "single_fact";
        let body = trimmed;
        if (/^rule\s*:/i.test(body)) {
            kind = "rule";
            body = body.replace(/^rule\s*:/i, "").trim();
        } else if (/^(retract|forget)\s*:/i.test(body)) {
            kind = "retraction";
            body = body.replace(/^(retract|forget)\s*:/i, "").trim();
        } else if (/^collection\s*:/i.test(body)) {
            kind = "fact_collection";
            body = body.replace(/^collection\s*:/i, "").trim();
        }
        const pipeParts = body.split("|").map((p) => p.trim()).filter(Boolean);
        if (pipeParts.length >= 3) {
            rows.push({ entry_kind: kind, subject: pipeParts[0], relation: pipeParts[1], value: pipeParts.slice(2).join(" | ") });
            continue;
        }
        const arrowParts = body.split("->").map((p) => p.trim()).filter(Boolean);
        if (arrowParts.length === 3) {
            rows.push({ entry_kind: kind, subject: arrowParts[0], relation: arrowParts[1], value: arrowParts[2] });
        }
    }
    return rows;
}

function wirePasteToExtractControls() {
    const previewBtn = document.getElementById("mdb-bulk-preview-btn");
    const commitBtn = document.getElementById("mdb-bulk-commit-btn");
    if (previewBtn) {
        previewBtn.addEventListener("click", () => {
            const raw = readInputValue("mdb-bulk-textarea");
            mdbPackState.extractedBatch = parseBulkKnowledgeLines(raw, mdbPackState.selectedKind);
            renderBulkPreviewList();
        });
    }
    if (commitBtn) {
        commitBtn.addEventListener("click", async () => {
            await commitBulkExtractedEntries();
        });
    }
}

function renderBulkPreviewList() {
    const list = document.getElementById("mdb-bulk-preview-list");
    const commitBtn = document.getElementById("mdb-bulk-commit-btn");
    if (!list) return;
    list.replaceChildren();
    if (mdbPackState.extractedBatch.length === 0) {
        const li = document.createElement("li");
        li.textContent = "No valid 'Subject | Relation | Value' lines found yet.";
        list.appendChild(li);
        if (commitBtn) commitBtn.hidden = true;
        return;
    }
    mdbPackState.extractedBatch.forEach((item) => {
        const li = document.createElement("li");
        const cfg = MDB_KIND_CONFIG[item.entry_kind] || MDB_KIND_CONFIG.single_fact;
        li.textContent = "[" + cfg.badge + "] " + item.subject + " · " + item.relation + " -> " + item.value;
        list.appendChild(li);
    });
    if (commitBtn) {
        commitBtn.hidden = false;
        commitBtn.textContent = "Add " + mdbPackState.extractedBatch.length + " extracted entries";
    }
}

async function commitBulkExtractedEntries() {
    for (const row of mdbPackState.extractedBatch) {
        await postPackEntryWithConflictHandling({
            model: mdbState.selectedModelId,
            entry_kind: row.entry_kind,
            subject: row.subject,
            relation: row.relation,
            value: row.value,
            on_conflict: "update"
        }, false);
    }
    mdbPackState.extractedBatch = [];
    const textarea = document.getElementById("mdb-bulk-textarea");
    if (textarea) textarea.value = "";
    renderBulkPreviewList();
}

function renderSavedPackEntries(records) {
    const tbody = document.getElementById("mdb-entries-tbody");
    const empty = document.getElementById("mdb-entries-empty");
    const tableWrap = document.getElementById("mdb-entries-table-wrap");
    if (!tbody) return;
    tbody.replaceChildren();
    if (!records || records.length === 0) {
        if (empty) empty.hidden = false;
        if (tableWrap) tableWrap.hidden = true;
        return;
    }
    if (empty) empty.hidden = true;
    if (tableWrap) tableWrap.hidden = false;
    records.forEach((rec) => tbody.appendChild(createSavedEntryRow(rec)));
}

function createSavedEntryRow(record) {
    const tr = document.createElement("tr");
    const kindKey = record.entry_kind || (record.operation && record.operation.kind === "delete" ? "retraction" : "single_fact");
    const cfg = MDB_KIND_CONFIG[kindKey] || MDB_KIND_CONFIG.single_fact;

    const tdId = document.createElement("td");
    tdId.textContent = "#" + record.record_id;
    const tdKind = document.createElement("td");
    const pill = document.createElement("span");
    pill.className = "mdb-pill";
    pill.textContent = cfg.badge;
    tdKind.appendChild(pill);

    const tdStmt = document.createElement("td");
    tdStmt.textContent = record.subject + " " + record.relation + " -> " + record.object_text;

    const tdActions = document.createElement("td");
    tdActions.className = "mdb-row-actions";
    const verifyBtn = document.createElement("button");
    verifyBtn.type = "button";
    verifyBtn.className = "button button-secondary";
    verifyBtn.textContent = "Verify";
    verifyBtn.setAttribute("aria-label", "Verify entry #" + record.record_id);
    verifyBtn.addEventListener("click", () => runLivePackVerification(record.record_id));

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "button button-quiet";
    removeBtn.textContent = "Remove";
    removeBtn.setAttribute("aria-label", "Remove entry #" + record.record_id);
    removeBtn.addEventListener("click", () => deleteSavedPackEntry(record.record_id));

    tdActions.append(verifyBtn, removeBtn);
    tr.append(tdId, tdKind, tdStmt, tdActions);
    return tr;
}

async function deleteSavedPackEntry(recordId) {
    const url = MDB_PACK_ENTRIES_URL + "/" + encodeURIComponent(recordId)
        + "?model=" + encodeURIComponent(mdbState.selectedModelId || "");
    try {
        const response = await fetch(url, { method: "DELETE" });
        const body = await response.json();
        if (response.ok) applyLoadedPackView(body);
    } catch (_err) {
        return;
    }
}

function wireRunVerificationButton() {
    const btn = document.getElementById("mdb-run-verify-btn");
    if (!btn) return;
    btn.addEventListener("click", () => runLivePackVerification(null));
}

async function runLivePackVerification(recordId) {
    const btn = document.getElementById("mdb-run-verify-btn");
    const status = document.getElementById("mdb-verify-status");
    if (btn) btn.disabled = true;
    if (status) status.textContent = "Running 4-Check Verification against the loaded worker…";
    try {
        const payload = { model: mdbState.selectedModelId };
        if (typeof recordId === "number") payload.record_id = recordId;
        const response = await fetch(MDB_VERIFY_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
        const body = await response.json();
        if (!response.ok) {
            if (status) status.textContent = (body && body.error && body.error.message) || "Verification could not run.";
            return;
        }
        if (status) status.textContent = "";
        renderVerificationScorecard(body);
        await refreshModelDatabasePack();
    } catch (_err) {
        if (status) status.textContent = "Could not reach the local server.";
    } finally {
        if (btn) btn.disabled = false;
    }
}

function renderVerificationScorecard(report) {
    const pill = document.getElementById("mdb-scorecard-summary-pill");
    if (pill) {
        pill.textContent = (report.all_passed ? "VERIFIED " : "ATTENTION NEEDED ")
            + "(" + report.passed_checks + "/" + report.total_checks + " checks passed)";
        pill.dataset.tone = report.all_passed ? "ok" : "warn";
    }
    const grid = document.getElementById("mdb-scorecard-results");
    if (!grid) return;
    grid.replaceChildren();
    (report.checks || []).forEach((check) => {
        const card = document.createElement("article");
        card.className = "mdb-check-card";
        card.dataset.passed = check.passed ? "true" : "false";

        const header = document.createElement("div");
        header.className = "mdb-check-header";
        const badge = document.createElement("span");
        badge.className = "mdb-pill";
        badge.dataset.tone = check.passed ? "ok" : "warn";
        badge.textContent = check.passed ? "[PASS]" : "[FAIL]";
        const title = document.createElement("strong");
        title.textContent = (check.case && check.case.title) || "Verification check";
        header.append(badge, title);

        const promptLine = document.createElement("p");
        promptLine.className = "mdb-metric-hint";
        promptLine.textContent = "Prompt: " + ((check.case && check.case.prompt) || "");
        card.append(header, promptLine);

        if (check.baseline_answer) {
            const beforeLine = document.createElement("p");
            beforeLine.className = "mdb-check-before";
            beforeLine.textContent = "Before: " + check.baseline_answer;
            card.appendChild(beforeLine);
        }
        const afterLine = document.createElement("p");
        afterLine.className = "mdb-check-after";
        afterLine.textContent = "After: " + check.patched_answer;

        const detailLine = document.createElement("p");
        detailLine.className = "mdb-metric-hint";
        detailLine.textContent = check.detail;
        card.append(afterLine, detailLine);
        grid.appendChild(card);
    });
}
