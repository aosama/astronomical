// Astronomical Observatory N-Gram SQL Database controller (#3578).
// Connects Observatory to /v1/ngram/* read and loopback-control endpoints,
// manages accessible tablist & native modal <dialog> fallbacks, and polls
// /v1/ngram/facts automatically while staged EngramEdit refinement is running.

const NGRAM_MODELS_URL = "/v1/ngram/models";
const NGRAM_OVERVIEW_URL = "/v1/ngram/overview";
const NGRAM_FACTS_URL = "/v1/ngram/facts";
const NGRAM_SHARDS_URL = "/v1/ngram/shards";
const NGRAM_ROWS_PREFIX_URL = "/v1/ngram/rows/";
const NGRAM_SQL_URL = "/v1/ngram/sql";
const NGRAM_PROBE_URL = "/v1/ngram/probe";
const NGRAM_ABLATE_URL = "/v1/ngram/ablate";
const NGRAM_ASK_URL = "/v1/ngram/ask";
const NGRAM_REFINE_URL = "/v1/ngram/refine";
const NGRAM_REFINEMENT_POLL_MILLIS = 2500;

let activeNgramModelId = "";
let activeNgramModelIsCustom = false;
let ngramRefinementTimerId = null;

function syncNgramMutationControls(overviewPayload) {
    activeNgramModelIsCustom = overviewPayload?.is_custom_ngram_model === true;
    const cloneBadge = document.getElementById("ngram-clone-badge");
    if (cloneBadge) {
        cloneBadge.textContent = activeNgramModelIsCustom
            ? ("Custom N-Gram · Select '" + overviewPayload.model_id + "' in Chat")
            : "Read-only base model";
        cloneBadge.dataset.tone = activeNgramModelIsCustom ? "active" : "ok";
    }
    const nameInput = document.getElementById("ngram-custom-name-input");
    if (nameInput && !nameInput.value.trim()) {
        nameInput.value = suggestCustomNgramModelName(overviewPayload?.model_id);
    }
    for (const buttonId of ["ngram-insert-button", "ngram-run-sql-button", "ngram-refine-button"]) {
        const button = document.getElementById(buttonId);
        if (button) button.disabled = !activeNgramModelIsCustom;
    }
}

function buildNgramQuerySuffix() {
    if (!activeNgramModelId) return "";
    return "?model=" + encodeURIComponent(activeNgramModelId);
}

function setNgramFeedback(messageText) {
    const feedbackElement = document.getElementById("ngram-feedback");
    if (feedbackElement) {
        feedbackElement.textContent = messageText;
    }
}

function selectNgramToolTab(targetTabId, shouldMoveFocus) {
    const tablist = document.getElementById("ngram-tablist");
    if (!tablist) return;
    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
    const chosenTab = tabs.find((tab) => tab.id === targetTabId) || tabs[0];
    if (!chosenTab) return;
    for (const tab of tabs) {
        const isSelected = tab === chosenTab;
        tab.setAttribute("aria-selected", isSelected ? "true" : "false");
        tab.tabIndex = isSelected ? 0 : -1;
        if (typeof tab.toggleAttribute === "function") {
            tab.toggleAttribute("focusgroupstart", isSelected);
        }
        const panelId = tab.dataset.ngramPanel;
        const panel = panelId ? document.getElementById(panelId) : null;
        if (panel) {
            panel.hidden = !isSelected;
        }
    }
    if (typeof chosenTab.scrollIntoView === "function") {
        chosenTab.scrollIntoView({ block: "nearest", inline: "nearest", container: "nearest" });
    }
    if (shouldMoveFocus && typeof chosenTab.focus === "function") {
        chosenTab.focus();
    }
}

function wireNgramTablist() {
    const tablist = document.getElementById("ngram-tablist");
    if (!tablist) return;
    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
    tabs.forEach((tab, index) => {
        tab.tabIndex = index === 0 ? 0 : -1;
        tab.addEventListener("click", () => selectNgramToolTab(tab.id, false));
    });
    // Roving-tabindex keyboard fallback when native HTML focusgroup is absent (Safari/Firefox).
    if (typeof HTMLElement === "undefined" || !Object.hasOwn(HTMLElement.prototype, "focusGroup")) {
        tablist.addEventListener("keydown", (event) => {
            const currentIndex = tabs.indexOf(document.activeElement);
            if (currentIndex === -1) return;
            let nextIndex = currentIndex;
            if (event.key === "ArrowRight") nextIndex = (currentIndex + 1) % tabs.length;
            else if (event.key === "ArrowLeft") nextIndex = (currentIndex - 1 + tabs.length) % tabs.length;
            else if (event.key === "Home") nextIndex = 0;
            else if (event.key === "End") nextIndex = tabs.length - 1;
            else return;
            event.preventDefault();
            selectNgramToolTab(tabs[nextIndex].id, true);
        });
    }
}

function wireNgramRowDialog() {
    const dialog = document.getElementById("ngram-row-dialog");
    if (!dialog) return;
    dialog.addEventListener("close", () => { dialog.returnValue = ""; });
    // Fallback for browsers without declarative <dialog closedby="any"> support (Safari).
    if (typeof HTMLDialogElement !== "undefined" && !("closedBy" in HTMLDialogElement.prototype)) {
        const isOutsideDialog = (event) => {
            const rect = dialog.getBoundingClientRect();
            return event.clientX < rect.left || event.clientX > rect.right
                || event.clientY < rect.top || event.clientY > rect.bottom;
        };
        let pressedOutside = false;
        dialog.addEventListener("pointerdown", (event) => {
            pressedOutside = event.target === dialog && isOutsideDialog(event);
        });
        dialog.addEventListener("pointerup", (event) => {
            if (pressedOutside && event.target === dialog && isOutsideDialog(event)) {
                dialog.close();
            }
        });
    }
}

async function fetchNgramJson(urlPath, requestOptions) {
    const response = await fetch(urlPath, requestOptions);
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
        throw new Error(payload.error || payload.message || ("HTTP " + response.status));
    }
    return payload;
}

function scheduleNgramRefinementPoll(hasRefiningFacts) {
    if (!hasRefiningFacts) {
        if (ngramRefinementTimerId !== null) {
            clearTimeout(ngramRefinementTimerId);
            ngramRefinementTimerId = null;
        }
        return;
    }
    if (ngramRefinementTimerId !== null) return;
    ngramRefinementTimerId = setTimeout(async () => {
        ngramRefinementTimerId = null;
        await refreshNgramFactsAndOverview();
    }, NGRAM_REFINEMENT_POLL_MILLIS);
}

async function refreshNgramFactsAndOverview() {
    if (!activeNgramModelId) return;
    const suffix = buildNgramQuerySuffix();
    const [overviewPayload, factsPayload] = await Promise.all([
        fetchNgramJson(NGRAM_OVERVIEW_URL + suffix),
        fetchNgramJson(NGRAM_FACTS_URL + suffix)
    ]);
    renderNgramOverviewDom(document.getElementById("ngram-overview-cards"), overviewPayload);
    syncNgramMutationControls(overviewPayload);
    const hasRefining = renderNgramFactsTableDom(
        document.getElementById("ngram-facts-body"),
        document.getElementById("ngram-facts-empty"),
        document.getElementById("ngram-facts-wrapper"),
        factsPayload,
        {
            onExplore: (question) => {
                const input = document.getElementById("ngram-explore-input");
                if (input) input.value = question;
                selectNgramToolTab("ngram-tab-explorer", false);
                void runNgramPhraseProbe();
            },
            onVerify: (question) => {
                const input = document.getElementById("ngram-ask-input");
                if (input) input.value = question;
                selectNgramToolTab("ngram-tab-verify", false);
                void runNgramQuickVerify();
            },
            onDelete: (factId) => {
                void executeNgramSqlStatement("DELETE FROM facts WHERE id = " + factId + ";");
            }
        }
    );
    scheduleNgramRefinementPoll(hasRefining);
}

async function refreshNgramShards() {
    if (!activeNgramModelId) return;
    const shardsPayload = await fetchNgramJson(NGRAM_SHARDS_URL + buildNgramQuerySuffix());
    const grid = document.getElementById("ngram-shards-grid");
    renderShardAtlasDom(document.getElementById("ngram-shard-summary"), grid, shardsPayload);
    if (grid) {
        for (const button of Array.from(grid.querySelectorAll(".ngram-shard-tile"))) {
            button.addEventListener("click", () => {
                void openNgramRowInspector(Number(button.dataset.firstRow) || 0);
            });
        }
    }
}

async function refreshNgramDatabaseView() {
    const emptyState = document.getElementById("ngram-empty-state");
    const workspace = document.getElementById("ngram-workspace");
    const select = document.getElementById("ngram-model-select");
    if (!emptyState || !workspace || !select) return;
    try {
        const modelsPayload = await fetchNgramJson(NGRAM_MODELS_URL);
        const models = Array.isArray(modelsPayload.models) ? modelsPayload.models : [];
        if (models.length === 0) {
            activeNgramModelId = "";
            emptyState.hidden = false;
            workspace.hidden = true;
            scheduleNgramRefinementPoll(false);
            return;
        }
        emptyState.hidden = true;
        workspace.hidden = false;
        if (!models.some((slot) => slot.model_id === activeNgramModelId)) {
            activeNgramModelId = models[0].model_id;
        }
        const options = models.map((slot) => {
            const option = document.createElement("option");
            option.value = slot.model_id;
            option.textContent = formatNgramModelOptionLabel(slot);
            option.selected = slot.model_id === activeNgramModelId;
            return option;
        });
        select.replaceChildren(...options);
        await Promise.all([refreshNgramFactsAndOverview(), refreshNgramShards()]);
    } catch (error) {
        setNgramFeedback("Could not load N-gram database state: " + error.message);
    }
}

async function openNgramRowInspector(globalRowId) {
    const dialog = document.getElementById("ngram-row-dialog");
    if (!dialog) return;
    try {
        const rowPayload = await fetchNgramJson(
            NGRAM_ROWS_PREFIX_URL + encodeURIComponent(String(globalRowId)) + buildNgramQuerySuffix()
        );
        renderInspectedRowDialogDom(
            document.getElementById("ngram-row-dialog-body"),
            document.getElementById("ngram-row-dialog-title"),
            rowPayload
        );
        if (!dialog.open && typeof dialog.showModal === "function") {
            dialog.showModal();
        }
    } catch (error) {
        setNgramFeedback("Row lookup failed: " + error.message);
    }
}

async function executeNgramSqlStatement(sqlStatement) {
    if (!sqlStatement || !sqlStatement.trim()) {
        setNgramFeedback("Enter a SQL statement first.");
        return;
    }
    setNgramFeedback("Running SQL against Qwen4 Layer-1 N-gram database…");
    try {
        const outcome = await fetchNgramJson(NGRAM_SQL_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model: activeNgramModelId || null, sql: sqlStatement })
        });
        setNgramFeedback(outcome.status_message || ("Completed " + (outcome.kind || "SQL command") + "."));
        await Promise.all([refreshNgramFactsAndOverview(), refreshNgramShards()]);
    } catch (error) {
        setNgramFeedback("SQL failed: " + error.message);
    }
}

async function runNgramPhraseProbe() {
    const phrase = document.getElementById("ngram-explore-input")?.value?.trim();
    if (!phrase) { setNgramFeedback("Enter a phrase or question to X-ray."); return; }
    setNgramFeedback("Running 360° Layer-1 N-gram X-ray…");
    try {
        const report = await fetchNgramJson(NGRAM_PROBE_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model: activeNgramModelId || null, phrase })
        });
        renderPhraseProbeDom(document.getElementById("ngram-probe-output"), report, openNgramRowInspector);
        setNgramFeedback("Phrase X-ray complete for " + (report.tokens?.length || 0) + " tokens.");
    } catch (error) {
        setNgramFeedback("Phrase X-ray failed: " + error.message);
    }
}

async function runNgramCausalAblation() {
    const question = document.getElementById("ngram-explore-input")?.value?.trim();
    if (!question) { setNgramFeedback("Enter a question for causal ablation."); return; }
    setNgramFeedback("Comparing normal vs. Layer-1 N-gram-zeroed replies…");
    try {
        const report = await fetchNgramJson(NGRAM_ABLATE_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model: activeNgramModelId || null, question })
        });
        renderAblationReportDom(document.getElementById("ngram-ablate-output"), report);
        setNgramFeedback("Causal N-gram ablation complete.");
    } catch (error) {
        setNgramFeedback("Causal ablation failed: " + error.message);
    }
}

async function runNgramQuickVerify() {
    const question = document.getElementById("ngram-ask-input")?.value?.trim();
    if (!question) { setNgramFeedback("Enter a verification question first."); return; }
    setNgramFeedback("Generating zero-hint verification reply…");
    try {
        const report = await fetchNgramJson(NGRAM_ASK_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model: activeNgramModelId || null, question })
        });
        renderAskReplyDom(document.getElementById("ngram-ask-output"), report, openNgramRowInspector);
        setNgramFeedback("Zero-hint verification finished in " + Math.round(report.total_elapsed_ms || 0) + " ms.");
    } catch (error) {
        setNgramFeedback("Verification failed: " + error.message);
    }
}

async function createCustomNgramModelFromUi() {
    const nameInput = document.getElementById("ngram-custom-name-input");
    const customModelId = nameInput?.value?.trim() || "";
    if (!customModelId) {
        setNgramFeedback("Enter a distinct name for your customized N-gram model first.");
        return;
    }
    setNgramFeedback("Creating APFS copy-on-write custom N-gram model '" + customModelId + "'…");
    try {
        const created = await fetchNgramJson(NGRAM_MODELS_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                base_model: activeNgramModelId || null,
                custom_model_id: customModelId
            })
        });
        activeNgramModelId = created.model_id;
        if (nameInput) nameInput.value = suggestCustomNgramModelName(created.model_id);
        await refreshNgramDatabaseView();
        if (typeof pollModels === "function") void pollModels();
        setNgramFeedback(
            "Created custom model '" + created.model_id
                + "'. You can now compile facts below and select '" + created.model_id + "' directly in Chat."
        );
    } catch (error) {
        setNgramFeedback("Could not create custom model: " + error.message);
    }
}

function wireNgramActionControls() {
    document.getElementById("ngram-create-model-button")?.addEventListener("click", () => {
        void createCustomNgramModelFromUi();
    });
    const shapeSelect = document.getElementById("ngram-fact-shape");
    const relationWrap = document.getElementById("ngram-relation-wrap");
    if (shapeSelect && relationWrap) {
        shapeSelect.addEventListener("change", () => {
            relationWrap.hidden = shapeSelect.value === "phrase_fact";
        });
    }
    document.getElementById("ngram-model-select")?.addEventListener("change", (event) => {
        activeNgramModelId = event.target.value;
        const nameInput = document.getElementById("ngram-custom-name-input");
        if (nameInput) nameInput.value = suggestCustomNgramModelName(activeNgramModelId);
        void Promise.all([refreshNgramFactsAndOverview(), refreshNgramShards()]);
    });
    document.getElementById("ngram-refresh-button")?.addEventListener("click", () => {
        void refreshNgramDatabaseView();
    });
    document.getElementById("ngram-insert-button")?.addEventListener("click", () => {
        const sql = buildGuidedInsertSql(
            shapeSelect?.value || "triple",
            document.getElementById("ngram-entity-input")?.value,
            document.getElementById("ngram-relation-input")?.value,
            document.getElementById("ngram-value-input")?.value
        );
        if (!sql) { setNgramFeedback("Fill in every required fact field before compiling."); return; }
        const sqlBox = document.getElementById("ngram-sql-textarea");
        if (sqlBox) sqlBox.value = sql;
        void executeNgramSqlStatement(sql);
    });
    document.getElementById("ngram-run-sql-button")?.addEventListener("click", () => {
        void executeNgramSqlStatement(document.getElementById("ngram-sql-textarea")?.value || "");
    });
    document.getElementById("ngram-refine-button")?.addEventListener("click", async () => {
        setNgramFeedback("Continuing staged paraphrase refinements…");
        try {
            await fetchNgramJson(NGRAM_REFINE_URL, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ model: activeNgramModelId || null })
            });
            await refreshNgramFactsAndOverview();
            setNgramFeedback("Paraphrase refinement pass completed.");
        } catch (error) {
            setNgramFeedback("Refinement failed: " + error.message);
        }
    });
    document.getElementById("ngram-probe-button")?.addEventListener("click", () => void runNgramPhraseProbe());
    document.getElementById("ngram-ablate-button")?.addEventListener("click", () => void runNgramCausalAblation());
    document.getElementById("ngram-ask-button")?.addEventListener("click", () => void runNgramQuickVerify());
    document.getElementById("ngram-inspect-row-button")?.addEventListener("click", () => {
        const rawId = Number(document.getElementById("ngram-row-id-input")?.value);
        if (!Number.isInteger(rawId) || rawId < 0) {
            setNgramFeedback("Enter a non-negative global row ID.");
            return;
        }
        void openNgramRowInspector(rawId);
    });
}

function wireNgramDatabaseView() {
    wireNgramTablist();
    wireNgramRowDialog();
    wireNgramActionControls();
}
