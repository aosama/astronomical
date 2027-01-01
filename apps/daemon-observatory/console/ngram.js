// Astronomical N-Gram Studio standalone multi-page console controller.
// Routes /ngram and /ngram/{models,facts,teach,sql,verify,xray,ablate,shards},
// manages active model/facts/shards state, and dispatches SQL and GPU inspect
// operations backed by ngram-activity.js and ngram-forms.js.

const NGRAM_STATUS_URL = "/v1/status";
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

const STUDIO_CHAT_LINKS = new Map([
    ["development", "astronomical-dev://chat"],
    ["stable", "astronomical://chat"]
]);

let activeNgramModelId = "";
let activeNgramModelIsCustom = false;
let activeStudioPage = "models";
let cachedModels = [];
let cachedMappedFacts = [];
let activeFactsStatusFilter = "all";
let lastRenderedFactsSignature = "";
const expandedFactAnswerIds = new Set();
let cachedShardsPayload = null;
let showModifiedShardsOnly = false;
let pendingDeleteFact = null;

function buildNgramQuerySuffix() {
    return activeNgramModelId ? ("?model=" + encodeURIComponent(activeNgramModelId)) : "";
}

function activateStudioPage(requestedPage, shouldPushHistory) {
    const previousPage = activeStudioPage;
    const pageName = NGRAM_STUDIO_PAGES.includes(requestedPage)
        ? requestedPage
        : NGRAM_STUDIO_DEFAULT_PAGE;
    activeStudioPage = pageName;
    for (const section of document.querySelectorAll("[data-ngram-page]")) {
        section.hidden = section.dataset.ngramPage !== pageName;
    }
    for (const navLink of document.querySelectorAll(".studio-nav-link[data-ngram-route]")) {
        if (navLink.dataset.ngramRoute === pageName) {
            navLink.setAttribute("aria-current", "page");
        } else {
            navLink.removeAttribute("aria-current");
        }
    }
    const targetPath = buildNgramStudioPath(pageName);
    if (shouldPushHistory && window.location.pathname !== targetPath) {
        history.pushState({ page: pageName }, "", targetPath);
    }
    if (shouldPushHistory && previousPage !== pageName) {
        window.scrollTo({ top: 0, behavior: "instant" });
    }
}

function wireStudioNavigation() {
    document.addEventListener("click", (event) => {
        if (event.defaultPrevented || event.button !== 0
            || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
            return;
        }
        const routeLink = event.target?.closest?.("[data-ngram-route]");
        if (!routeLink) return;
        event.preventDefault();
        activateStudioPage(routeLink.dataset.ngramRoute, true);
    });
    window.addEventListener("popstate", () => {
        activateStudioPage(resolveNgramStudioPage(window.location.pathname), false);
    });
    const initialPage = resolveNgramStudioPage(window.location.pathname);
    activateStudioPage(initialPage, false);
    if (window.location.pathname === "/ngram" || window.location.pathname === "/ngram/") {
        history.replaceState({ page: initialPage }, "", buildNgramStudioPath(initialPage));
    }
}

function syncStudioChannelIdentity(statusDocument) {
    const app = statusDocument?.application;
    if (!app) return;
    const channelName = app.channel_display_name || app.channel || "Development";
    const channelEl = document.getElementById("studio-channel");
    if (channelEl) channelEl.textContent = channelName;
    document.body.dataset.applicationChannel = app.channel || "unknown";
    const chatLink = document.getElementById("studio-open-chat");
    const targetHref = STUDIO_CHAT_LINKS.get(app.channel);
    if (chatLink) {
        if (targetHref) chatLink.setAttribute("href", targetHref);
        else chatLink.removeAttribute("href");
    }
}

async function loadStudioChannelStatus() {
    try {
        const statusDocument = await fetchNgramJson(NGRAM_STATUS_URL);
        syncStudioChannelIdentity(statusDocument);
    } catch {
        // Leave default channel label when status is momentarily unavailable.
    }
}

function syncNgramMutationControls(overviewPayload) {
    activeNgramModelIsCustom = overviewPayload?.is_custom_ngram_model === true;
    const cloneBadge = document.getElementById("ngram-clone-badge");
    if (cloneBadge) {
        cloneBadge.textContent = activeNgramModelIsCustom ? "Custom Model" : "Original (Read-Only)";
        cloneBadge.dataset.tone = activeNgramModelIsCustom ? "active" : "neutral";
    }
    const caption = document.getElementById("ngram-model-caption");
    if (caption && overviewPayload) {
        caption.textContent = (overviewPayload.active_fact_count || 0) + " facts · "
            + (overviewPayload.modified_row_count || 0) + " edited rows · "
            + (overviewPayload.shard_count || 128) + " files";
    }
    const navCount = document.getElementById("ngram-nav-fact-count");
    if (navCount && overviewPayload) {
        const factCount = Number(overviewPayload.active_fact_count) || 0;
        navCount.textContent = String(factCount);
        navCount.hidden = factCount === 0;
    }
    const nameInput = document.getElementById("ngram-custom-name-input");
    if (nameInput && !nameInput.value.trim()) {
        nameInput.value = suggestCustomNgramModelName(overviewPayload?.model_id);
    }
    const readonlyNotice = document.getElementById("ngram-teach-readonly-notice");
    if (readonlyNotice) readonlyNotice.hidden = activeNgramModelIsCustom;
    setStudioBusyControls(studioActivity.isRunning);
}

function syncPendingRefinementButton(hasRefiningFacts) {
    const factsRefineBtn = document.getElementById("ngram-facts-refine-button");
    if (factsRefineBtn) factsRefineBtn.hidden = !hasRefiningFacts;
}

function updateFactsFilterTabLabels(mappedRows) {
    const counts = summarizeFactCounts(mappedRows);
    const allTab = document.getElementById("ngram-facts-tab-all");
    const readyTab = document.getElementById("ngram-facts-tab-ready");
    const needsPolishTab = document.getElementById("ngram-facts-tab-needs-polish");
    const overwrittenTab = document.getElementById("ngram-facts-tab-overwritten");
    if (allTab) allTab.textContent = "All (" + counts.total + ")";
    if (readyTab) readyTab.textContent = "Ready (" + counts.readyCount + ")";
    if (needsPolishTab) needsPolishTab.textContent = "Needs Polish (" + counts.needsPolishCount + ")";
    if (overwrittenTab) overwrittenTab.textContent = "Overwritten (" + counts.overwrittenCount + ")";
    for (const button of document.querySelectorAll("[data-facts-status-filter]")) {
        button.setAttribute("aria-pressed", String(button.dataset.factsStatusFilter === activeFactsStatusFilter));
    }
}

function renderFilteredFactsTable(forceRerender) {
    updateFactsFilterTabLabels(cachedMappedFacts);
    const filterValue = document.getElementById("ngram-facts-filter")?.value || "";
    const visibleRows = filterVerifiedFactRows(cachedMappedFacts, filterValue, activeFactsStatusFilter);
    const hasRefining = cachedMappedFacts.some((rowModel) => rowModel.isRefining === true);
    syncPendingRefinementButton(hasRefining);

    const nextSignature = buildFactsRenderSignature(
        cachedMappedFacts,
        visibleRows,
        activeFactsStatusFilter,
        filterValue
    );
    if (!forceRerender && nextSignature === lastRenderedFactsSignature) {
        return;
    }
    lastRenderedFactsSignature = nextSignature;
    renderNgramFactsCardsDom(
        document.getElementById("ngram-facts-list"),
        document.getElementById("ngram-facts-empty"),
        document.getElementById("ngram-facts-workspace"),
        document.getElementById("ngram-facts-no-matches"),
        document.getElementById("ngram-facts-summary"),
        cachedMappedFacts,
        visibleRows,
        {
            expandedFactIds: expandedFactAnswerIds,
            onToggleAnswers: (factId, isOpen) => {
                if (isOpen) expandedFactAnswerIds.add(factId);
                else expandedFactAnswerIds.delete(factId);
            },
            onDetails: (rowModel) => openFactDetailsModal(rowModel),
            onPolishFact: (rowModel) => void runSingleFactRefinement(rowModel),
            onRepairFact: (rowModel) => void repairOverwrittenFact(rowModel),
            onVerify: openVerifyPageForQuestion,
            onExplore: openXrayPageForQuestion,
            onAblate: openAblatePageForQuestion,
            onDelete: (rowModel) => requestDeleteFactConfirmation(rowModel)
        }
    );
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
    cachedMappedFacts = mapVerifiedFactRows(factsPayload);
    renderFilteredFactsTable();
}

async function refreshNgramShards() {
    if (!activeNgramModelId) return;
    cachedShardsPayload = await fetchNgramJson(NGRAM_SHARDS_URL + buildNgramQuerySuffix());
    renderShardAtlasDom(
        document.getElementById("ngram-shard-summary"),
        document.getElementById("ngram-shards-grid"),
        cachedShardsPayload,
        showModifiedShardsOnly,
        openNgramRowInspector
    );
}

function selectActiveModel(modelId) {
    activeNgramModelId = modelId;
    lastRenderedFactsSignature = "";
    expandedFactAnswerIds.clear();
    const select = document.getElementById("ngram-model-select");
    if (select) select.value = modelId;
    const nameInput = document.getElementById("ngram-custom-name-input");
    if (nameInput) nameInput.value = suggestCustomNgramModelName(modelId);
    renderNgramModelsListDom(
        document.getElementById("ngram-models-list"),
        cachedModels,
        activeNgramModelId,
        selectActiveModel
    );
    void Promise.all([refreshNgramFactsAndOverview(), refreshNgramShards()]);
}

async function refreshNgramStudio() {
    const emptyState = document.getElementById("ngram-empty-state");
    const workspace = document.getElementById("ngram-workspace");
    const select = document.getElementById("ngram-model-select");
    if (!emptyState || !workspace || !select) return;
    try {
        const modelsPayload = await fetchNgramJson(NGRAM_MODELS_URL);
        cachedModels = Array.isArray(modelsPayload.models) ? modelsPayload.models : [];
        if (cachedModels.length === 0) {
            activeNgramModelId = "";
            emptyState.hidden = false;
            workspace.hidden = true;
            syncPendingRefinementButton(false);
            return;
        }
        emptyState.hidden = true;
        workspace.hidden = false;
        if (!cachedModels.some((slot) => slot.model_id === activeNgramModelId)) {
            const firstCustom = cachedModels.find((slot) => slot.is_custom_ngram_model);
            activeNgramModelId = firstCustom ? firstCustom.model_id : cachedModels[0].model_id;
        }
        const options = cachedModels.map((slot) => {
            const option = document.createElement("option");
            option.value = slot.model_id;
            option.textContent = formatNgramModelOptionLabel(slot);
            option.selected = slot.model_id === activeNgramModelId;
            return option;
        });
        select.replaceChildren(...options);
        renderNgramModelsListDom(
            document.getElementById("ngram-models-list"),
            cachedModels,
            activeNgramModelId,
            selectActiveModel
        );
        await Promise.all([refreshNgramFactsAndOverview(), refreshNgramShards()]);
    } catch (error) {
        finishStudioActivity("Could not load N-Gram Studio", error.message, true);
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
        finishStudioActivity("Row inspection failed", error.message, true);
    }
}

function openFactDetailsModal(rowModel) {
    const dialog = document.getElementById("ngram-fact-dialog");
    if (!dialog) return;
    renderFactDetailDialogDom(
        document.getElementById("ngram-fact-dialog-body"),
        document.getElementById("ngram-fact-dialog-title"),
        rowModel,
        (rowId) => {
            dialog.close();
            void openNgramRowInspector(rowId);
        }
    );
    if (!dialog.open && typeof dialog.showModal === "function") {
        dialog.showModal();
    }
}

function requestDeleteFactConfirmation(rowModel) {
    if (studioActivity.isRunning) {
        finishStudioActivity("Operation already in progress", "Wait for the running operation to finish before deleting another fact.", true);
        return;
    }
    const dialog = document.getElementById("ngram-delete-dialog");
    const copy = document.getElementById("ngram-delete-dialog-copy");
    if (!dialog || !copy) return;
    pendingDeleteFact = rowModel;
    copy.textContent = "Remove fact " + rowModel.idLabel + " (\"" + rowModel.triggerText
        + "\") and restore the model's original untouched memory rows?";
    if (!dialog.open && typeof dialog.showModal === "function") {
        dialog.showModal();
    }
}

async function deleteFactWithLiveProgress(factRowModel) {
    const cardElement = document.querySelector('article[data-fact-id="' + factRowModel.id + '"]');
    if (cardElement) cardElement.dataset.deleting = "true";
    const title = "Deleting fact " + factRowModel.idLabel + " (\"" + factRowModel.triggerText + "\")…";
    const outcome = await executeNgramSqlStatement(
        "DELETE FROM facts WHERE id = " + factRowModel.id + ";",
        null,
        title,
        "Restoring the model's original untouched memory rows…"
    );
    if (!outcome && cardElement) {
        delete cardElement.dataset.deleting;
    }
}

function isCompileSqlStatement(sqlText) {
    return /^\s*(?:INSERT|UPDATE)\b/i.test(String(sqlText ?? ""));
}

function openVerifyPageForQuestion(question) {
    const input = document.getElementById("ngram-ask-input");
    if (input) input.value = question;
    activateStudioPage("verify", true);
    void runNgramQuickVerify();
}

function openXrayPageForQuestion(question) {
    const input = document.getElementById("ngram-explore-input");
    if (input) input.value = question;
    activateStudioPage("xray", true);
    void runNgramPhraseProbe();
}

function openAblatePageForQuestion(question) {
    const input = document.getElementById("ngram-ablate-input");
    if (input) input.value = question;
    activateStudioPage("ablate", true);
    void runNgramCausalAblation();
}

async function executeNgramSqlStatement(sqlStatement, targetResultKind, activityTitle, initialDetail, options) {
    if (!sqlStatement || !sqlStatement.trim()) return null;
    const shouldWait = Boolean(options?.waitForCompletion);
    const operationMode = options?.operationMode || (shouldWait ? "compile" : "default");
    startStudioActivity(
        activityTitle || "Executing N-gram SQL…",
        initialDetail || "Sending SQL statement to local daemon…",
        operationMode
    );
    try {
        const outcome = await fetchNgramStream(
            NGRAM_SQL_URL,
            {
                model: activeNgramModelId || null,
                sql: sqlStatement,
                wait_for_completion: shouldWait
            },
            updateStudioActivityProgress
        );
        if (targetResultKind === "sql") {
            const outputCard = document.getElementById("ngram-sql-output-card");
            if (outputCard) outputCard.hidden = false;
            renderSqlResultDom(document.getElementById("ngram-sql-output"), outcome);
        } else if (targetResultKind === "teach") {
            const teachResultEl = document.getElementById("ngram-teach-result");
            renderTeachResultDom(teachResultEl, outcome, {
                onNavigateToPage: (pageName) => activateStudioPage(pageName, true),
                onVerify: openVerifyPageForQuestion,
                onExplore: openXrayPageForQuestion,
                onAblate: openAblatePageForQuestion,
                onInspectRow: openNgramRowInspector,
                onRefine: () => void runPendingRefinements()
            });
            teachResultEl?.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
        }
        await Promise.all([refreshNgramFactsAndOverview(), refreshNgramShards()]);
        const isRefining = outcome?.compile_status === "refining";
        finishStudioActivity(
            isRefining ? "Compiled — remaining paraphrases need polish" : "Operation completed",
            outcome.status_message || ("Completed " + (outcome.kind || "SQL command") + "."),
            isRefining ? "warn" : "ok"
        );
        return outcome;
    } catch (error) {
        finishStudioActivity("Operation failed", error.message, "danger");
        return null;
    }
}

async function runNgramQuickVerify() {
    const question = document.getElementById("ngram-ask-input")?.value?.trim();
    if (!question) return;
    const enableThinking = Boolean(document.getElementById("ngram-ask-thinking")?.checked);
    startStudioActivity("Testing model recall…", "Loading model and asking with no hidden hints…");
    try {
        const report = await fetchNgramStream(
            NGRAM_ASK_URL,
            { model: activeNgramModelId || null, question, enable_thinking: enableThinking },
            updateStudioActivityProgress
        );
        renderAskReplyDom(document.getElementById("ngram-ask-output"), report, openNgramRowInspector);
        finishStudioActivity(
            "Recall test complete",
            "Model answered in " + Math.round(report.total_elapsed_ms || 0) + " ms.",
            false
        );
    } catch (error) {
        finishStudioActivity("Recall test failed", error.message, true);
    }
}

async function runNgramPhraseProbe() {
    const phrase = document.getElementById("ngram-explore-input")?.value?.trim();
    if (!phrase) return;
    startStudioActivity("Inspecting phrase…", "Loading model and checking which memory rows match this phrase…");
    try {
        const report = await fetchNgramStream(
            NGRAM_PROBE_URL,
            { model: activeNgramModelId || null, phrase },
            updateStudioActivityProgress
        );
        renderPhraseProbeDom(document.getElementById("ngram-probe-output"), report, openNgramRowInspector);
        finishStudioActivity(
            "Phrase inspection complete",
            "Inspected " + (report.tokens?.length || 0) + " word pieces across 16 memory channels.",
            false
        );
    } catch (error) {
        finishStudioActivity("Phrase inspection failed", error.message, true);
    }
}

async function runNgramCausalAblation() {
    const question = document.getElementById("ngram-ablate-input")?.value?.trim();
    if (!question) return;
    startStudioActivity(
        "Comparing answers with memory on vs. off…",
        "Asking the same question with saved memory active, then with it temporarily muted…"
    );
    try {
        const report = await fetchNgramStream(
            NGRAM_ABLATE_URL,
            { model: activeNgramModelId || null, question },
            updateStudioActivityProgress
        );
        renderAblationReportDom(document.getElementById("ngram-ablate-output"), report);
        finishStudioActivity("Comparison complete", "Compared answers with saved memory on vs. off.", false);
    } catch (error) {
        finishStudioActivity("Comparison failed", error.message, true);
    }
}

async function runPendingRefinements() {
    startStudioActivity(
        "Polishing pending facts…",
        "Polishing remaining question phrasings on GPU…",
        "refine"
    );
    try {
        const refined = await fetchNgramStream(
            NGRAM_REFINE_URL,
            { model: activeNgramModelId || null },
            updateStudioActivityProgress
        );
        await refreshNgramFactsAndOverview();
        const remaining = Number(refined?.remaining_pending_groups || 0);
        const completed = Number(refined?.refined_phrase_groups || 0);
        const summary = remaining > 0
            ? ("Polished " + completed + " topic group(s); " + remaining + " pending group(s) remain — click Polish Pending Facts again to continue.")
            : "Finished polishing pending facts.";
        finishStudioActivity("Pending facts updated", summary, remaining > 0 ? "warn" : false);
    } catch (error) {
        finishStudioActivity("Could not polish pending facts", error.message, true);
    }
}

async function runSingleFactRefinement(rowModel) {
    if (!rowModel || !Number.isInteger(rowModel.id)) return;
    startStudioActivity(
        "Polishing fact " + rowModel.idLabel + " (\"" + rowModel.triggerText + "\")…",
        "Polishing missed question phrasings on GPU…",
        "refine"
    );
    try {
        const refined = await fetchNgramStream(
            NGRAM_REFINE_URL,
            { model: activeNgramModelId || null, fact_id: rowModel.id },
            updateStudioActivityProgress
        );
        await refreshNgramFactsAndOverview();
        const remaining = Number(refined?.remaining_pending_groups || 0);
        finishStudioActivity(
            "Fact #" + rowModel.id + " polish pass complete",
            remaining > 0
                ? (remaining + " pending topic group(s) still need polish.")
                : "All supervised phrasings are now ready.",
            false
        );
    } catch (error) {
        finishStudioActivity("Could not polish fact #" + rowModel.id, error.message, true);
    }
}

async function repairOverwrittenFact(rowModel) {
    if (!rowModel || !Number.isInteger(rowModel.id)) return;
    const sql = "UPDATE facts SET value = '"
        + escapeSqlSingleQuotes(rowModel.valueText)
        + "' WHERE id = " + rowModel.id + ";";
    await executeNgramSqlStatement(
        sql,
        null,
        "Recompiling fact " + rowModel.idLabel + " (\"" + rowModel.triggerText + "\")…",
        "Step 1/5 · Loading model onto GPU to restore overwritten rows…",
        { waitForCompletion: true, operationMode: "compile" }
    );
}

if (typeof document !== "undefined") {
    document.addEventListener("DOMContentLoaded", () => {
        wireStudioNavigation();
        wireStudioDialogs();
        wireStudioFormsAndControls();
        void loadStudioChannelStatus();
        void refreshNgramStudio();
    });
}
