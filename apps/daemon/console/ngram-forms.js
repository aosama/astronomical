// Post-interaction form validation, Safari-safe native <dialog> wiring,
// Teach-form preview synchronization, and control event bindings for N-Gram Studio.

function updateTeachSqlPreview() {
    const preview = document.getElementById("ngram-teach-sql-preview");
    if (!preview) return;
    const sql = buildGuidedInsertSql(
        document.getElementById("ngram-fact-shape")?.value || "phrase_fact",
        document.getElementById("ngram-entity-input")?.value,
        document.getElementById("ngram-relation-input")?.value,
        document.getElementById("ngram-value-input")?.value
    );
    preview.textContent = sql || "Fill in the fields above to preview the INSERT statement.";
}

function syncTeachShapeFields() {
    const shape = document.getElementById("ngram-fact-shape")?.value || "phrase_fact";
    const isTriple = shape === "triple";
    const relationWrap = document.getElementById("ngram-relation-wrap");
    const relationInput = document.getElementById("ngram-relation-input");
    const entityLabel = document.getElementById("ngram-entity-label");
    const valueLabel = document.getElementById("ngram-value-label");
    if (relationWrap) relationWrap.hidden = !isTriple;
    if (relationInput) relationInput.required = isTriple;
    if (entityLabel) entityLabel.textContent = isTriple ? "Topic / name" : "Topic name";
    if (valueLabel) valueLabel.textContent = isTriple ? "Answer" : "Fact to remember";
    updateTeachSqlPreview();
}

function validateStudioForm(formElement) {
    let firstInvalid = null;
    for (const field of formElement.querySelectorAll("input, textarea, select")) {
        if (field.closest("[hidden]")) continue;
        const isValid = field.checkValidity();
        field.classList.toggle("user-invalid-fallback", !isValid);
        field.setAttribute("aria-invalid", isValid ? "false" : "true");
        const errorId = field.dataset.error;
        if (errorId) {
            const ids = (field.getAttribute("aria-describedby") || "")
                .split(/\s+/)
                .filter((id) => id && id !== errorId);
            if (!isValid) ids.push(errorId);
            if (ids.length > 0) field.setAttribute("aria-describedby", ids.join(" "));
            else field.removeAttribute("aria-describedby");
        }
        if (!isValid && !firstInvalid) firstInvalid = field;
    }
    if (firstInvalid) {
        firstInvalid.focus();
        return false;
    }
    return true;
}

function wireStudioDialogs() {
    const deleteDialog = document.getElementById("ngram-delete-dialog");
    if (deleteDialog) {
        // Explicit click handlers prevent Safari <form method="dialog"> submitter.value quirks.
        document.getElementById("ngram-delete-cancel")?.addEventListener("click", (event) => {
            event.preventDefault();
            deleteDialog.close("cancel");
        });
        document.getElementById("ngram-delete-confirm")?.addEventListener("click", (event) => {
            event.preventDefault();
            deleteDialog.close("confirm");
        });
        deleteDialog.addEventListener("close", () => {
            const chosenAction = deleteDialog.returnValue;
            deleteDialog.returnValue = "";
            const factToDelete = pendingDeleteFact;
            pendingDeleteFact = null;
            if (chosenAction === "confirm" && factToDelete) {
                void deleteFactWithLiveProgress(factToDelete);
            }
        });
    }
    for (const dialog of document.querySelectorAll("dialog.studio-dialog")) {
        if (dialog !== deleteDialog) {
            dialog.addEventListener("close", () => { dialog.returnValue = ""; });
        }
        if (typeof HTMLDialogElement !== "undefined" && !("closedBy" in HTMLDialogElement.prototype)) {
            const isOutside = (event) => {
                const rect = dialog.getBoundingClientRect();
                return event.clientX < rect.left || event.clientX > rect.right
                    || event.clientY < rect.top || event.clientY > rect.bottom;
            };
            let pressedOutside = false;
            dialog.addEventListener("pointerdown", (event) => {
                pressedOutside = event.target === dialog && isOutside(event);
            });
            dialog.addEventListener("pointerup", (event) => {
                if (pressedOutside && event.target === dialog && isOutside(event)) dialog.close();
            });
        }
    }
}

function wireStudioFormsAndControls() {
    wireStudioSidebarAndModelForms();
    wireStudioAuthorForms();
    wireStudioInspectForms();
}

function wireStudioSidebarAndModelForms() {
    document.getElementById("ngram-banner-dismiss")?.addEventListener("click", dismissStudioActivity);
    document.getElementById("ngram-refresh-button")?.addEventListener("click", () => void refreshNgramStudio());
    document.getElementById("ngram-model-select")?.addEventListener("change", (event) => {
        selectActiveModel(event.target.value);
    });
    document.getElementById("ngram-facts-filter")?.addEventListener("input", renderFilteredFactsTable);
    for (const statusTab of document.querySelectorAll("[data-facts-status-filter]")) {
        statusTab.addEventListener("click", () => {
            activeFactsStatusFilter = statusTab.dataset.factsStatusFilter || "all";
            renderFilteredFactsTable();
        });
    }
    document.getElementById("ngram-facts-refine-button")?.addEventListener("click", () => void runPendingRefinements());
    document.getElementById("ngram-refine-button")?.addEventListener("click", () => void runPendingRefinements());

    document.getElementById("ngram-create-model-form")?.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (!validateStudioForm(event.currentTarget)) return;
        const nameInput = document.getElementById("ngram-custom-name-input");
        const customModelId = nameInput?.value?.trim() || "";
        startStudioActivity(
            "Creating custom N-gram model…",
            "Cloning checkpoint via APFS copy-on-write as '" + customModelId + "'…"
        );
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
            await refreshNgramStudio();
            finishStudioActivity(
                "Custom model created",
                "Created '" + created.model_id + "'. You can now teach facts and select it directly in Chat.",
                false
            );
        } catch (error) {
            finishStudioActivity("Could not create custom model", error.message, true);
        }
    });
}

function wireStudioAuthorForms() {
    const shapeSelect = document.getElementById("ngram-fact-shape");
    shapeSelect?.addEventListener("change", syncTeachShapeFields);
    for (const inputId of ["ngram-entity-input", "ngram-relation-input", "ngram-value-input"]) {
        document.getElementById(inputId)?.addEventListener("input", updateTeachSqlPreview);
    }
    syncTeachShapeFields();

    document.getElementById("ngram-teach-form")?.addEventListener("submit", (event) => {
        event.preventDefault();
        if (!validateStudioForm(event.currentTarget)) return;
        const triggerText = document.getElementById("ngram-entity-input")?.value?.trim() || "";
        const sql = buildGuidedInsertSql(
            shapeSelect?.value || "phrase_fact",
            triggerText,
            document.getElementById("ngram-relation-input")?.value,
            document.getElementById("ngram-value-input")?.value
        );
        if (!sql) return;
        void executeNgramSqlStatement(
            sql,
            "teach",
            "Teaching \"" + triggerText + "\"…",
            "Step 1/5 · Loading model onto GPU…",
            { waitForCompletion: true, operationMode: "compile" }
        );
    });

    document.getElementById("ngram-teach-form")?.addEventListener("reset", () => {
        setTimeout(() => {
            syncTeachShapeFields();
            const resultEl = document.getElementById("ngram-teach-result");
            if (resultEl) resultEl.hidden = true;
        });
    });

    for (const chip of document.querySelectorAll("[data-sql-preset]")) {
        chip.addEventListener("click", () => {
            const sqlBox = document.getElementById("ngram-sql-textarea");
            if (sqlBox) {
                sqlBox.value = chip.dataset.sqlPreset || "";
                sqlBox.focus();
            }
        });
    }

    document.getElementById("ngram-sql-form")?.addEventListener("submit", (event) => {
        event.preventDefault();
        if (!validateStudioForm(event.currentTarget)) return;
        const sqlText = document.getElementById("ngram-sql-textarea")?.value || "";
        const isCompile = isCompileSqlStatement(sqlText);
        void executeNgramSqlStatement(
            sqlText,
            "sql",
            isCompile ? "Compiling N-gram SQL mutation…" : "Running SQL statement…",
            isCompile
                ? "Stage 1/5 · Preparing Qwen 4 GPU worker for Layer-1 N-gram compilation…"
                : "Executing SQL against Layer-1 N-gram database…",
            { waitForCompletion: isCompile, operationMode: isCompile ? "compile" : "default" }
        );
    });
}

function wireStudioInspectForms() {
    document.getElementById("ngram-verify-form")?.addEventListener("submit", (event) => {
        event.preventDefault();
        if (!validateStudioForm(event.currentTarget)) return;
        void runNgramQuickVerify();
    });
    document.getElementById("ngram-xray-form")?.addEventListener("submit", (event) => {
        event.preventDefault();
        if (!validateStudioForm(event.currentTarget)) return;
        void runNgramPhraseProbe();
    });
    document.getElementById("ngram-ablate-form")?.addEventListener("submit", (event) => {
        event.preventDefault();
        if (!validateStudioForm(event.currentTarget)) return;
        void runNgramCausalAblation();
    });
    document.getElementById("ngram-row-lookup-form")?.addEventListener("submit", (event) => {
        event.preventDefault();
        if (!validateStudioForm(event.currentTarget)) return;
        const rawId = Number(document.getElementById("ngram-row-id-input")?.value);
        if (Number.isInteger(rawId) && rawId >= 0) {
            void openNgramRowInspector(rawId);
        }
    });

    const allShardsBtn = document.getElementById("ngram-shards-filter-all");
    const modShardsBtn = document.getElementById("ngram-shards-filter-modified");
    const applyShardFilter = (modifiedOnly) => {
        showModifiedShardsOnly = modifiedOnly;
        allShardsBtn?.setAttribute("aria-pressed", String(!modifiedOnly));
        modShardsBtn?.setAttribute("aria-pressed", String(modifiedOnly));
        if (cachedShardsPayload) {
            renderShardAtlasDom(
                document.getElementById("ngram-shard-summary"),
                document.getElementById("ngram-shards-grid"),
                cachedShardsPayload,
                showModifiedShardsOnly,
                openNgramRowInspector
            );
        }
    };
    allShardsBtn?.addEventListener("click", () => applyShardFilter(false));
    modShardsBtn?.addEventListener("click", () => applyShardFilter(true));
}
