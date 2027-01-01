// Pure presentation models and DOM builders for N-Gram Studio's Models, Facts,
// Fact Details, Teach result, and SQL output pages.
// Every text node is set via textContent only; never innerHTML.

const BINARY_GIGABYTE_BYTES = 1073741824;
const NGRAM_STUDIO_DEFAULT_PAGE = "models";
const NGRAM_STUDIO_PAGES = ["models", "facts", "teach", "sql", "verify", "xray", "ablate", "shards"];

function resolveNgramStudioPage(pathnameText) {
    const cleanedPath = String(pathnameText ?? "").replace(/\/+$/, "");
    if (!cleanedPath || cleanedPath === "/ngram" || !cleanedPath.startsWith("/ngram/")) {
        return NGRAM_STUDIO_DEFAULT_PAGE;
    }
    const candidatePage = cleanedPath.slice("/ngram/".length).split("/")[0];
    return NGRAM_STUDIO_PAGES.includes(candidatePage) ? candidatePage : NGRAM_STUDIO_DEFAULT_PAGE;
}

function buildNgramStudioPath(pageName) {
    return "/ngram/" + (NGRAM_STUDIO_PAGES.includes(pageName) ? pageName : NGRAM_STUDIO_DEFAULT_PAGE);
}

function formatNgramGigabytes(byteCount) {
    const safeBytes = Math.max(0, Number(byteCount) || 0);
    return (safeBytes / BINARY_GIGABYTE_BYTES).toFixed(2) + " GB";
}

function escapeSqlSingleQuotes(rawText) {
    return String(rawText ?? "").replaceAll("'", "''");
}

function buildGuidedInsertSql(shapeKey, firstField, secondField, thirdField) {
    if (shapeKey === "phrase_fact") {
        const phrase = String(firstField ?? "").trim();
        const factText = String(thirdField ?? "").trim();
        if (!phrase || !factText) return null;
        return "INSERT INTO facts (phrase, fact_text) VALUES ('"
            + escapeSqlSingleQuotes(phrase) + "', '"
            + escapeSqlSingleQuotes(factText) + "');";
    }
    const entity = String(firstField ?? "").trim();
    const relation = String(secondField ?? "").trim();
    const answerValue = String(thirdField ?? "").trim();
    if (!entity || !relation || !answerValue) return null;
    return "INSERT INTO facts (entity, relation, value) VALUES ('"
        + escapeSqlSingleQuotes(entity) + "', '"
        + escapeSqlSingleQuotes(relation) + "', '"
        + escapeSqlSingleQuotes(answerValue) + "');";
}

function buildFactProbeQuestion(factShape) {
    if (!factShape) return "";
    if (factShape.shape === "triple") {
        return "What is the " + factShape.relation + " of " + factShape.entity + "?";
    }
    return "What do you know about " + (factShape.phrase || "") + "?";
}

function suggestCustomNgramModelName(sourceModelId) {
    const base = String(sourceModelId ?? "").trim() || "Qwen4";
    return base.endsWith("-ngram") ? base + "-2" : base + "-ngram";
}

function formatNgramModelOptionLabel(slotSummary) {
    if (!slotSummary) return "";
    if (slotSummary.is_custom_ngram_model) {
        return slotSummary.model_id + " · Custom (" + (slotSummary.active_fact_count || 0) + " facts)";
    }
    return slotSummary.model_id + " · Original (read-only)";
}

function ngramOverviewCardsModel(overviewDocument) {
    if (!overviewDocument) return [];
    const totalRows = Number(overviewDocument.total_padded_rows) || 0;
    const shardCount = Number(overviewDocument.shard_count) || 0;
    const activeFacts = Number(overviewDocument.active_fact_count) || 0;
    const modifiedRows = Number(overviewDocument.modified_row_count) || 0;
    const isCustom = overviewDocument.is_custom_ngram_model === true;
    return [
        {
            label: "Memory Table Size",
            value: totalRows.toLocaleString() + " rows",
            note: (overviewDocument.head_count || 16) + " lookup channels · "
                + (overviewDocument.row_stride_bytes || 72) + " bytes per row"
        },
        {
            label: "Storage Used",
            value: formatNgramGigabytes(overviewDocument.ssd_ngram_bytes),
            note: shardCount + " memory files on disk"
        },
        {
            label: "Saved Facts",
            value: activeFacts.toLocaleString(),
            note: modifiedRows.toLocaleString() + " edited memory rows tracked"
        },
        {
            label: "Model Name in Chat",
            value: isCustom ? overviewDocument.model_id : "Read-only original",
            isIdentifier: isCustom,
            note: isCustom
                ? "Copied from " + (overviewDocument.base_model_id || "original") + " · selectable in Chat"
                : "Create a custom model below to teach new facts"
        }
    ];
}

function summarizePhrasingSuite(verifiedPhrasings, targetProbability) {
    const phrasings = Array.isArray(verifiedPhrasings) ? verifiedPhrasings : [];
    if (phrasings.length === 0) {
        return {
            summaryText: "Not verified yet (" + ((Number(targetProbability) || 0) * 100).toFixed(1) + "% train prob)",
            heldOutNote: "",
            isUnverified: true
        };
    }
    const supervised = phrasings.filter((item) => item.suite_role !== "generated_held_out");
    const heldOut = phrasings.filter((item) => item.suite_role === "generated_held_out");
    const supPassed = supervised.filter((item) => item.passed === true).length;
    const heldPassed = heldOut.filter((item) => item.passed === true).length;
    return {
        summaryText: supPassed + "/" + supervised.length + " test questions passed",
        heldOutNote: heldOut.length > 0 ? heldPassed + "/" + heldOut.length + " new phrasings passed" : "",
        isUnverified: false
    };
}

function collectFallbackCollidingFactIds(records, selfFactId, selfTouchedRows) {
    const peerIds = new Set();
    const selfRowIds = new Set(
        selfTouchedRows
            .map((row) => row?.global_row_id)
            .filter((rowId) => Number.isInteger(rowId))
    );
    if (selfRowIds.size === 0) return [];
    for (const candidate of records) {
        const otherId = candidate?.stored?.id;
        if (!Number.isInteger(otherId) || otherId === selfFactId) continue;
        for (const otherRow of (candidate?.stored?.touched_rows || [])) {
            if (selfRowIds.has(otherRow?.global_row_id)) {
                peerIds.add(otherId);
                break;
            }
        }
    }
    return Array.from(peerIds).sort((left, right) => left - right);
}

function formatRowIntegrityText(totalRows, isIntact, overwrittenRowCount, collidingFactIds) {
    const peers = (Array.isArray(collidingFactIds) ? collidingFactIds : [])
        .map((factId) => "#" + factId)
        .join(", ");
    if (!isIntact) {
        const overwritten = Math.max(1, Number(overwrittenRowCount) || totalRows || 1);
        return peers
            ? (overwritten + "/" + totalRows + " rows overwritten by " + peers)
            : (overwritten + "/" + totalRows + " rows overwritten on disk");
    }
    if (peers) {
        return totalRows + " rows · Verified · shares rows with " + peers;
    }
    return totalRows + " rows · Verified on disk";
}

function mapVerifiedFactRows(factsPayload) {
    const records = Array.isArray(factsPayload?.facts) ? factsPayload.facts : [];
    return records.map((entry) => {
        const stored = entry.stored || {};
        const fact = stored.fact || {};
        const isTriple = fact.shape === "triple";
        const touchedRows = Array.isArray(stored.touched_rows) ? stored.touched_rows : [];
        const isIntact = entry.all_disk_rows_intact === true;
        const isRefining = stored.compile_status === "refining";
        const collidingFactIds = Array.isArray(entry.colliding_fact_ids) && entry.colliding_fact_ids.length > 0
            ? entry.colliding_fact_ids
            : collectFallbackCollidingFactIds(records, stored.id, touchedRows);
        const overwrittenRowCount = !isIntact
            ? Math.max(1, Number(entry.overwritten_row_count) || touchedRows.length || 1)
            : 0;
        const suite = summarizePhrasingSuite(stored.verified_phrasings, stored.target_probability);
        const localityRegressions = Array.isArray(stored.locality_check?.regressions)
            ? stored.locality_check.regressions.length
            : 0;
        const statusKey = !isIntact ? "overwritten" : (isRefining ? "needs-polish" : "ready");
        const statusText = !isIntact ? "Overwritten" : (isRefining ? "Needs Polish" : "Ready");
        const statusTone = !isIntact ? "danger" : (isRefining ? "warn" : "ok");
        return {
            id: stored.id,
            idLabel: "#" + stored.id + " (r" + (stored.revision || 1) + ")",
            triggerText: isTriple ? (fact.entity || "—") : (fact.phrase || "—"),
            relationText: isTriple ? (fact.relation || "—") : "",
            valueText: isTriple ? (fact.value || "—") : (fact.fact_text || "—"),
            rowsText: formatRowIntegrityText(touchedRows.length, isIntact, overwrittenRowCount, collidingFactIds),
            isIntact,
            isRefining,
            isUnverified: suite.isUnverified,
            overwrittenRowCount,
            collidingFactIds,
            phrasingsText: suite.summaryText,
            heldOutNote: suite.heldOutNote,
            localityRegressions,
            statusKey,
            statusText,
            statusTone,
            defaultQuestion: buildFactProbeQuestion(fact),
            rawStored: stored
        };
    });
}

function summarizeFactCounts(mappedRows) {
    const rows = Array.isArray(mappedRows) ? mappedRows : [];
    let readyCount = 0, needsPolishCount = 0, overwrittenCount = 0;
    for (const row of rows) {
        if (row.statusKey === "overwritten") overwrittenCount += 1;
        else if (row.statusKey === "needs-polish") needsPolishCount += 1;
        else readyCount += 1;
    }
    return {
        total: rows.length,
        readyCount,
        needsPolishCount,
        overwrittenCount,
        finishingCount: needsPolishCount,
        mismatchCount: overwrittenCount
    };
}

function filterVerifiedFactRows(mappedRows, searchQuery, statusFilter) {
    const filterKey = String(statusFilter ?? "all").toLowerCase();
    const needle = String(searchQuery ?? "").trim().toLowerCase();
    return (Array.isArray(mappedRows) ? mappedRows : []).filter((row) => {
        if (filterKey === "ready" && row.statusKey !== "ready") return false;
        if ((filterKey === "needs-polish" || filterKey === "finishing") && row.statusKey !== "needs-polish") {
            return false;
        }
        if ((filterKey === "overwritten" || filterKey === "changed") && row.statusKey !== "overwritten") {
            return false;
        }
        if (!needle) return true;
        const haystack = (
            row.triggerText + " " + row.relationText + " " + row.valueText
            + " " + row.idLabel + " " + row.rowsText
        ).toLowerCase();
        return haystack.includes(needle);
    });
}

function createStudioTextElement(tagName, className, textValue) {
    const element = document.createElement(tagName);
    if (className) element.className = className;
    element.textContent = textValue;
    return element;
}

function renderNgramOverviewDom(containerElement, overviewDocument) {
    if (!containerElement) return;
    const cards = ngramOverviewCardsModel(overviewDocument).map((cardModel) => {
        const section = createStudioTextElement("section", "studio-kpi-card", "");
        section.appendChild(createStudioTextElement("p", "studio-kpi-label", cardModel.label));
        const valueClass = cardModel.isIdentifier ? "studio-kpi-value studio-kpi-value-id" : "studio-kpi-value";
        section.appendChild(createStudioTextElement("p", valueClass, cardModel.value));
        section.appendChild(createStudioTextElement("p", "studio-kpi-note", cardModel.note));
        return section;
    });
    containerElement.replaceChildren(...cards);
}

function renderNgramModelsListDom(containerElement, models, activeModelId, onSelectModel) {
    if (!containerElement) return;
    const rows = models.map((slot) => {
        const isActive = slot.model_id === activeModelId;
        const row = createStudioTextElement("article", "studio-slot-row", "");
        row.dataset.active = isActive ? "true" : "false";

        const info = createStudioTextElement("div", "studio-slot-info", "");
        info.appendChild(createStudioTextElement("span", "studio-slot-title", slot.model_id));
        const metaText = slot.is_custom_ngram_model
            ? ("Custom model · " + (slot.active_fact_count || 0) + " facts · "
                + (slot.modified_row_count || 0) + " edited rows")
            : "Original downloaded model · never modified";
        info.appendChild(createStudioTextElement("span", "studio-slot-meta", metaText));
        row.appendChild(info);

        const actionArea = createStudioTextElement("div", "studio-row-actions", "");
        if (isActive) {
            const pill = createStudioTextElement("span", "studio-pill", "Selected");
            pill.dataset.tone = "active";
            actionArea.appendChild(pill);
        } else {
            const useButton = createStudioTextElement("button", "button button-secondary studio-btn-sm", "Select");
            useButton.type = "button";
            useButton.addEventListener("click", () => onSelectModel(slot.model_id));
            actionArea.appendChild(useButton);
        }
        row.appendChild(actionArea);
        return row;
    });
    containerElement.replaceChildren(...rows);
}

function buildFactsRenderSignature(allRows, visibleRows, statusFilter, searchQuery) {
    const safeAll = Array.isArray(allRows) ? allRows : [];
    const safeVisible = Array.isArray(visibleRows) ? visibleRows : [];
    const parts = [
        String(statusFilter || "all"),
        String(searchQuery || "").trim().toLowerCase(),
        String(safeAll.length)
    ];
    for (const row of safeVisible) {
        parts.push(
            row.id + ":" + row.idLabel + ":" + row.statusText + ":"
            + row.phrasingsText + ":" + row.heldOutNote + ":" + row.rowsText
        );
    }
    return parts.join("|");
}

function renderNgramFactsCardsDom(listEl, emptyCard, workspaceEl, noMatchesEl, summaryEl, allRows, visibleRows, actionCallbacks) {
    if (!listEl || !emptyCard || !workspaceEl) return false;
    emptyCard.hidden = allRows.length > 0;
    workspaceEl.hidden = allRows.length === 0;
    if (noMatchesEl) {
        noMatchesEl.hidden = allRows.length === 0 || visibleRows.length > 0;
    }
    if (summaryEl) {
        summaryEl.textContent = visibleRows.length === allRows.length
            ? (allRows.length + " saved fact" + (allRows.length === 1 ? "" : "s"))
            : ("Showing " + visibleRows.length + " of " + allRows.length);
    }
    const cardNodes = visibleRows.map((rowModel) => createFactCardElement(rowModel, actionCallbacks));
    listEl.replaceChildren(...cardNodes);
    return allRows.some((rowModel) => rowModel.statusTone === "warn");
}

function buildFactCardMetricsDom(rowModel) {
    const metrics = createStudioTextElement("div", "studio-fact-metrics", "");
    const stored = rowModel.rawStored || {};
    const addMetric = (textValue, dotTone) => {
        const item = createStudioTextElement("span", "studio-fact-metric", "");
        if (dotTone) {
            const dot = createStudioTextElement("span", "studio-fact-metric-dot", "");
            dot.dataset.tone = dotTone;
            item.appendChild(dot);
        }
        item.appendChild(createStudioTextElement("span", "", textValue));
        metrics.appendChild(item);
    };
    addMetric(rowModel.phrasingsText, (rowModel.isRefining || rowModel.isUnverified) ? "warn" : "ok");
    if (rowModel.heldOutNote) {
        addMetric(rowModel.heldOutNote, null);
    }
    addMetric(rowModel.rowsText, rowModel.isIntact ? "ok" : "danger");
    const elapsedMs = Number(stored.compile_elapsed_ms) || 0;
    if (elapsedMs > 0) {
        addMetric("Saved in " + (elapsedMs / 1000).toFixed(1) + "s", null);
    }
    if (rowModel.localityRegressions > 0) {
        addMetric(rowModel.localityRegressions + " other fact(s) affected", "warn");
    }
    return metrics;
}

function createFactCardElement(rowModel, actionCallbacks) {
    const card = document.createElement("article");
    card.className = "studio-fact-card";
    card.dataset.factId = String(rowModel.id);

    const header = createStudioTextElement("header", "studio-fact-card-header", "");
    const titleGroup = createStudioTextElement("div", "studio-fact-title-group", "");
    titleGroup.appendChild(createStudioTextElement("h3", "studio-fact-title", rowModel.triggerText));
    if (rowModel.relationText) {
        titleGroup.appendChild(createStudioTextElement("span", "studio-fact-relation-chip", rowModel.relationText));
    }
    const headerRight = createStudioTextElement("div", "studio-fact-header-right", "");
    headerRight.appendChild(createStudioTextElement("span", "studio-fact-id", rowModel.idLabel));
    const statusBadge = createStudioTextElement("span", "studio-pill", rowModel.statusText);
    statusBadge.dataset.tone = rowModel.statusTone;
    headerRight.appendChild(statusBadge);
    header.append(titleGroup, headerRight);
    card.appendChild(header);

    card.appendChild(createStudioTextElement("p", "studio-fact-knowledge", rowModel.valueText));
    card.appendChild(buildFactCardMetricsDom(rowModel));

    const phrasings = Array.isArray(rowModel.rawStored?.verified_phrasings)
        ? rowModel.rawStored.verified_phrasings
        : [];
    if (phrasings.length > 0) {
        const answersBox = createStudioTextElement("details", "studio-fact-answers", "");
        if (actionCallbacks.expandedFactIds?.has(rowModel.id)) {
            answersBox.open = true;
        }
        answersBox.addEventListener("toggle", () => {
            actionCallbacks.onToggleAnswers?.(rowModel.id, answersBox.open);
        });
        answersBox.appendChild(createStudioTextElement(
            "summary",
            "",
            "Show how the model answered (" + phrasings.length + " question" + (phrasings.length === 1 ? "" : "s") + ")"
        ));
        answersBox.appendChild(buildPhrasingListDom(phrasings));
        card.appendChild(answersBox);
    }

    const footer = createStudioTextElement("footer", "studio-fact-card-footer", "");
    const primaryActions = createStudioTextElement("div", "studio-fact-actions-primary", "");
    if (rowModel.statusKey === "overwritten" && actionCallbacks.onRepairFact) {
        const repairBtn = createCompactButton("Recompile", "button-primary", () => actionCallbacks.onRepairFact(rowModel));
        repairBtn.setAttribute("aria-label", "Recompile " + rowModel.triggerText);
        primaryActions.appendChild(repairBtn);
    } else if (rowModel.statusKey === "needs-polish" && actionCallbacks.onPolishFact) {
        const polishBtn = createCompactButton("Polish", "button-primary", () => actionCallbacks.onPolishFact(rowModel));
        polishBtn.setAttribute("aria-label", "Polish " + rowModel.triggerText);
        primaryActions.appendChild(polishBtn);
    }
    primaryActions.appendChild(createCompactButton("Test Recall", "button-secondary", () => actionCallbacks.onVerify(rowModel.defaultQuestion)));
    primaryActions.appendChild(createCompactButton("Compare On/Off", "button-secondary", () => actionCallbacks.onAblate(rowModel.defaultQuestion)));
    primaryActions.appendChild(createGhostButton("Inspect Phrase", false, () => actionCallbacks.onExplore(rowModel.defaultQuestion)));

    const secondaryActions = createStudioTextElement("div", "studio-fact-actions-secondary", "");
    secondaryActions.appendChild(createGhostButton("Memory Rows", false, () => actionCallbacks.onDetails(rowModel)));
    secondaryActions.appendChild(createGhostButton("Delete", true, () => actionCallbacks.onDelete(rowModel)));

    footer.append(primaryActions, secondaryActions);
    card.appendChild(footer);
    return card;
}

function createCompactButton(label, variantClass, clickHandler) {
    const button = createStudioTextElement("button", "button " + variantClass + " studio-btn-sm", label);
    button.type = "button";
    button.addEventListener("click", clickHandler);
    return button;
}

function createGhostButton(label, isDanger, clickHandler) {
    const className = isDanger ? "studio-btn-ghost studio-btn-ghost-danger" : "studio-btn-ghost";
    const button = createStudioTextElement("button", className, label);
    button.type = "button";
    button.addEventListener("click", clickHandler);
    return button;
}

function formatSuiteRoleLabel(suiteRole) {
    if (suiteRole === "generated_held_out") return "Unseen";
    if (suiteRole === "generated_supervised") return "Extra";
    return "Standard";
}

function buildPhrasingListDom(verifiedPhrasings) {
    const phrasingList = createStudioTextElement("div", "studio-phrasing-list", "");
    const phrasings = Array.isArray(verifiedPhrasings) ? verifiedPhrasings : [];
    for (const rec of phrasings) {
        const item = createStudioTextElement("article", "studio-phrasing-item", "");
        const top = createStudioTextElement("div", "studio-phrasing-top", "");
        top.appendChild(createStudioTextElement("span", "studio-phrasing-q", rec.question || ""));

        const formattedReply = formatVerificationReplyForDisplay(rec.reply_text);
        const badges = createStudioTextElement("div", "studio-phrasing-badges", "");
        if (formattedReply.confidenceNote) {
            const confPill = createStudioTextElement("span", "studio-pill", formattedReply.confidenceNote);
            confPill.dataset.tone = "neutral";
            badges.appendChild(confPill);
        }
        const pill = createStudioTextElement(
            "span",
            "studio-pill",
            formatSuiteRoleLabel(rec.suite_role) + " · " + (rec.passed ? "Pass" : "Fail")
        );
        pill.dataset.tone = rec.passed ? "ok" : "warn";
        badges.appendChild(pill);
        top.appendChild(badges);
        item.appendChild(top);
        item.appendChild(createStudioTextElement("p", "studio-phrasing-reply", formattedReply.replyText));
        phrasingList.appendChild(item);
    }
    return phrasingList;
}

function buildTouchedRowChipsDom(touchedRows, onInspectRow) {
    const rowChips = createStudioTextElement("div", "studio-head-chips", "");
    for (const touched of (Array.isArray(touchedRows) ? touchedRows : [])) {
        const chip = createStudioTextElement(
            "button",
            "studio-head-chip",
            "Row #" + touched.global_row_id + " (S" + touched.shard_index + ")"
        );
        chip.type = "button";
        chip.dataset.modified = "true";
        chip.addEventListener("click", () => onInspectRow(touched.global_row_id));
        rowChips.appendChild(chip);
    }
    return rowChips;
}

function renderFactDetailDialogDom(bodyContainer, titleElement, rowModel, onInspectRow) {
    if (!bodyContainer || !rowModel) return;
    if (titleElement) {
        titleElement.textContent = rowModel.idLabel + " · " + rowModel.triggerText;
    }
    const stored = rowModel.rawStored || {};
    const compileSecs = ((Number(stored.compile_elapsed_ms) || 0) / 1000).toFixed(1);
    const metaParts = [
        rowModel.rowsText,
        "Saved in " + compileSecs + "s",
        rowModel.localityRegressions === 0
            ? "0 other facts affected"
            : (rowModel.localityRegressions + " other fact(s) affected")
    ];
    const summary = createStudioTextElement("p", "studio-card-subtitle", metaParts.join(" · "));
    const valueBlock = createStudioTextElement("pre", "studio-code-block", rowModel.valueText);
    const phrasingHeading = createStudioTextElement("h3", "", "How the Model Answered");
    const phrasingList = buildPhrasingListDom(stored.verified_phrasings);
    const rowHeading = createStudioTextElement("h3", "", "Edited Memory Rows");
    const rowChips = buildTouchedRowChipsDom(stored.touched_rows, onInspectRow);
    bodyContainer.replaceChildren(summary, valueBlock, phrasingHeading, phrasingList, rowHeading, rowChips);
}

function renderSqlResultDom(outputContainer, sqlOutcome) {
    if (!outputContainer) return;
    const formatted = JSON.stringify(sqlOutcome, null, 2);
    outputContainer.replaceChildren(createStudioTextElement("pre", "studio-code-block", formatted));
}

function buildTeachReportModel(outcome) {
    const affected = Array.isArray(outcome?.affected_facts) ? outcome.affected_facts : [];
    const primary = affected[0] || null;
    const isRefining = outcome?.compile_status === "refining" || primary?.compile_status === "refining";
    if (!primary) {
        return {
            hasFact: false,
            isRefining,
            headline: isRefining
                ? "Fact saved — some question styles still need polish"
                : "Fact learned and saved into model memory",
            statusPillText: isRefining ? "Needs Polish" : "Ready",
            statusTone: isRefining ? "warn" : "ok",
            subtitle: outcome?.status_message || "",
            triggerLabel: "",
            statementText: "",
            defaultQuestion: "",
            kpis: [],
            verifiedPhrasings: [],
            touchedRows: []
        };
    }
    const fact = primary.fact || {};
    const isTriple = fact.shape === "triple";
    const triggerLabel = isTriple
        ? ((fact.entity || "—") + " · " + (fact.relation || "—"))
        : (fact.phrase || "—");
    const statementText = isTriple ? (fact.value || "—") : (fact.fact_text || "—");
    const compileSecs = ((Number(primary.compile_elapsed_ms) || 0) / 1000).toFixed(1) + "s";
    const confidencePct = ((Number(primary.target_probability) || 0) * 100).toFixed(1) + "%";
    const suite = summarizePhrasingSuite(primary.verified_phrasings, primary.target_probability);
    const touchedRows = Array.isArray(primary.touched_rows) ? primary.touched_rows : [];
    const locality = primary.locality_check;
    const regressionsCount = Array.isArray(locality?.regressions) ? locality.regressions.length : 0;
    const localityNote = locality
        ? (regressionsCount === 0
            ? ("0 other facts affected (" + (locality.probed_fact_ids?.length || 0) + " checked)")
            : (regressionsCount + " other fact(s) affected"))
        : (isRefining ? "Safety check runs once ready" : "No overlapping saved facts");

    return {
        hasFact: true,
        isRefining,
        headline: isRefining
            ? ("Fact #" + primary.id + " saved — some phrasings still need polish")
            : ("Fact #" + primary.id + " learned and saved in model memory"),
        statusPillText: isRefining ? "Finishing…" : "Ready",
        statusTone: isRefining ? "warn" : "ok",
        subtitle: outcome?.status_message || "",
        triggerLabel,
        statementText,
        defaultQuestion: buildFactProbeQuestion(fact),
        kpis: [
            { label: "Saved Fact", value: "#" + primary.id + " (v" + (primary.revision || 1) + ")", note: "Stored directly in model memory" },
            { label: "Time Taken", value: compileSecs, note: "Average confidence " + confidencePct },
            { label: "Test Questions", value: suite.summaryText, note: suite.heldOutNote || "Standard question suite" },
            { label: "Rows & Safety", value: touchedRows.length + " rows", note: localityNote }
        ],
        verifiedPhrasings: Array.isArray(primary.verified_phrasings) ? primary.verified_phrasings : [],
        touchedRows
    };
}

function buildTeachReportActionsDom(reportModel, callbacks) {
    const actions = createStudioTextElement("div", "studio-actions", "");
    if (reportModel.defaultQuestion && callbacks.onVerify) {
        const verifyBtn = createStudioTextElement("button", "button button-primary", "Test Recall");
        verifyBtn.type = "button";
        verifyBtn.addEventListener("click", () => callbacks.onVerify(reportModel.defaultQuestion));
        actions.appendChild(verifyBtn);
    }
    if (reportModel.defaultQuestion && callbacks.onExplore) {
        const xrayBtn = createStudioTextElement("button", "button button-secondary", "Inspect Phrase");
        xrayBtn.type = "button";
        xrayBtn.addEventListener("click", () => callbacks.onExplore(reportModel.defaultQuestion));
        actions.appendChild(xrayBtn);
    }
    if (reportModel.defaultQuestion && callbacks.onAblate) {
        const ablateBtn = createStudioTextElement("button", "button button-secondary", "Compare On/Off");
        ablateBtn.type = "button";
        ablateBtn.addEventListener("click", () => callbacks.onAblate(reportModel.defaultQuestion));
        actions.appendChild(ablateBtn);
    }
    if (reportModel.isRefining && callbacks.onRefine) {
        const refineBtn = createStudioTextElement("button", "button button-secondary", "Keep Polishing");
        refineBtn.type = "button";
        refineBtn.addEventListener("click", () => callbacks.onRefine());
        actions.appendChild(refineBtn);
    }
    const viewFacts = createStudioTextElement(
        "button",
        "button " + (reportModel.defaultQuestion ? "button-quiet" : "button-primary"),
        "View Saved Facts"
    );
    viewFacts.type = "button";
    viewFacts.addEventListener("click", () => callbacks.onNavigateToPage("facts"));
    actions.appendChild(viewFacts);
    return actions;
}

function renderTeachResultDom(container, outcome, callbacksOrNavigate) {
    if (!container) return;
    const callbacks = typeof callbacksOrNavigate === "function"
        ? { onNavigateToPage: callbacksOrNavigate }
        : (callbacksOrNavigate || {});
    const report = buildTeachReportModel(outcome);
    const card = createStudioTextElement("section", "studio-card", "");

    const header = createStudioTextElement("div", "studio-report-header", "");
    const titleWrap = createStudioTextElement("div", "", "");
    titleWrap.appendChild(createStudioTextElement("h3", "", report.headline));
    if (report.subtitle) {
        titleWrap.appendChild(createStudioTextElement("p", "studio-card-subtitle", report.subtitle));
    }
    const statusPill = createStudioTextElement("span", "studio-pill", report.statusPillText);
    statusPill.dataset.tone = report.statusTone;
    header.append(titleWrap, statusPill);
    card.appendChild(header);

    if (report.hasFact) {
        const factSummary = createStudioTextElement(
            "pre",
            "studio-code-block",
            report.triggerLabel + "\n" + report.statementText
        );
        card.appendChild(factSummary);

        const kpiGrid = createStudioTextElement("div", "studio-report-kpis", "");
        for (const tile of report.kpis) {
            const box = createStudioTextElement("div", "studio-report-kpi", "");
            box.appendChild(createStudioTextElement("p", "studio-report-kpi-label", tile.label));
            box.appendChild(createStudioTextElement("p", "studio-report-kpi-value", tile.value));
            box.appendChild(createStudioTextElement("p", "studio-report-kpi-note", tile.note));
            kpiGrid.appendChild(box);
        }
        card.appendChild(kpiGrid);
    }

    if (report.verifiedPhrasings.length > 0) {
        card.appendChild(createStudioTextElement("h4", "studio-report-section-title", "How the Model Answered"));
        card.appendChild(buildPhrasingListDom(report.verifiedPhrasings));
    }

    if (report.touchedRows.length > 0 && callbacks.onInspectRow) {
        const disclosure = createStudioTextElement("details", "studio-disclosure", "");
        disclosure.appendChild(createStudioTextElement(
            "summary",
            "",
            "Inspect edited memory rows (" + report.touchedRows.length + ")"
        ));
        disclosure.appendChild(buildTouchedRowChipsDom(report.touchedRows, callbacks.onInspectRow));
        card.appendChild(disclosure);
    }

    card.appendChild(buildTeachReportActionsDom(report, callbacks));
    container.replaceChildren(card);
    container.hidden = false;
}
