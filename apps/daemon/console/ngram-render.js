// Pure presentation models and DOM builders for the Observatory N-Gram SQL
// Database view (#3578). All text is written via textContent; never innerHTML.

const BINARY_GIGABYTE_BYTES = 1073741824;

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
    return "What is " + (factShape.phrase || "") + "?";
}

function suggestCustomNgramModelName(sourceModelId) {
    const base = String(sourceModelId ?? "").trim() || "Qwen4";
    return base.endsWith("-ngram") ? base + "-2" : base + "-ngram";
}

function formatNgramModelOptionLabel(slotSummary) {
    if (!slotSummary) return "";
    if (slotSummary.is_custom_ngram_model) {
        return slotSummary.model_id + " · Custom N-Gram (" + (slotSummary.active_fact_count || 0) + " facts)";
    }
    return slotSummary.model_id + " · Base (read-only)";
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
            label: "Layer-" + (overviewDocument.ngram_layer_index ?? 1) + " Prime Table",
            value: totalRows.toLocaleString() + " rows",
            note: (overviewDocument.head_count || 16) + " heads · "
                + (overviewDocument.row_stride_bytes || 72) + " B per 4-bit row"
        },
        {
            label: "N-Gram Footprint",
            value: formatNgramGigabytes(overviewDocument.ssd_ngram_bytes),
            note: shardCount + " SafeTensors shards on storage"
        },
        {
            label: "Active Compiled Facts",
            value: activeFacts.toLocaleString(),
            note: modifiedRows.toLocaleString() + " edited 72-byte rows tracked"
        },
        {
            label: "Chat & API Identity",
            value: isCustom ? overviewDocument.model_id : "Read-only base",
            note: isCustom
                ? "Cloned from " + (overviewDocument.base_model_id || "base") + " · select this name in Chat"
                : "Create a custom model above to compile facts"
        }
    ];
}

function mapVerifiedFactRows(factsPayload) {
    const records = Array.isArray(factsPayload?.facts) ? factsPayload.facts : [];
    return records.map((entry) => {
        const stored = entry.stored || {};
        const fact = stored.fact || {};
        const isTriple = fact.shape === "triple";
        const phrasings = Array.isArray(stored.verified_phrasings) ? stored.verified_phrasings : [];
        const passedCount = phrasings.filter((record) => record.passed === true).length;
        const touchedCount = Array.isArray(stored.touched_rows) ? stored.touched_rows.length : 0;
        const isIntact = entry.all_disk_rows_intact === true;
        const isRefining = stored.compile_status === "refining";
        return {
            id: stored.id,
            idLabel: "#" + stored.id + " (r" + (stored.revision || 1) + ")",
            triggerText: isTriple ? (fact.entity || "—") : (fact.phrase || "—"),
            relationText: isTriple ? (fact.relation || "—") : "(phrase fact)",
            valueText: isTriple ? (fact.value || "—") : (fact.fact_text || "—"),
            rowsText: touchedCount + " rows · " + (isIntact ? "SHA-256 intact" : "Hash mismatch"),
            isIntact,
            phrasingsText: phrasings.length > 0
                ? passedCount + "/" + phrasings.length + " passed"
                : ((Number(stored.target_probability) || 0) * 100).toFixed(1) + "% prob",
            statusText: isRefining ? "Refining paraphrases" : "Locked",
            statusTone: isRefining ? "warn" : (isIntact ? "ok" : "danger"),
            defaultQuestion: buildFactProbeQuestion(fact)
        };
    });
}

function formatByteSliceHex(byteValues) {
    if (!Array.isArray(byteValues) || byteValues.length === 0) return "(empty)";
    return byteValues
        .map((byteValue) => (Number(byteValue) & 0xff).toString(16).padStart(2, "0"))
        .join(" ");
}

function normalizeRowMagnitudes(dequantizedValues) {
    if (!Array.isArray(dequantizedValues) || dequantizedValues.length === 0) return [];
    let peakMagnitude = 0;
    for (const rawNumber of dequantizedValues) {
        const magnitude = Math.abs(Number(rawNumber) || 0);
        if (magnitude > peakMagnitude) peakMagnitude = magnitude;
    }
    if (peakMagnitude === 0) {
        return dequantizedValues.map(() => 0);
    }
    return dequantizedValues.map((rawNumber) =>
        Math.round((Math.abs(Number(rawNumber) || 0) / peakMagnitude) * 100)
    );
}

function createTextElement(tagName, className, textValue) {
    const element = document.createElement(tagName);
    if (className) element.className = className;
    element.textContent = textValue;
    return element;
}

function renderNgramOverviewDom(containerElement, overviewDocument) {
    if (!containerElement) return;
    const cards = ngramOverviewCardsModel(overviewDocument).map((cardModel) => {
        const section = createTextElement("section", "panel ngram-kpi-card", "");
        section.appendChild(createTextElement("p", "ngram-kpi-label", cardModel.label));
        section.appendChild(createTextElement("p", "ngram-kpi-value", cardModel.value));
        section.appendChild(createTextElement("p", "ngram-kpi-note", cardModel.note));
        return section;
    });
    containerElement.replaceChildren(...cards);
}

function renderNgramFactsTableDom(tbody, emptyNotice, wrapper, factsPayload, actionCallbacks) {
    if (!tbody || !emptyNotice || !wrapper) return false;
    const rows = mapVerifiedFactRows(factsPayload);
    emptyNotice.hidden = rows.length > 0;
    wrapper.hidden = rows.length === 0;
    const trNodes = rows.map((rowModel) => createFactTableRow(rowModel, actionCallbacks));
    tbody.replaceChildren(...trNodes);
    return rows.some((rowModel) => rowModel.statusTone === "warn");
}

function createFactTableRow(rowModel, actionCallbacks) {
    const tr = document.createElement("tr");
    const rowHeader = createTextElement("th", "", rowModel.idLabel);
    rowHeader.scope = "row";
    tr.appendChild(rowHeader);
    for (const text of [
        rowModel.triggerText,
        rowModel.relationText,
        rowModel.valueText,
        rowModel.rowsText,
        rowModel.phrasingsText
    ]) {
        tr.appendChild(createTextElement("td", "", text));
    }
    const statusTd = document.createElement("td");
    const badge = createTextElement("span", "ngram-badge", rowModel.statusText);
    badge.dataset.tone = rowModel.statusTone;
    statusTd.appendChild(badge);
    tr.appendChild(statusTd);

    const actionsTd = document.createElement("td");
    const actionWrap = createTextElement("div", "ngram-table-actions", "");
    actionWrap.appendChild(createRowActionButton("Explore", "button-secondary", () => {
        actionCallbacks.onExplore(rowModel.defaultQuestion);
    }));
    actionWrap.appendChild(createRowActionButton("Verify", "button-secondary", () => {
        actionCallbacks.onVerify(rowModel.defaultQuestion);
    }));
    actionWrap.appendChild(createRowActionButton("Delete", "button-danger", () => {
        actionCallbacks.onDelete(rowModel.id);
    }));
    actionsTd.appendChild(actionWrap);
    tr.appendChild(actionsTd);
    return tr;
}

function createRowActionButton(label, variantClass, clickHandler) {
    const button = createTextElement(
        "button",
        "button " + variantClass + " ngram-button-compact",
        label
    );
    button.type = "button";
    button.addEventListener("click", clickHandler);
    return button;
}

function renderPhraseProbeDom(container, probeReport, onInspectRow) {
    if (!container) return;
    const tokens = Array.isArray(probeReport?.tokens) ? probeReport.tokens : [];
    const cards = tokens.map((tokenEntry) => {
        const card = createTextElement("article", "ngram-subcard", "");
        const gates = Array.isArray(tokenEntry.lane_gates)
            ? tokenEntry.lane_gates.map((gate) => Number(gate).toFixed(2)).join(", ")
            : "—";
        card.appendChild(createTextElement(
            "strong",
            "",
            "#" + tokenEntry.token_position + " " + JSON.stringify(tokenEntry.token_text)
                + " (id " + tokenEntry.token_id + ")"
        ));
        card.appendChild(createTextElement(
            "span",
            "ngram-kpi-note",
            "2-gram " + JSON.stringify(tokenEntry.bigram_text)
                + " · 3-gram " + JSON.stringify(tokenEntry.trigram_text)
                + " · gates [" + gates + "]"
        ));
        const chipRow = createTextElement("div", "ngram-head-chips", "");
        for (const headSummary of (tokenEntry.heads || [])) {
            const hit = headSummary.hit || {};
            const chip = createTextElement(
                "button",
                "ngram-head-chip",
                "H" + hit.head_index + " (" + hit.ngram_order + "g) #" + hit.global_row_id
            );
            chip.type = "button";
            chip.dataset.modified = headSummary.is_modified ? "true" : "false";
            chip.addEventListener("click", () => onInspectRow(hit.global_row_id));
            chipRow.appendChild(chip);
        }
        card.appendChild(chipRow);
        return card;
    });
    container.replaceChildren(...cards);
}

function renderAblationReportDom(container, ablationReport) {
    if (!container || !ablationReport) return;
    const grid = createTextElement("div", "ngram-ablation-grid", "");
    const pairs = [
        ["With Layer-1 N-Gram Memory", ablationReport.with_ngram],
        ["Layer-1 N-Gram Zeroed (Ablated)", ablationReport.ablated_ngram]
    ];
    for (const [heading, reply] of pairs) {
        const card = createTextElement("article", "ngram-subcard", "");
        card.appendChild(createTextElement("strong", "", heading));
        card.appendChild(createTextElement("pre", "ngram-mono-block", reply?.reply_text || "(empty)"));
        const speed = Number(reply?.decode_tokens_per_second || 0).toFixed(1);
        card.appendChild(createTextElement("span", "ngram-kpi-note", speed + " tok/s"));
        grid.appendChild(card);
    }
    container.replaceChildren(grid);
}

function renderShardAtlasDom(summaryEl, gridEl, shardsPayload) {
    if (!gridEl) return;
    const shards = Array.isArray(shardsPayload?.shards) ? shardsPayload.shards : [];
    const touchedShards = shards.filter((shard) => (Number(shard.modified_row_count) || 0) > 0);
    if (summaryEl) {
        summaryEl.textContent = shards.length + " shards · "
            + touchedShards.length + " containing compiled fact rows";
    }
    const tiles = shards.map((shard) => {
        const modifiedCount = Number(shard.modified_row_count) || 0;
        const label = "S" + String(shard.shard_index).padStart(3, "0")
            + (modifiedCount > 0 ? " (" + modifiedCount + ")" : "");
        const button = createTextElement("button", "ngram-shard-tile", label);
        button.type = "button";
        button.dataset.modified = modifiedCount > 0 ? "true" : "false";
        button.title = shard.shard_file_name + " · first row " + shard.first_global_row;
        button.dataset.firstRow = String(shard.first_global_row || 0);
        return button;
    });
    gridEl.replaceChildren(...tiles);
}

function renderAskReplyDom(container, replyReport, onInspectRow) {
    if (!container || !replyReport) return;
    const card = createTextElement("article", "ngram-subcard", "");
    card.appendChild(createTextElement("strong", "", "Zero-hint greedy reply"));
    card.appendChild(createTextElement("pre", "ngram-mono-block", replyReport.reply_text || "(empty)"));
    const candidates = (replyReport.first_token_top_candidates || [])
        .slice(0, 6)
        .map((cand) => JSON.stringify(cand.token_text) + " " + (Number(cand.probability) * 100).toFixed(1) + "%")
        .join(" · ");
    if (candidates) {
        card.appendChild(createTextElement("p", "ngram-kpi-note", "First-token top candidates: " + candidates));
    }
    const chipRow = createTextElement("div", "ngram-head-chips", "");
    for (const tok of (replyReport.prompt_telemetry || [])) {
        for (const rowId of (tok.touched_modified_rows || [])) {
            const chip = createTextElement(
                "button",
                "ngram-head-chip",
                JSON.stringify(tok.token_text) + " -> row #" + rowId
            );
            chip.type = "button";
            chip.dataset.modified = "true";
            chip.addEventListener("click", () => onInspectRow(rowId));
            chipRow.appendChild(chip);
        }
    }
    if (chipRow.childNodes.length > 0) card.appendChild(chipRow);
    container.replaceChildren(card);
}

function renderInspectedRowDialogDom(bodyContainer, titleElement, inspectedRow) {
    if (!bodyContainer || !inspectedRow) return;
    const coord = inspectedRow.coordinate || {};
    if (titleElement) {
        titleElement.textContent = "Row #" + coord.global_row_id
            + " · Shard " + coord.shard_index
            + (coord.head_index != null ? " · Head " + coord.head_index + " (" + coord.ngram_order + "-gram)" : "");
    }
    const meta = createTextElement(
        "p",
        "ngram-kpi-note",
        inspectedRow.shard_file_name + " @ byte offset " + inspectedRow.weight_file_offset
            + " · L2 norm " + Number(inspectedRow.l2_norm || 0).toFixed(4)
            + " · range [" + Number(inspectedRow.min_value || 0).toFixed(4)
            + ", " + Number(inspectedRow.max_value || 0).toFixed(4) + "]"
    );
    const raw = inspectedRow.raw_bytes || {};
    const hexBlock = createTextElement(
        "pre",
        "ngram-mono-block",
        "64B packed 4-bit weights:\n" + formatByteSliceHex(raw.packed_weight_bytes)
            + "\n\n4B BF16 scales: " + formatByteSliceHex(raw.scale_bytes)
            + " · 4B BF16 biases: " + formatByteSliceHex(raw.bias_bytes)
    );
    const barRow = createTextElement("div", "ngram-row-bars", "");
    for (const heightPercent of normalizeRowMagnitudes(inspectedRow.dequantized_values)) {
        const bar = createTextElement("div", "ngram-row-bar", "");
        const fill = createTextElement("div", "ngram-row-bar-fill", "");
        fill.style.height = heightPercent + "%";
        bar.appendChild(fill);
        barRow.appendChild(bar);
    }
    bodyContainer.replaceChildren(meta, hexBlock, barRow);
}
