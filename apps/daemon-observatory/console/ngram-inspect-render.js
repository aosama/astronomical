// Pure inspection and storage DOM builders for N-Gram Studio's Verify Recall,
// Phrase X-Ray, Causal Ablation, Shard Storage, and 72-Byte Row Inspector modal.
// Every text node is set via textContent only; never innerHTML.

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

function filterShardAtlasEntries(shards, modifiedOnly) {
    const safeShards = Array.isArray(shards) ? shards : [];
    if (!modifiedOnly) return safeShards;
    return safeShards.filter((shard) => (Number(shard.modified_row_count) || 0) > 0);
}

function renderAskReplyDom(container, replyReport, onInspectRow) {
    if (!container || !replyReport) return;
    const replyCard = createStudioTextElement("section", "studio-card", "");
    const header = createStudioTextElement("div", "studio-card-header", "");
    header.appendChild(createStudioTextElement("h3", "", "Model Answer"));
    const speed = Number(replyReport.decode_tokens_per_second || 0).toFixed(1);
    const elapsed = Math.round(Number(replyReport.total_elapsed_ms || 0));
    header.appendChild(createStudioTextElement(
        "p",
        "studio-card-subtitle",
        "No hidden prompts · " + elapsed + " ms · " + speed + " words/s · " + (replyReport.prompt_token_count || 0) + " prompt tokens"
    ));
    replyCard.appendChild(header);
    replyCard.appendChild(createStudioTextElement("pre", "studio-reply-prose", replyReport.reply_text || "(empty)"));

    const nodes = [replyCard];
    const candidates = Array.isArray(replyReport.first_token_top_candidates)
        ? replyReport.first_token_top_candidates.slice(0, 6)
        : [];
    if (candidates.length > 0) {
        nodes.push(buildProbabilityCard(candidates));
    }
    const firedCard = buildFiredRowsCard(replyReport.prompt_telemetry, onInspectRow);
    if (firedCard) {
        nodes.push(firedCard);
    }
    container.replaceChildren(...nodes);
}

function buildProbabilityCard(candidates) {
    const card = createStudioTextElement("section", "studio-card", "");
    card.appendChild(createStudioTextElement("h3", "", "Top Starting Words"));
    const list = createStudioTextElement("div", "studio-prob-list", "");
    for (const candidate of candidates) {
        const pct = Math.max(0, Math.min(100, Number(candidate.probability || 0) * 100));
        const row = createStudioTextElement("div", "studio-prob-row", "");
        row.appendChild(createStudioTextElement("span", "studio-prob-token", JSON.stringify(candidate.token_text)));
        const track = createStudioTextElement("div", "studio-prob-track", "");
        const fill = createStudioTextElement("div", "studio-prob-fill", "");
        fill.style.width = pct.toFixed(1) + "%";
        track.appendChild(fill);
        row.appendChild(track);
        row.appendChild(createStudioTextElement("span", "studio-prob-pct", pct.toFixed(1) + "%"));
        list.appendChild(row);
    }
    card.appendChild(list);
    return card;
}

function buildFiredRowsCard(promptTelemetry, onInspectRow) {
    const chipRow = createStudioTextElement("div", "studio-head-chips", "");
    for (const tokenEntry of (promptTelemetry || [])) {
        for (const rowId of (tokenEntry.touched_modified_rows || [])) {
            const chip = createStudioTextElement(
                "button",
                "studio-head-chip",
                JSON.stringify(tokenEntry.token_text) + " -> row #" + rowId
            );
            chip.type = "button";
            chip.dataset.modified = "true";
            chip.addEventListener("click", () => onInspectRow(rowId));
            chipRow.appendChild(chip);
        }
    }
    if (chipRow.childNodes.length === 0) return null;
    const card = createStudioTextElement("section", "studio-card", "");
    card.appendChild(createStudioTextElement("h3", "", "Saved Memory Rows Used by This Question"));
    card.appendChild(createStudioTextElement(
        "p",
        "studio-card-subtitle",
        "Click any row below to inspect its stored values on disk."
    ));
    card.appendChild(chipRow);
    return card;
}

function renderPhraseProbeDom(container, probeReport, onInspectRow) {
    if (!container) return;
    const tokens = Array.isArray(probeReport?.tokens) ? probeReport.tokens : [];
    const cards = tokens.map((tokenEntry) => buildXrayTokenCard(tokenEntry, onInspectRow));
    container.replaceChildren(...cards);
}

function buildXrayTokenCard(tokenEntry, onInspectRow) {
    const card = createStudioTextElement("article", "studio-token-card", "");
    const top = createStudioTextElement("div", "studio-token-top", "");
    top.appendChild(createStudioTextElement(
        "span",
        "studio-token-title",
        "#" + tokenEntry.token_position + "  " + JSON.stringify(tokenEntry.token_text)
    ));
    top.appendChild(createStudioTextElement(
        "span",
        "studio-card-subtitle",
        "token " + tokenEntry.token_id
            + " · 2-gram " + JSON.stringify(tokenEntry.bigram_text)
            + " · 3-gram " + JSON.stringify(tokenEntry.trigram_text)
    ));
    card.appendChild(top);

    const gates = Array.isArray(tokenEntry.lane_gates) ? tokenEntry.lane_gates : [];
    if (gates.length > 0) {
        const strip = createStudioTextElement("div", "studio-gate-strip", "");
        gates.forEach((gateValue, laneIndex) => {
            const cell = createStudioTextElement("div", "studio-gate-cell", "");
            const pct = Math.max(0, Math.min(100, Number(gateValue || 0) * 100));
            cell.appendChild(createStudioTextElement(
                "span",
                "",
                "Lane " + laneIndex + " · " + Number(gateValue || 0).toFixed(2)
            ));
            const track = createStudioTextElement("div", "studio-prob-track", "");
            const fill = createStudioTextElement("div", "studio-prob-fill", "");
            fill.style.width = pct.toFixed(0) + "%";
            track.appendChild(fill);
            cell.appendChild(track);
            strip.appendChild(cell);
        });
        card.appendChild(strip);
    }

    const heads = Array.isArray(tokenEntry.heads) ? tokenEntry.heads : [];
    for (const order of [2, 3]) {
        const orderHeads = heads.filter((head) => head.hit?.ngram_order === order);
        if (orderHeads.length === 0) continue;
        card.appendChild(createStudioTextElement("p", "studio-head-group-label", order + "-gram heads"));
        const chipRow = createStudioTextElement("div", "studio-head-chips", "");
        for (const headSummary of orderHeads) {
            const hit = headSummary.hit || {};
            const chip = createStudioTextElement(
                "button",
                "studio-head-chip",
                "H" + hit.head_index + " · #" + hit.global_row_id
            );
            chip.type = "button";
            chip.dataset.modified = headSummary.is_modified ? "true" : "false";
            chip.addEventListener("click", () => onInspectRow(hit.global_row_id));
            chipRow.appendChild(chip);
        }
        card.appendChild(chipRow);
    }
    return card;
}

function renderAblationReportDom(container, ablationReport) {
    if (!container || !ablationReport) return;
    const grid = createStudioTextElement("div", "studio-ablation-grid", "");
    const variants = [
        ["Memory On", "Normal answer using your saved facts.", "with-ngram", ablationReport.with_ngram],
        ["Memory Turned Off", "Same question with saved memory temporarily muted (nothing is deleted).", "ablated", ablationReport.ablated_ngram]
    ];
    for (const [heading, subtitle, variantKey, reply] of variants) {
        const card = createStudioTextElement("article", "studio-ablation-card", "");
        card.dataset.variant = variantKey;
        const head = createStudioTextElement("div", "studio-card-header", "");
        head.appendChild(createStudioTextElement("h3", "", heading));
        head.appendChild(createStudioTextElement("p", "studio-card-subtitle", subtitle));
        card.appendChild(head);
        card.appendChild(createStudioTextElement("pre", "studio-reply-prose", reply?.reply_text || "(empty)"));
        const speed = Number(reply?.decode_tokens_per_second || 0).toFixed(1);
        card.appendChild(createStudioTextElement("p", "studio-kpi-note", speed + " tok/s"));
        grid.appendChild(card);
    }
    container.replaceChildren(grid);
}

function renderShardAtlasDom(summaryEl, gridEl, shardsPayload, modifiedOnly, onInspectRow) {
    if (!gridEl) return;
    const allShards = Array.isArray(shardsPayload?.shards) ? shardsPayload.shards : [];
    const touchedCount = allShards.filter((shard) => (Number(shard.modified_row_count) || 0) > 0).length;
    const visibleShards = filterShardAtlasEntries(allShards, modifiedOnly);
    if (summaryEl) {
        summaryEl.textContent = allShards.length + " memory files · "
            + touchedCount + " containing saved facts"
            + (modifiedOnly ? (" · showing " + visibleShards.length + " edited") : "");
    }
    if (visibleShards.length === 0) {
        gridEl.replaceChildren(createStudioTextElement(
            "p",
            "studio-card-subtitle",
            "No memory files have been edited in this model yet."
        ));
        return;
    }
    const tiles = visibleShards.map((shard) => {
        const modifiedCount = Number(shard.modified_row_count) || 0;
        const label = "S" + String(shard.shard_index).padStart(3, "0")
            + (modifiedCount > 0 ? " (" + modifiedCount + ")" : "");
        const button = createStudioTextElement("button", "studio-shard-tile", label);
        button.type = "button";
        button.dataset.modified = modifiedCount > 0 ? "true" : "false";
        button.title = shard.shard_file_name + " · first row " + shard.first_global_row;
        button.addEventListener("click", () => onInspectRow(Number(shard.first_global_row) || 0));
        return button;
    });
    gridEl.replaceChildren(...tiles);
}

function renderInspectedRowDialogDom(bodyContainer, titleElement, inspectedRow) {
    if (!bodyContainer || !inspectedRow) return;
    const coord = inspectedRow.coordinate || {};
    if (titleElement) {
        titleElement.textContent = "Row #" + coord.global_row_id
            + " · Shard " + coord.shard_index
            + (coord.head_index != null ? " · Head " + coord.head_index + " (" + coord.ngram_order + "-gram)" : "");
    }
    const meta = createStudioTextElement(
        "p",
        "studio-card-subtitle",
        inspectedRow.shard_file_name + " @ byte offset " + inspectedRow.weight_file_offset
            + " · L2 norm " + Number(inspectedRow.l2_norm || 0).toFixed(4)
            + " · range [" + Number(inspectedRow.min_value || 0).toFixed(4)
            + ", " + Number(inspectedRow.max_value || 0).toFixed(4) + "]"
    );
    const raw = inspectedRow.raw_bytes || {};
    const hexBlock = createStudioTextElement(
        "pre",
        "studio-code-block",
        "64B packed 4-bit weights:\n" + formatByteSliceHex(raw.packed_weight_bytes)
            + "\n\n4B BF16 scales: " + formatByteSliceHex(raw.scale_bytes)
            + " · 4B BF16 biases: " + formatByteSliceHex(raw.bias_bytes)
    );
    const barRow = createStudioTextElement("div", "studio-row-bars", "");
    for (const heightPercent of normalizeRowMagnitudes(inspectedRow.dequantized_values)) {
        const bar = createStudioTextElement("div", "studio-row-bar", "");
        const fill = createStudioTextElement("div", "studio-row-bar-fill", "");
        fill.style.height = heightPercent + "%";
        bar.appendChild(fill);
        barRow.appendChild(bar);
    }
    bodyContainer.replaceChildren(meta, hexBlock, barRow);
}
