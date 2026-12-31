// Home's "Right now" card: one plain sentence everyone sees first, naming the
// model's size, the memory limit and the speed, a second sentence on how much
// of each word's work was already in memory, and one bar splitting the model
// between memory and the SSD. It reads the same two documents as Under the
// hood (memory-page.js holds them and asks this card to redraw), so the two
// pages never disagree. Text is set through textContent only; never innerHTML.

// The sentence and bar for the card, or null while no model is loaded or the
// limit is not reported: the card then stays hidden rather than guessing.
function overviewRightNowHybridSliceLabel(prefill) {
    if (prefill.state === "concurrent_overlap") {
        return prefill.slice_name === "shared_expert" ? "Shared Expert" : "Overlap";
    }
    if (prefill.slice_name === "attn_in+shared_expert") { return "Attn-IN + Shared"; }
    if (prefill.slice_name === "attn_in") { return "Attention-IN"; }
    return "Mixer OUT";
}

function overviewRightNowAneBadge(statusDocument) {
    const vision = statusDocument?.neural_engine_vision;
    const prefill = statusDocument?.neural_engine_prefill;
    const isThermalOffload = prefill && prefill.state === "thermal_offload";
    const isConcurrentOverlap = prefill && prefill.state === "concurrent_overlap";
    const isHybridPrefill = isThermalOffload || isConcurrentOverlap;
    if (vision && isHybridPrefill) {
        return "Apple Neural Engine · " + vision.layer_count + "L Vision + "
            + (prefill.layer_count || 0) + "L " + overviewRightNowHybridSliceLabel(prefill);
    }
    if (vision) {
        const savedGb = ((vision.gpu_memory_saved_bytes || 0) / MEMORY_PAGE_BYTES_PER_GIGABYTE).toFixed(2) + " GB";
        return "Apple Neural Engine · " + vision.layer_count + "L Vision (-" + savedGb + " GPU)";
    }
    if (isHybridPrefill) {
        const modeName = isConcurrentOverlap ? "Concurrent Overlap" : "Thermal Offload";
        return "Apple Neural Engine · " + (prefill.layer_count || 0) + "L "
            + overviewRightNowHybridSliceLabel(prefill) + " (" + modeName + ")";
    }
    if (prefill && prefill.state === "active" && prefill.chunk_token_count > 0
        && prefill.neural_engine_tokens_per_chunk >= prefill.chunk_token_count && !prefill.measured_speed_percent) {
        return "Apple Neural Engine · 100% ANE";
    }
    return null;
}

function overviewRightNowPresentation(statusDocument, expertStatsDocument) {
    const modelSizeBytes = statusDocument?.ready_model_size_bytes || 0;
    const limitGigabytes = memoryPageLimitGigabytes(statusDocument || {});
    if (!statusDocument?.ready_model_id || !(modelSizeBytes > 0) || !(limitGigabytes > 0)) return null;
    return {
        modelLine: statusDocument.ready_model_id,
        aneBadge: overviewRightNowAneBadge(statusDocument),
        headline: overviewRightNowHeadline(statusDocument, formatMemoryPageGigabytes(modelSizeBytes), limitGigabytes),
        detail: overviewRightNowDetail(statusDocument, expertStatsDocument, limitGigabytes),
        split: overviewRightNowSplit(statusDocument, expertStatsDocument)
    };
}

// The speed shown and whether a reply is being written now: a reply in
// progress reports its own pace, otherwise this loaded model's last reply
// does (never the multi-model daemon session average, #3340).
function overviewRightNowSpeed(statusDocument) {
    const progress = statusDocument.progress;
    const isWriting = Boolean(statusDocument.activity) && statusDocument.activity !== "idle"
        && progress?.phase === "generation" && (progress.elapsed_ms || 0) > 0;
    if (isWriting) {
        return { isWriting: true, tokensPerSecond: ((progress.processed_tokens || 0) / progress.elapsed_ms) * 1000 };
    }
    return { isWriting: false, tokensPerSecond: memoryPageLastReplyTokensPerSecond(statusDocument) };
}

function overviewRightNowHeadline(statusDocument, modelSizeText, limitGigabytes) {
    const speed = overviewRightNowSpeed(statusDocument);
    const subject = "This " + modelSizeText + " model ";
    const limitPhrase = "inside your " + limitGigabytes + " GB limit";
    if (speed.tokensPerSecond > 0) {
        const verb = speed.isWriting ? "is answering " : "last answered ";
        return subject + verb + limitPhrase + ", at " + Math.round(speed.tokensPerSecond) + " tokens a second.";
    }
    return subject + "is loaded " + limitPhrase + ".";
}

function overviewRightNowDetail(statusDocument, expertStatsDocument, limitGigabytes) {
    const memoryServedPercent = memoryPageMemoryServedPercent(expertStatsDocument?.last_reply);
    if (memoryServedPercent !== null) {
        return memoryServedPercent + "% of what each word needs is already in memory. "
            + "The rest is read from your SSD as it goes.";
    }
    if (statusDocument.ready_model_size_bytes <= limitGigabytes * MEMORY_PAGE_BYTES_PER_GIGABYTE) {
        return "The whole model fits in your limit, so nothing has to be read from your SSD.";
    }
    return "Astronomical keeps what each word needs most in memory and reads the rest from your SSD.";
}

// How much of the model sits in memory and how much stays on the SSD, from
// the weights every step uses plus the experts kept. Null when the expert
// figures are missing, so the bar never shows a split it cannot back.
function overviewRightNowSplit(statusDocument, expertStatsDocument) {
    const modelSizeBytes = statusDocument.ready_model_size_bytes;
    const coreWeightBytes = statusDocument.mlx_memory_snapshot?.memory_ledger?.core_weight_bytes || 0;
    const residentExpertBytes = expertStatsDocument?.residency?.resident_expert_payload_bytes;
    if (!(coreWeightBytes > 0) || typeof residentExpertBytes !== "number") return null;
    const inMemoryBytes = Math.min(modelSizeBytes, coreWeightBytes + residentExpertBytes);
    const onSsdBytes = modelSizeBytes - inMemoryBytes;
    return {
        inMemoryPercent: (inMemoryBytes / modelSizeBytes) * 100,
        inMemoryText: "In memory · " + formatMemoryPageGigabytes(inMemoryBytes),
        onSsdText: "On your SSD, read as needed · " + formatMemoryPageGigabytes(onSsdBytes)
    };
}

function setOverviewRightNowText(elementId, nextText) {
    const element = document.getElementById(elementId);
    if (element && element.textContent !== nextText) {
        element.textContent = nextText;
    }
}

function renderOverviewRightNowSplit(splitPresentation) {
    const splitElement = document.getElementById("overview-right-now-split");
    if (splitElement.hidden !== !splitPresentation) { splitElement.hidden = !splitPresentation; }
    if (!splitPresentation) return;
    const memoryBar = document.getElementById("overview-right-now-memory");
    const nextWidth = splitPresentation.inMemoryPercent.toFixed(2) + "%";
    if (memoryBar.style.width !== nextWidth) { memoryBar.style.width = nextWidth; }
    setOverviewRightNowText("overview-right-now-memory-text", splitPresentation.inMemoryText);
    setOverviewRightNowText("overview-right-now-ssd-text", splitPresentation.onSsdText);
}

function renderOverviewRightNow(statusDocument, expertStatsDocument) {
    const card = document.getElementById("overview-right-now");
    if (!card) return;
    const presentation = overviewRightNowPresentation(statusDocument, expertStatsDocument);
    if (card.hidden !== !presentation) { card.hidden = !presentation; }
    if (!presentation) return;
    setOverviewRightNowText("overview-right-now-model", presentation.modelLine);
    const aneBadgeElement = document.getElementById("overview-right-now-ane-badge");
    if (aneBadgeElement) {
        const nextHidden = !presentation.aneBadge;
        const nextBadgeText = presentation.aneBadge || "";
        if (aneBadgeElement.hidden !== nextHidden) { aneBadgeElement.hidden = nextHidden; }
        if (aneBadgeElement.textContent !== nextBadgeText) { aneBadgeElement.textContent = nextBadgeText; }
    }
    setOverviewRightNowText("overview-right-now-headline", presentation.headline);
    setOverviewRightNowText("overview-right-now-detail", presentation.detail);
    renderOverviewRightNowSplit(presentation.split);
}

function wireOverviewRightNow() {
    document.getElementById("overview-right-now-copy")?.addEventListener("click", () => {
        void copyMemoryPageImage("overview-right-now-copy-feedback");
    });
}
