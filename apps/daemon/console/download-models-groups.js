// Astronomical Observatory Models page grouping: orders catalog rows (one per
// model, each named by its model ID), places each in a section, and words how a
// model runs on this Mac.
// Pure functions over catalog rows; nothing here touches the document.

// Sections in page order, one per kind of work, so every kind of model has a
// place of its own: a model that reads aloud or answers set questions is not
// "more", it does a different job. Coding models live in Chat: every one of
// them also chats, and a separate Code section split one model family across
// two lists. What sets them apart is shown as an ability, "Tuned for coding".
// Experimental builds keep a section of their own so an early build never sits
// among the everyday ones. Nothing is ever marked as leaving: a supported model
// stays, and whether to use it is the person's choice.
const DOWNLOAD_MODELS_SECTIONS = [
    { key: "chat", title: "Chat", note: "Talk, write, ask about photos and get help with code." },
    { key: "pictures", title: "Pictures", note: "Turn a description into an image." },
    { key: "voice", title: "Read aloud", note: "Read text aloud, for the terminal and other programs." },
    { key: "decisions", title: "Decisions", note: "Answer a question with one of a few set answers, for other programs. You do not chat with these." },
    { key: "search", title: "Text search", note: "Find passages that mean the same thing, for other features. You do not chat with these." },
    { key: "experimental", title: "Experimental", note: "Early preview builds." }
];
const DOWNLOAD_MODELS_SECTION_KEY_BY_ROLE = {
    chat: "chat",
    coding: "chat",
    image_generation: "pictures",
    speech: "voice",
    decision: "decisions",
    helper: "search"
};
// How a model runs on this Mac, stated factually by execution mode rather than
// judging speed. No outcome ever blocks a download: the Mac's memory size never
// prevents trying a model (#1902).
const DOWNLOAD_MODELS_FIT_COPY = {
    fits: {
        label: "In memory",
        explanation: "Runs entirely in the memory this Mac gives to models."
    },
    streams: {
        label: "Streams from SSD",
        explanation: "Runs with Astronomical SSD streaming, keeping active layers in memory and loading the rest from your SSD on demand."
    },
    slow: {
        label: "Exceeds RAM",
        explanation: "Needs more memory than this Mac gives to models and does not have an SSD streaming layout."
    },
    "over-your-limit": {
        label: "Above limit",
        explanation: "Needs more memory than the maximum you set under Settings. Raise that maximum to run it."
    }
};
const DOWNLOAD_MODELS_ABILITIES = [
    { text: "Tuned for coding", isSupported: (catalogRow) => catalogRow.role === "coding" },
    { text: "Sees images", isSupported: (catalogRow) => catalogRow.supportsVision },
    { text: "Thinks before answering", isSupported: (catalogRow) => catalogRow.supportsReasoning },
    { text: "Uses tools", isSupported: (catalogRow) => catalogRow.supportsToolCalls },
    { text: "Makes pictures", isSupported: (catalogRow) => catalogRow.supportsImageGeneration },
    { text: "Text search", isSupported: (catalogRow) => catalogRow.supportsEmbeddings },
    { text: "Answers set questions", isSupported: (catalogRow) => catalogRow.supportsDecisions },
    { text: "Reads text aloud", isSupported: (catalogRow) => catalogRow.supportsSpeech }
];
// English prose averages about three words for every four tokens; the figure
// is rounded hard because it is a feel for size, not a promise.
const DOWNLOAD_MODELS_WORDS_PER_TOKEN = 0.75;

// Experimental wins over role so an early build never appears in an everyday
// section.
function downloadModelsSectionKey(catalogRow) {
    if (catalogRow.experimental) return "experimental";
    return DOWNLOAD_MODELS_SECTION_KEY_BY_ROLE[catalogRow.role];
}

// The one name the page shows for a model: the name a downloaded copy answers
// to in chat and the terminal, else the model ID the catalog declares. The two
// are the same for a copy this page downloaded; a copy the person placed under
// another folder name keeps that name, so the page never shows a second one.
function downloadModelsRowName(catalogRow) {
    return catalogRow.requestableModelId || catalogRow.modelId;
}

// Every catalog row is one model with one name, its model ID, so the list is
// the rows themselves in page order: smallest first, so each section reads as a
// ladder from quick to heavy thinker. Array sort is stable, so equal sizes keep
// catalog order.
function downloadModelsRowsInPageOrder(catalogRows) {
    return [...catalogRows].sort(
        (smallerRow, largerRow) => smallerRow.approximateSizeBytes - largerRow.approximateSizeBytes
    );
}

// "All" and any search show every section; a chip shows its own.
function downloadModelsVisibleSectionKeys(activeFilterKey, searchQuery) {
    if (searchQuery || activeFilterKey === "all") return DOWNLOAD_MODELS_SECTIONS.map((section) => section.key);
    return [activeFilterKey];
}

// The chips the bar offers: All, then one per section that has a model, so no
// chip ever leads to an empty list.
function downloadModelsFilterChips(catalogRows) {
    const occupiedSectionKeys = new Set(catalogRows.map(downloadModelsSectionKey));
    return [{ key: "all", label: "All" }].concat(
        DOWNLOAD_MODELS_SECTIONS
            .filter((section) => occupiedSectionKeys.has(section.key))
            .map((section) => ({ key: section.key, label: section.title }))
    );
}

function downloadModelsRowMatchesQuery(catalogRow, searchQuery) {
    if (!searchQuery) return true;
    return [
        downloadModelsRowName(catalogRow), catalogRow.modelId, catalogRow.huggingfaceId, catalogRow.summary || "",
        catalogRow.description || "", catalogRow.quantizationLabel || ""
    ].join(" ").toLowerCase().includes(searchQuery);
}


// Fit compares the model's fully loaded memory with the serving ceiling, the
// limit the engine actually loads within. Equal counts as fitting because the
// ceiling is the runtime's own resident limit. Below that, a model with a
// streaming floor measured on a real engine streams experts or image components
// from the SSD; any other model still runs, with macOS paging the rest, so it is
// labelled as slow: the Mac's size never stops a model (#1902). Only a maximum
// the user set themself can hold a model back, and the label names it.
function downloadModelsFitOutcome(catalogRow, servingCeilingBytes, ceilingIsUserLimit = false) {
    if (!(servingCeilingBytes > 0)) return null;
    if (catalogRow.approximateMemoryBytes <= servingCeilingBytes) return "fits";
    const streamingFloorBytes = catalogRow.minimumMemoryBytes;
    if (streamingFloorBytes !== null && streamingFloorBytes <= servingCeilingBytes) {
        return "streams";
    }
    return ceilingIsUserLimit ? "over-your-limit" : "slow";
}

function downloadModelsFitLabel(catalogRow, servingCeilingBytes, ceilingIsUserLimit = false) {
    const fitOutcome = downloadModelsFitOutcome(catalogRow, servingCeilingBytes, ceilingIsUserLimit);
    if (fitOutcome === null) return null;
    if (fitOutcome === "fits") return downloadModelsMemoryUseText(catalogRow, servingCeilingBytes);
    return formatDownloadModelsCardSize(catalogRow.approximateMemoryBytes)
        + " · " + DOWNLOAD_MODELS_FIT_COPY[fitOutcome].label;
}

// "23.0 of 36.5 GB": the model's memory beside what this Mac gives to models,
// both in the 2^30-byte gigabytes the menu bar shows.
function downloadModelsMemoryUseText(catalogRow, servingCeilingBytes) {
    return formatDownloadModelsGigabyteCount(catalogRow.approximateMemoryBytes)
        + " of " + formatDownloadModelsCardSize(servingCeilingBytes);
}

// How much of the bar a model fills: its share of the memory when it fits, the
// whole bar when it does not (the words then say what that means).
function downloadModelsMemoryBarPercent(catalogRow, servingCeilingBytes) {
    if (!(servingCeilingBytes > 0)) return 0;
    return Math.min(100, Math.max(2, Math.round(catalogRow.approximateMemoryBytes * 100 / servingCeilingBytes)));
}

function downloadModelsAbilitiesText(catalogRow) {
    return DOWNLOAD_MODELS_ABILITIES
        .filter((ability) => ability.isSupported(catalogRow))
        .map((ability) => ability.text)
        .join(" · ");
}

// "About 200,000 words per conversation" for a 262,144-token window. Rounded
// to two significant figures; null when the model has no context window.
function downloadModelsRememberedWordsText(contextWindowTokens) {
    if (!(contextWindowTokens > 0)) return null;
    const approximateWords = contextWindowTokens * DOWNLOAD_MODELS_WORDS_PER_TOKEN;
    const roundingStep = 10 ** Math.max(0, Math.floor(Math.log10(approximateWords)) - 1);
    const roundedWords = Math.round(approximateWords / roundingStep) * roundingStep;
    return "About " + roundedWords.toLocaleString("en-US") + " words per conversation";
}

// One line under an installed model's name: what it is for, then its size.
function downloadModelsInstalledSummaryText(catalogRow) {
    const sectionTitle = DOWNLOAD_MODELS_SECTIONS
        .find((section) => section.key === downloadModelsSectionKey(catalogRow)).title;
    const summaryParts = [sectionTitle];
    if (catalogRow.role === "coding") summaryParts.push("tuned for coding");
    summaryParts.push(formatDownloadModelsCardSize(catalogRow.approximateSizeBytes));
    return summaryParts.join(" · ");
}

// Plain-language size for download decisions: one decimal in 2^30-byte
// gigabytes, the unit Apple prints on the box.
function formatDownloadModelsCardSize(approximateSizeBytes) {
    return formatDownloadModelsGigabyteCount(approximateSizeBytes) + " GB";
}

// Free disk space in whole gigabytes, rounded down so the page never promises
// room a download would not find. Tenths would change every few seconds on a
// Mac where any program is writing.
function formatDownloadModelsFreeDiskText(freeBytes) {
    return Math.floor(freeBytes / 1073741824) + " GB";
}

// The number alone, for a phrase that names the unit once ("9.2 of 21.9 GB").
function formatDownloadModelsGigabyteCount(byteCount) {
    return (byteCount / 1073741824).toFixed(1);
}

// Flat, factual capability kinds for the ungrouped Download table.
const DOWNLOAD_MODELS_FLAT_KINDS = [
    { key: "chat", label: "Chat" },
    { key: "pictures", label: "Pictures" },
    { key: "speech", label: "Speech" },
    { key: "decisions", label: "Decisions" },
    { key: "embeddings", label: "Embeddings" }
];
const DOWNLOAD_MODELS_KIND_KEY_BY_ROLE = {
    chat: "chat",
    coding: "chat",
    image_generation: "pictures",
    speech: "speech",
    decision: "decisions",
    helper: "embeddings"
};

function downloadModelsKindKey(catalogRow) {
    return DOWNLOAD_MODELS_KIND_KEY_BY_ROLE[catalogRow.role] || "chat";
}

function downloadModelsKindLabel(catalogRow) {
    const kindKey = downloadModelsKindKey(catalogRow);
    const kindEntry = DOWNLOAD_MODELS_FLAT_KINDS.find((kind) => kind.key === kindKey);
    return kindEntry ? kindEntry.label : kindKey;
}

function downloadModelsKindFilterChips(catalogRows) {
    const occupiedKeys = new Set(catalogRows.map(downloadModelsKindKey));
    return [{ key: "all", label: "All" }].concat(
        DOWNLOAD_MODELS_FLAT_KINDS.filter((kind) => occupiedKeys.has(kind.key))
    );
}

function downloadModelsPublisher(catalogRow) {
    if (typeof catalogRow.huggingfaceId !== "string") return "";
    const slashIndex = catalogRow.huggingfaceId.indexOf("/");
    return slashIndex > 0 ? catalogRow.huggingfaceId.slice(0, slashIndex) : "";
}

// Compact factual precision label for the table column; full quantization_label
// stays visible in the expanded specs row.
function downloadModelsShortPrecisionLabel(catalogRow) {
    const rawLabel = (catalogRow.quantizationLabel || "").trim();
    if (!rawLabel) return "—";
    const lowerLabel = rawLabel.toLowerCase();
    if (lowerLabel.startsWith("bf16")) return "BF16";
    if (lowerLabel.includes("32-bit float")) return "FP32";
    if (lowerLabel.includes("2-bit ternary")) return "2-bit ternary";
    if (lowerLabel.includes("mixed-precision 2/4/8") || lowerLabel.includes("mixed 2/4/8")) return "Mixed 2/4/8-bit";
    if (lowerLabel.includes("oq6e")) return "oQ6e 6/8-bit";
    const avgMatch = rawLabel.match(/([0-9]+(?:\.[0-9]+)?)\s*bits?\s*avg/i);
    if (lowerLabel.includes("optiq") && avgMatch) return "OptiQ " + avgMatch[1] + " bpw";
    if (lowerLabel.includes("optiq")) return "OptiQ 4/8-bit";
    const bitMatch = rawLabel.match(/\b(\d+)-bit\b/i);
    if (bitMatch) return bitMatch[1] + "-bit";
    return rawLabel.split(",")[0].trim();
}

// Objective, non-redundant capability tags shown beside the publisher under Model.
function downloadModelsFactualTags(catalogRow) {
    const tags = [];
    if (catalogRow.role === "coding") tags.push("Coding");
    if (downloadModelsKindKey(catalogRow) === "chat") {
        if (catalogRow.supportsVision) tags.push("Vision");
        else tags.push("Text only");
        if (catalogRow.supportsToolCalls) tags.push("Tools");
    }
    if (catalogRow.bundledDrafter === "dflash2") tags.push("DFlash2");
    else if (catalogRow.bundledDrafter === "dflash") tags.push("DFlash");
    else if (/\bmtp\b/i.test(catalogRow.modelId || "")) tags.push("MTP");
    if (/atlas/i.test(catalogRow.quantizationLabel || "")) tags.push("Atlas");
    if (catalogRow.experimental) tags.push("Experimental");
    return tags;
}

function downloadModelsCatalogTableRows(catalogRows, options) {
    const {
        activeKind = "all",
        fitsOnly = false,
        notInstalledOnly = false,
        searchQuery = "",
        sortKey = "name",
        sortAscending = true,
        servingCeilingBytes = null
    } = options || {};
    const filteredRows = catalogRows.filter((catalogRow) => {
        if (activeKind !== "all" && downloadModelsKindKey(catalogRow) !== activeKind) return false;
        if (fitsOnly && servingCeilingBytes > 0 && catalogRow.approximateMemoryBytes > servingCeilingBytes) return false;
        if (notInstalledOnly && isDownloadModelsRowOnThisMac(catalogRow)) return false;
        if (!searchQuery) return true;
        const searchableText = [
            downloadModelsRowName(catalogRow),
            catalogRow.modelId,
            catalogRow.huggingfaceId,
            downloadModelsKindLabel(catalogRow),
            catalogRow.quantizationLabel || "",
            catalogRow.upstreamLicense || "",
            catalogRow.minimumMemoryBytes !== null ? "ssd streaming" : "",
            ...downloadModelsFactualTags(catalogRow)
        ].join(" ").toLowerCase();
        return searchableText.includes(searchQuery);
    });
    const direction = sortAscending ? 1 : -1;
    return [...filteredRows].sort((leftRow, rightRow) => {
        let comparison = 0;
        if (sortKey === "ram") {
            comparison = leftRow.approximateMemoryBytes - rightRow.approximateMemoryBytes;
        } else if (sortKey === "disk") {
            comparison = leftRow.approximateSizeBytes - rightRow.approximateSizeBytes;
        } else if (sortKey === "kind") {
            comparison = downloadModelsKindLabel(leftRow).localeCompare(downloadModelsKindLabel(rightRow));
        } else if (sortKey === "precision") {
            comparison = downloadModelsShortPrecisionLabel(leftRow).localeCompare(downloadModelsShortPrecisionLabel(rightRow));
        } else {
            comparison = downloadModelsRowName(leftRow).localeCompare(
                downloadModelsRowName(rightRow), undefined, { sensitivity: "base" }
            );
        }
        return (comparison * direction)
            || downloadModelsRowName(leftRow).localeCompare(downloadModelsRowName(rightRow), undefined, { sensitivity: "base" });
    });
}
