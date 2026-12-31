// Astronomical Observatory Overview: what is running now, memory beside the
// loaded model, and totals since launch. Each part has a pure function that
// decides what to show from the daemon's documents and a small renderer that
// writes it with textContent only, never markup. Reuses neuralEnginePhaseSuffix
// from neural-engine-panel.js.

// The phases /v1/status reports. "target" is prompt processing: the worker names
// the model doing the work rather than the stage. A phase missing from this table
// shows as "Working", because an internal name means nothing on this page.
const OVERVIEW_PHASE_LABELS = new Map([
    ["preparing_prompt", "Preparing prompt"],
    ["restoring_prompt_cache", "Restoring prompt cache"],
    ["encoding_images", "Encoding images"],
    ["target", "Reading prompt"],
    ["generation_preparation", "Preparing"],
    ["generation", "Generating"],
    ["preparing", "Preparing"],
    ["encoding_prompt", "Reading prompt"],
    ["denoising", "Drawing"],
    ["decoding", "Finishing image"],
    ["encoding_image", "Saving image"],
    ["ngram_database", "N-Gram memory"],
]);
const OVERVIEW_PROMPT_PREPARATION_UNITS = new Map([
    ["restoring_prompt_cache", "blocks"],
    ["encoding_images", "images"],
]);
const OVERVIEW_IMAGE_PHASES = new Set(["preparing", "encoding_prompt", "denoising", "decoding", "encoding_image"]);

// The model advertised by /v1/models under the loaded id, kept between polls
// because limits come from the model list and the rest from /v1/status.
let overviewLoadedModelListing = null;
// The SSD prompt cache tile joins two polls: whether the astro SSD prompt cache is on and how
// big it may grow come from /v1/status (the worker reports a zero maximum
// while no model is loaded), and use and hit rate from /v1/ssd-prompt-cache/stats.
let overviewAstroSsdPromptCacheSetting = null;
let overviewAstroSsdPromptCacheStats = null;

function formatOverviewSeconds(elapsedMilliseconds) {
    return (elapsedMilliseconds / 1000).toFixed(1) + " s";
}

// Pure reconciliation of MLX memory ownership segments against a ceiling, in
// the order the bar draws them. A null snapshot is an all-zero measurement.
function reconciledMlxMemorySegmentBytes(mlxMemorySnapshot, mlxMemoryCeilingBytes) {
    if (!mlxMemorySnapshot) {
        return {
            activeMemoryBytes: 0,
            expertBytes: 0,
            modelCoreBytes: 0,
            contextStateBytes: 0,
            runtimeWorkBytes: 0,
            availableBytes: Math.max(0, mlxMemoryCeilingBytes || 0)
        };
    }
    const activeMemoryBytes = mlxMemorySnapshot.active_memory_bytes || 0;
    const expertBytes = Math.min(mlxMemorySnapshot.expert_payload_bytes || 0, activeMemoryBytes);
    const activeAfterExperts = Math.max(0, activeMemoryBytes - expertBytes);
    const modelCoreBytes = Math.min(mlxMemorySnapshot.model_core_payload_bytes || 0, activeAfterExperts);
    const activeAfterModelCore = Math.max(0, activeAfterExperts - modelCoreBytes);
    const contextStateBytes = Math.min(mlxMemorySnapshot.context_state_payload_bytes || 0, activeAfterModelCore);
    return {
        activeMemoryBytes,
        expertBytes,
        modelCoreBytes,
        contextStateBytes,
        runtimeWorkBytes: Math.max(0, activeAfterModelCore - contextStateBytes),
        availableBytes: Math.max(0, mlxMemoryCeilingBytes - activeMemoryBytes)
    };
}

function memoryPressurePresentationForState(memoryPressureState) {
    switch (memoryPressureState) {
    case "normal":
        return { state: "normal", title: "Normal" };
    case "warning":
        return { state: "warning", title: "Warning" };
    case "critical":
        return { state: "critical", title: "Critical" };
    default:
        return { state: "unavailable", title: "Unavailable" };
    }
}

// What the band at the top says: a state, the model, a progress fraction, one
// line of detail in the work's own units, and when an idle model unloads.
function overviewNowPresentation(statusDocument) {
    if (!statusDocument) {
        return { state: "unavailable", stateLabel: "Unavailable", modelTitle: "The local server is not answering",
            fillPercent: 0, detail: "Observatory retries every second.", unloadText: "" };
    }
    const modelTitle = statusDocument.ready_model_id || "No model loaded";
    const progress = statusDocument.progress;
    // A swap keeps the old model ready while the new one loads, and cold
    // Neural Engine bucket compilation reports through model_load_in_flight, so
    // an in-flight load or compilation overrides the idle/working fallback.
    const loadInFlight = statusDocument.model_load_in_flight;
    if (statusDocument.status === "unloading") {
        return overviewUnloadingPresentation(statusDocument);
    }
    if (statusDocument.status === "loading" || loadInFlight) {
        return overviewLoadInFlightPresentation(loadInFlight, modelTitle);
    }
    if (progress) {
        return overviewWorkingPresentation(statusDocument, progress, modelTitle);
    }
    if (statusDocument.status === "unavailable") {
        return { state: "unavailable", stateLabel: "Unavailable", modelTitle, fillPercent: 0,
            detail: "The model worker is not running; Astronomical restarts it.", unloadText: "" };
    }
    if (!statusDocument.ready_model_id) {
        return { state: "idle", stateLabel: "Idle", modelTitle, fillPercent: 0,
            detail: "The next request loads the model it asks for.", unloadText: "" };
    }
    return { state: "idle", stateLabel: "Idle", modelTitle, fillPercent: 0,
        detail: "Ready for the next request.", unloadText: overviewUnloadText(statusDocument.idle_model_unload) };
}

function overviewUnloadingPresentation(statusDocument) {
    const unloadingModelId = statusDocument.unloading_model_id || statusDocument.ready_model_id;
    const modelTitle = unloadingModelId || "No model loaded";
    return {
        state: "unloading", stateLabel: "Unloading", modelTitle, fillPercent: 0,
        detail: "Freeing the model from memory.", unloadText: ""
    };
}

function overviewLoadInFlightPresentation(loadInFlight, fallbackModelTitle) {
    const isCompiling = loadInFlight?.stage === "compiling_neural_engine";
    const stateLabel = isCompiling ? "Compiling" : "Loading";
    const engine = isCompiling ? "ane" : "";
    const modelTitle = loadInFlight?.model_id || fallbackModelTitle;
    const totalUnits = loadInFlight?.total_units || 0;
    const completedUnits = Math.min(Math.max(loadInFlight?.completed_units || 0, 0), totalUnits);
    const fillPercent = totalUnits > 0 ? Math.min(100, (completedUnits / totalUnits) * 100) : 0;
    const baseDetail = !loadInFlight
        ? "Starting the model worker."
        : isCompiling
            ? "Compiling for Neural Engine"
            : "Loading the model into memory.";
    if (totalUnits > 0) {
        const percentage = Math.floor(fillPercent);
        const elapsedSuffix = typeof loadInFlight.elapsed_millis === "number"
            ? " · " + formatOverviewSeconds(loadInFlight.elapsed_millis) : "";
        return {
            state: "loading", stateLabel, engine, modelTitle, fillPercent, isIndeterminate: false,
            detail: (isCompiling ? "Compiling for Neural Engine · " : "Loading · ")
                + percentage + "% (" + completedUnits + " / " + totalUnits + ")" + elapsedSuffix,
            unloadText: ""
        };
    }
    return {
        state: "loading", stateLabel, engine, modelTitle, fillPercent: 0,
        isIndeterminate: isCompiling,
        detail: baseDetail, unloadText: ""
    };
}

// Minutes read better than "Unloads in 1742 s" once the span is long.
function overviewUnloadText(idleModelUnload) {
    if (!idleModelUnload) return "";
    if (!idleModelUnload.after_seconds) return "Stays loaded";
    const remainingSeconds = idleModelUnload.remaining_seconds;
    if (typeof remainingSeconds !== "number") return "";
    if (remainingSeconds === 0) return "Unloading now";
    if (remainingSeconds >= 120) return "Unloads in " + Math.ceil(remainingSeconds / 60) + " min";
    return "Unloads in " + remainingSeconds + " s";
}

function overviewWorkingPresentation(statusDocument, progress, modelTitle) {
    const isAneVisionEncoding = progress.phase === "encoding_images" && Boolean(statusDocument.neural_engine_vision);
    const isAneVisionCompiling = isAneVisionEncoding && statusDocument.neural_engine_vision.state === "compiling";
    const basePhaseLabel = isAneVisionEncoding
        ? (isAneVisionCompiling
            ? "Compiling vision · Neural Engine"
            : "Encoding images · Neural Engine")
        : (OVERVIEW_PHASE_LABELS.get(progress.phase) || "Working");
    const stateLabel = basePhaseLabel
        + (progress.phase === "target" && typeof neuralEnginePhaseSuffix === "function"
            ? neuralEnginePhaseSuffix(statusDocument) : "");
    const engine = isAneVisionEncoding ? "ane" : "";
    const elapsedMilliseconds = progress.elapsed_ms || 0;
    if (isAneVisionCompiling) {
        const activeBucket = statusDocument.neural_engine_vision.active_bucket_patches;
        const bucketDetail = typeof activeBucket === "number" && activeBucket > 0
            ? "Compiling " + activeBucket.toLocaleString() + "p bucket (one-time per size)"
            : "Compiling vision bucket (one-time)";
        return {
            state: "working", stateLabel, engine, modelTitle, fillPercent: 0, isIndeterminate: true,
            detail: bucketDetail + " · " + formatOverviewSeconds(elapsedMilliseconds),
            unloadText: ""
        };
    }
    if (progress.phase === "preparing_prompt" || OVERVIEW_PROMPT_PREPARATION_UNITS.has(progress.phase)) {
        const completedSteps = progress.completed_steps || 0;
        const totalSteps = progress.total_steps || 0;
        const unitNoun = OVERVIEW_PROMPT_PREPARATION_UNITS.get(progress.phase);
        const unitDetail = totalSteps > 0 && unitNoun
            ? completedSteps + " of " + totalSteps + " " + unitNoun + " · "
            : "";
        return { state: "working", stateLabel, engine, modelTitle,
            fillPercent: totalSteps > 0 ? Math.min(100, (completedSteps / totalSteps) * 100) : 0,
            detail: unitDetail + formatOverviewSeconds(elapsedMilliseconds),
            unloadText: "" };
    }
    if (progress.phase === "ngram_database") {
        const completedSteps = progress.completed_steps || 0;
        const totalSteps = progress.total_steps || 0;
        const ngramModelTitle = progress.model_id || modelTitle;
        const ngramLabel = progress.operation || stateLabel;
        const detailPrefix = progress.detail ? (progress.detail + " · ") : "";
        return { state: "working", stateLabel: ngramLabel, modelTitle: ngramModelTitle,
            fillPercent: totalSteps > 0 ? Math.min(100, (completedSteps / totalSteps) * 100) : 0,
            detail: detailPrefix + formatOverviewSeconds(elapsedMilliseconds),
            unloadText: "" };
    }
    if (OVERVIEW_IMAGE_PHASES.has(progress.phase)) {
        const completedSteps = progress.completed_steps || 0;
        const totalSteps = progress.total_steps || 0;
        return { state: "working", stateLabel, modelTitle,
            fillPercent: totalSteps > 0 ? Math.min(100, (completedSteps / totalSteps) * 100) : 0,
            detail: (totalSteps > 0 ? "Step " + completedSteps + " of " + totalSteps + " · " : "")
                + formatOverviewSeconds(elapsedMilliseconds),
            unloadText: "" };
    }
    if (progress.phase === "generation_preparation") {
        return { state: "working", stateLabel, modelTitle, fillPercent: 0,
            detail: "Getting ready to write · " + formatOverviewSeconds(elapsedMilliseconds), unloadText: "" };
    }
    const processedTokens = progress.processed_tokens || 0;
    const totalTokens = progress.total_tokens || 0;
    const tokensPerSecond = elapsedMilliseconds > 0 ? (processedTokens / elapsedMilliseconds) * 1000 : 0;
    const speedAndTime = " · " + Math.round(tokensPerSecond) + " tok/s · " + formatOverviewSeconds(elapsedMilliseconds);
    if (progress.phase === "generation") {
        // When a ceiling is set, show it as a limit rather than a target (most
        // replies end well before it). When unbounded (totalTokens === 0),
        // omit the ceiling altogether; the bar stays empty either way.
        const ceilingText = totalTokens > 0 ? " · up to " + totalTokens.toLocaleString() : "";
        return { state: "working", stateLabel, modelTitle, fillPercent: 0,
            detail: processedTokens.toLocaleString() + " tokens written" + ceilingText + speedAndTime,
            unloadText: "" };
    }
    // A single-group prompt read one layer at a time finishes no token until
    // its last layer, so while processedTokens is still 0 the bar follows the
    // layers done. Multi-group prefills report monotonic token progress instead.
    const totalLayers = progress.total_layers || 0;
    if (totalLayers > 0 && processedTokens === 0 && totalTokens > 0) {
        // Multiplied before dividing so a whole percentage stays whole.
        const layerPercent = Math.min(100, ((progress.completed_layers || 0) * 100) / totalLayers);
        return { state: "working", stateLabel, modelTitle, fillPercent: layerPercent,
            detail: Math.floor(layerPercent) + "% · " + totalTokens.toLocaleString() + " prompt tokens · "
                + formatOverviewSeconds(elapsedMilliseconds),
            unloadText: "" };
    }
    return { state: "working", stateLabel, modelTitle,
        fillPercent: totalTokens > 0 ? Math.min(100, (processedTokens / totalTokens) * 100) : 0,
        detail: processedTokens.toLocaleString() + " of " + totalTokens.toLocaleString() + " prompt tokens read" + speedAndTime,
        unloadText: "" };
}

// Rewrites only text that changed, so assistive technology announcing a status
// element does not repeat identical words every poll and unchanged polls avoid
// redundant DOM mutations.
function setOverviewText(elementId, nextText) {
    const element = document.getElementById(elementId);
    if (element && element.textContent !== nextText) element.textContent = nextText;
}

function setOverviewWidth(elementId, nextWidth) {
    const element = document.getElementById(elementId);
    if (element && element.style.width !== nextWidth) element.style.width = nextWidth;
}

function setOverviewDataset(element, key, nextValue) {
    if (element && element.dataset[key] !== nextValue) element.dataset[key] = nextValue;
}

function renderOverviewNow(statusDocument) {
    const nowPresentation = overviewNowPresentation(statusDocument);
    const stateElement = document.getElementById("overview-now-state");
    const fillElement = document.getElementById("overview-now-fill");
    const nextEngine = nowPresentation.engine || "";
    const isIndeterminate = Boolean(nowPresentation.isIndeterminate);
    setOverviewText("overview-now-state", nowPresentation.stateLabel);
    setOverviewDataset(stateElement, "state", nowPresentation.state);
    setOverviewDataset(stateElement, "engine", nextEngine);
    setOverviewText("overview-now-model", nowPresentation.modelTitle);
    setOverviewText("overview-now-unload", nowPresentation.unloadText);
    setOverviewDataset(fillElement, "indeterminate", isIndeterminate ? "true" : "");
    setOverviewWidth("overview-now-fill", isIndeterminate ? "" : nowPresentation.fillPercent.toFixed(1) + "%");
    setOverviewDataset(fillElement, "engine", nextEngine);
    setOverviewText("overview-now-detail", nowPresentation.detail);
}

// One decimal is enough at a glance; the gigabyte is Apple's 2^30 bytes.
function formatOverviewGigabytes(byteCount) {
    return (byteCount / 1073741824).toFixed(1) + " GB";
}

const OVERVIEW_MEMORY_PARTS = [
    { key: "experts", segmentBytes: "expertBytes" },
    { key: "model-core", segmentBytes: "modelCoreBytes" },
    { key: "context-state", segmentBytes: "contextStateBytes" },
    { key: "runtime-work", segmentBytes: "runtimeWorkBytes" }
];

function renderOverviewMemory(statusDocument) {
    const ceilingBytes = statusDocument.mlx_memory_ceiling_bytes || 0;
    const segmentBytes = reconciledMlxMemorySegmentBytes(statusDocument.mlx_memory_snapshot, ceilingBytes);
    setOverviewText("overview-memory-used", formatOverviewGigabytes(segmentBytes.activeMemoryBytes));
    setOverviewText("overview-memory-ceiling", "of " + formatOverviewGigabytes(ceilingBytes) + " ceiling");
    for (const memoryPart of OVERVIEW_MEMORY_PARTS) {
        const partBytes = segmentBytes[memoryPart.segmentBytes];
        const widthPercent = ceilingBytes > 0 ? Math.min(100, (partBytes / ceilingBytes) * 100) : 0;
        setOverviewWidth("overview-memory-seg-" + memoryPart.key, widthPercent.toFixed(1) + "%");
        setOverviewText("overview-memory-" + memoryPart.key, formatOverviewGigabytes(partBytes));
    }
    setOverviewText("overview-memory-free", formatOverviewGigabytes(segmentBytes.availableBytes));
    const isWorking = Boolean(statusDocument.activity) && statusDocument.activity !== "idle";
    renderOverviewMemoryLimit(statusDocument.mlx_memory_snapshot, isWorking);
}

// How the memory limit is divided, from the accounts of the engine's memory
// ledger. Every byte of the limit belongs to exactly one part, so the parts
// add up to the limit unless the limit is too small for the step in hand.
const OVERVIEW_LIMIT_PARTS = [
    { key: "fixed", accountBytes: (memoryLedger) => (memoryLedger.core_weight_bytes || 0) + (memoryLedger.neural_engine_wired_bytes || 0) },
    { key: "conversation", accountBytes: (memoryLedger) => memoryLedger.context_bytes },
    { key: "working", accountBytes: (memoryLedger) => (memoryLedger.mlx_working_buffer_bytes || 0) + (memoryLedger.mlx_buffer_cache_bytes || 0) + (memoryLedger.lease_bytes || 0) },
    { key: "reading", accountBytes: (memoryLedger) => memoryLedger.stream_slot_bytes },
    { key: "margin", accountBytes: (memoryLedger) => memoryLedger.margin_bytes },
    { key: "system", accountBytes: (memoryLedger) => memoryLedger.system_wired_reserve_bytes },
    { key: "rest", accountBytes: (memoryLedger) => memoryLedger.kept_weight_capacity_bytes },
    { key: "spare", accountBytes: (memoryLedger) => memoryLedger.unassigned_bytes }
];
const OVERVIEW_BYTES_PER_MEGABYTE = 1048576;

function formatOverviewMemoryDifference(byteCount) {
    if (byteCount < OVERVIEW_BYTES_PER_MEGABYTE) return "less than 1 MB";
    if (byteCount < 1024 * OVERVIEW_BYTES_PER_MEGABYTE) return Math.round(byteCount / OVERVIEW_BYTES_PER_MEGABYTE) + " MB";
    return formatOverviewGigabytes(byteCount);
}

function overviewMemoryLimitNote(memoryLedger) {
    if ((memoryLedger.shortfall_bytes || 0) > 0) {
        return "Your limit is " + formatOverviewMemoryDifference(memoryLedger.shortfall_bytes)
            + " too small to keep any of the rest of the model, so all of it is read from the SSD.";
    }
    if (!(memoryLedger.observed_step_count > 0)) return "Nothing has run yet, so nothing has been checked.";
    return "Checked against the graphics system after every step. Largest difference seen: "
        + formatOverviewMemoryDifference(memoryLedger.largest_unaccounted_bytes || 0) + ".";
}

// The engine reports its accounts after each step of work, so between
// requests the figures are those of the last step, and the title says so.
function overviewMemoryLimitTitle(isWorking) {
    return isWorking ? "How your limit is divided" : "How your limit was divided at the last step";
}

function overviewMemoryLimitPresentation(mlxMemorySnapshot, isWorking) {
    const memoryLedger = mlxMemorySnapshot?.memory_ledger;
    if (!memoryLedger || !(memoryLedger.limit_bytes > 0)) {
        return { isAvailable: false, title: "", parts: [], note: "" };
    }
    const parts = OVERVIEW_LIMIT_PARTS.map((limitPart) => {
        const partBytes = limitPart.accountBytes(memoryLedger) || 0;
        return {
            key: limitPart.key,
            text: formatOverviewGigabytes(partBytes),
            widthPercent: Math.min(100, (partBytes / memoryLedger.limit_bytes) * 100)
        };
    });
    if ((memoryLedger.neural_engine_wired_bytes || 0) > 0) {
        parts.find((part) => part.key === "fixed").text += " · includes "
            + formatOverviewGigabytes(memoryLedger.neural_engine_wired_bytes) + " Neural Engine";
    }
    // Until one step has been measured the engine holds everything that is
    // left for the unknown, and says so instead of showing a guess as a fact.
    if (memoryLedger.mlx_working_buffers_are_measured === false) {
        parts.find((part) => part.key === "working").text += " · held until a step is measured";
    }
    // macOS slows the graphics chip once too much memory is pinned across
    // the whole Mac, so the engine gives some of the limit back; the row says
    // why the rest of the model got less than the limit allows.
    if ((memoryLedger.system_wired_reserve_bytes || 0) > 0) {
        parts.find((part) => part.key === "system").text += " · keeps replies fast";
    }
    parts.find((part) => part.key === "rest").text += " · "
        + formatOverviewGigabytes(memoryLedger.held_kept_weight_bytes || 0) + " in use";
    return {
        isAvailable: true,
        title: overviewMemoryLimitTitle(isWorking),
        parts,
        note: overviewMemoryLimitNote(memoryLedger)
    };
}

function renderOverviewMemoryLimit(mlxMemorySnapshot, isWorking) {
    const limitPresentation = overviewMemoryLimitPresentation(mlxMemorySnapshot, isWorking);
    const limitSection = document.getElementById("overview-memory-limit");
    if (limitSection.hidden !== !limitPresentation.isAvailable) {
        limitSection.hidden = !limitPresentation.isAvailable;
    }
    setOverviewText("overview-memory-limit-title", limitPresentation.title);
    for (const limitPart of limitPresentation.parts) {
        setOverviewWidth("overview-memory-limit-seg-" + limitPart.key, limitPart.widthPercent.toFixed(1) + "%");
        setOverviewText("overview-memory-limit-" + limitPart.key, limitPart.text);
    }
    setOverviewText("overview-memory-limit-note", limitPresentation.note);
}

function renderOverviewMemoryPressure(memoryPressureState) {
    const pressurePresentation = memoryPressurePresentationForState(memoryPressureState);
    setOverviewText("overview-memory-pressure", "macOS pressure: " + pressurePresentation.title.toLowerCase());
    setOverviewDataset(document.getElementById("overview-memory-pressure"), "pressureState", pressurePresentation.state);
}

// Switches unit by the rounded value, so 999,500 reads "1M", not "1000K".
function formatOverviewContextTokens(tokenCount) {
    if (Math.round(tokenCount / 1_000) >= 1_000) return Math.round(tokenCount / 1_000_000) + "M tokens";
    if (tokenCount >= 1_000) return Math.round(tokenCount / 1_000) + "K tokens";
    return tokenCount + " tokens";
}

function overviewModelKind(modelListing) {
    const supportedEndpoints = modelListing?.supported_endpoints || [];
    if (supportedEndpoints.includes("/v1/images/generations")) return "Image generation";
    if (supportedEndpoints.includes("/v1/embeddings")) return "Embeddings";
    if (supportedEndpoints.includes("/v1/systemone")) return "Decisions";
    return supportedEndpoints.length > 0 ? "Chat" : null;
}

// Only the facts that apply to the loaded kind of model: an image model has no
// context window, so it gets no "—" row for one. Empty when nothing is loaded.
function overviewModelFacts(statusDocument, modelListing, expertPlacement) {
    if (!statusDocument || !statusDocument.ready_model_id) return [];
    const modelFacts = [];
    const modelKind = overviewModelKind(modelListing);
    if (modelKind) modelFacts.push({ label: "Kind", value: modelKind });
    if (modelListing?.context_window) {
        modelFacts.push({ label: "Context", value: formatOverviewContextTokens(modelListing.context_window) });
    }
    if (modelKind === "Chat") {
        const readsImages = (modelListing.input_modalities || []).includes("image");
        modelFacts.push({ label: "Reads", value: readsImages ? "Text and images" : "Text" });
    }
    if (statusDocument.neural_engine_vision) {
        const vision = statusDocument.neural_engine_vision;
        const savedGb = ((vision.gpu_memory_saved_bytes || 0) / 1073741824).toFixed(2) + " GB";
        modelFacts.push({
            label: "Vision",
            value: "Apple Neural Engine (" + vision.layer_count + " layers · " + savedGb + " off GPU)"
        });
    }
    if (typeof statusDocument.ready_model_size_bytes === "number") {
        modelFacts.push({ label: "On disk", value: formatOverviewGigabytes(statusDocument.ready_model_size_bytes) });
    }
    // The placement sentence says where the experts sit ("40 layers in RAM",
    // "11.30 GB on SSD"), so the label names the place rather than claiming
    // "In memory" beside a figure that is on the SSD.
    if (expertPlacement?.stockSentence) modelFacts.push({ label: "Where it is", value: expertPlacement.stockSentence });
    if (expertPlacement?.replySentence) modelFacts.push({ label: "Experts", value: expertPlacement.replySentence });
    const parallelSlotsSummary = formatOverviewParallelSlots(statusDocument.parallel_slots);
    if (parallelSlotsSummary) modelFacts.push({ label: "Parallel requests", value: parallelSlotsSummary });
    return modelFacts;
}

function formatOverviewParallelSlots(parallelSlots) {
    if (!parallelSlots || !(parallelSlots.admitted_slots >= 1)) return null;
    const admitted = Number(parallelSlots.admitted_slots);
    const active = Number(parallelSlots.active_slots) || 0;
    const decoding = Number(parallelSlots.decoding_slots) || 0;
    const prefilling = Number(parallelSlots.prefilling_slots) || 0;
    const parts = [admitted === 1 ? "1 slot" : admitted + " slots"];
    if (active > 0) {
        const phaseBreakdown = decoding > 0 && prefilling > 0
            ? " (" + decoding + " writing, " + prefilling + " reading)"
            : "";
        parts.push(active + " active" + phaseBreakdown);
    } else if (parallelSlots.clamp_reason) {
        parts.push(parallelSlots.clamp_reason);
    }
    if (parallelSlots.protected_slot_zero_tokens > 0) {
        parts.push("slot 0 protected (" + formatOverviewContextTokens(parallelSlots.protected_slot_zero_tokens) + ")");
    }
    return parts.join(" · ");
}

function rememberOverviewLoadedModelListing(modelListing) {
    overviewLoadedModelListing = modelListing;
}

const renderedOverviewModelSignatures = new WeakMap();

function renderOverviewModel(statusDocument, expertPlacement) {
    const listingForLoadedModel = overviewLoadedModelListing
        && overviewLoadedModelListing.id === statusDocument?.ready_model_id ? overviewLoadedModelListing : null;
    const modelFacts = overviewModelFacts(statusDocument, listingForLoadedModel, expertPlacement);
    const factList = document.getElementById("overview-model-facts");
    const emptyNotice = document.getElementById("overview-model-empty");
    const hasFacts = modelFacts.length > 0;
    const nextSignature = JSON.stringify(modelFacts);
    if (renderedOverviewModelSignatures.get(factList) === nextSignature
        && factList.hidden === !hasFacts
        && (!emptyNotice || emptyNotice.hidden === hasFacts)) {
        return;
    }
    renderedOverviewModelSignatures.set(factList, nextSignature);
    const factRows = [];
    for (const modelFact of modelFacts) {
        const factLabel = document.createElement("dt");
        factLabel.textContent = modelFact.label;
        const factValue = document.createElement("dd");
        factValue.textContent = modelFact.value;
        factRows.push(factLabel, factValue);
    }
    factList.replaceChildren(...factRows);
    factList.hidden = !hasFacts;
    if (emptyNotice) { emptyNotice.hidden = hasFacts; }
}

// The two reuse figures measure different things, so each says which: prompt
// tokens the loaded model kept in memory, and prompts found in the astro SSD prompt cache.
function overviewSessionPresentation(servingSession) {
    const completedRequestCount = servingSession?.completed_request_count || 0;
    const averageTokensPerSecond = servingSession?.average_generation_tok_per_second || 0;
    const totalPromptTokens = servingSession?.total_prompt_token_count || 0;
    const reusedPromptTokens = Math.min(servingSession?.total_reused_prompt_token_count || 0, totalPromptTokens);
    return {
        requests: completedRequestCount.toLocaleString(),
        speed: averageTokensPerSecond > 0 ? Math.round(averageTokensPerSecond) + " tok/s" : "—",
        memoryReuse: totalPromptTokens > 0 ? Math.round((reusedPromptTokens / totalPromptTokens) * 100) + "%" : "—",
        memoryReuseHint: totalPromptTokens > 0
            ? reusedPromptTokens.toLocaleString() + " of " + totalPromptTokens.toLocaleString() + " prompt tokens"
            : "No prompts yet"
    };
}

function renderOverviewSession(statusDocument) {
    overviewAstroSsdPromptCacheSetting = statusDocument.configuration?.astro_ssd_prompt_cache || null;
    renderOverviewAstroSsdPromptCacheTile();
    const sessionPresentation = overviewSessionPresentation(statusDocument.serving_session);
    setOverviewText("overview-session-requests", sessionPresentation.requests);
    setOverviewText("overview-session-speed", sessionPresentation.speed);
    setOverviewText("overview-session-memory-reuse", sessionPresentation.memoryReuse);
    setOverviewText("overview-session-memory-reuse-hint", sessionPresentation.memoryReuseHint);
}

function overviewAstroSsdPromptCachePresentation(astroSsdPromptCacheSetting, astroSsdPromptCacheStatsDocument) {
    if (!astroSsdPromptCacheSetting) return { usage: "—", hint: "" };
    // Effective values stay null until the worker acknowledges its settings;
    // the configured value, then the default, stands in until then.
    const enabledSetting = astroSsdPromptCacheSetting.enabled || {};
    const isEnabled = enabledSetting.effective ?? enabledSetting.configured ?? enabledSetting.default;
    if (isEnabled === false) {
        return { usage: "Off", hint: "Turned off in Configuration" };
    }
    const capacitySetting = astroSsdPromptCacheSetting.capacity_bytes || {};
    const capacityBytes = capacitySetting.effective ?? capacitySetting.configured ?? capacitySetting.default ?? 0;
    const usedBytes = astroSsdPromptCacheStatsDocument?.astro_ssd_prompt_cache_total_size_bytes || 0;
    const promptLookups = (astroSsdPromptCacheStatsDocument?.astro_ssd_prompt_cache_hits || 0)
        + (astroSsdPromptCacheStatsDocument?.astro_ssd_prompt_cache_misses || 0);
    return {
        usage: formatOverviewGigabytes(usedBytes) + " of " + formatOverviewGigabytes(capacityBytes),
        hint: promptLookups > 0
            ? Math.round((astroSsdPromptCacheStatsDocument.astro_ssd_prompt_cache_hit_rate || 0) * 100) + "% of prompts found there"
            : "No prompts looked up yet"
    };
}

function renderOverviewAstroSsdPromptCacheTile() {
    const astroSsdPromptCachePresentation = overviewAstroSsdPromptCachePresentation(overviewAstroSsdPromptCacheSetting, overviewAstroSsdPromptCacheStats);
    setOverviewText("overview-session-astro-ssd-prompt-cache", astroSsdPromptCachePresentation.usage);
    setOverviewText("overview-session-astro-ssd-prompt-cache-hint", astroSsdPromptCachePresentation.hint);
}

function renderOverviewAstroSsdPromptCache(astroSsdPromptCacheStatsDocument) {
    overviewAstroSsdPromptCacheStats = astroSsdPromptCacheStatsDocument;
    renderOverviewAstroSsdPromptCacheTile();
}
