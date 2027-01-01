// Astronomical Observatory Models page coordinator (the page's route and files
// keep their earlier name, download-models).
// Owns the one-shot catalog fetch, download state polling, search/filter state,
// and the rendering call into download-models-render.js. Catalog values enter the
// document only through textContent and created elements.

const LIBRARY_CATALOG_URL = "/v1/library/catalog";
const LIBRARY_DOWNLOAD_URL = "/v1/library/download";
// A local immutable endpoint should resolve promptly; the bound prevents a stale
// loading state when a daemon connection is interrupted without an immediate
// fetch error.
const LIBRARY_CATALOG_TIMEOUT_MILLIS = 10_000;
const DOWNLOAD_MODELS_STATUS_URL = "/v1/status";
// Schema 7 drops the quantization label: the Precision column is gone, and the
// quantization a model carries is read from its model ID. Schema 6 dropped the
// summary and the description prose, and schema 5 had already taken the display
// name, short name and version label; a row is one model, named by its model ID.
const LIBRARY_CATALOG_SCHEMA_VERSION = 7;
const DOWNLOAD_MODELS_ROLES = ["chat", "coding", "image_generation", "helper", "decision", "speech"];

let downloadModelsCatalogLoadPromise = null;
let downloadModelsCatalogDocument = null;
let downloadModelsCurrentDownload = { state: "idle" };
// Fingerprint and outcome of the last full catalog render; the 1s poll skips
// re-rendering when nothing changed (see renderDownloadModelsCatalogDocument).
let downloadModelsRenderedStateFingerprint = null;
let downloadModelsRenderedStructuralFingerprint = null;
let downloadModelsRenderedStateOutcome = "unavailable";
let downloadModelsLastModelsPageSignature = null;
let downloadModelsPollingTimer = null;
let downloadModelsRefreshPromise = null;
let downloadModelsProgressSample = null;
let downloadModelsMeasuredBytesPerSecond = null;
// What the Download catalog table shows: search query, kind filter, checkboxes, and sort.
let downloadModelsSearchQuery = "";
let downloadModelsActiveFilter = "all";
let downloadModelsFitsOnly = false;
let downloadModelsNotInstalledOnly = false;
let downloadModelsSortKey = "name";
let downloadModelsSortAscending = true;
// The model whose inline specs row is open, by its model ID, or null.
let downloadModelsExpandedModelId = null;
// Kept for backwards compatibility with any caller; flat catalog no longer folds builds.
let downloadModelsUnfoldedLeadIds = [];
// Tracks installed model names to refresh the Models page table and drawer when downloads finish or removals occur.
let downloadModelsLastInstalledSignature = null;
// Serving memory ceiling from /v1/status: the limit the engine loads models
// within, which can sit below the machine's RAM when the user configured a lower
// maximum. Null means unknown, and the cards then show no fit label rather than a guess.
let downloadModelsServingCeilingBytes = null;
// True when the user set a maximum below what this Mac allows. A model that
// cannot fit under such a limit is held back by the user's own choice, so its
// label says so instead of promising it will merely run slowly.
let downloadModelsCeilingIsUserLimit = false;
let downloadModelsServingCeilingReadAtMillis = 0;
const DOWNLOAD_MODELS_CEILING_REFRESH_MILLIS = 30_000;

function wireDownloadModelsCatalog() {
    if (downloadModelsCatalogLoadPromise !== null) {
        return downloadModelsCatalogLoadPromise;
    }
    const catalogContainer = document.getElementById("download-models-catalog");
    if (!catalogContainer) {
        return Promise.resolve("unavailable");
    }
    wireDownloadModelsControls();
    wireDownloadModelsSelectionGuard(catalogContainer);
    wireDownloadModelsMenuDismissal();
    if (typeof window !== "undefined" && window.location) {
        downloadModelsLinkedModelId = readDownloadModelsLinkedModelId(window.location.search);
    }
    downloadModelsCatalogLoadPromise = loadDownloadModelsCatalog(catalogContainer);
    if (typeof setInterval === "function" && downloadModelsPollingTimer === null) {
        downloadModelsPollingTimer = setInterval(refreshDownloadModelsDownloadState, 1_000);
    }
    return downloadModelsCatalogLoadPromise;
}

function wireDownloadModelsControls() {
    const searchInput = document.getElementById("download-models-search");
    if (searchInput) {
        searchInput.addEventListener("input", () => {
            downloadModelsSearchQuery = searchInput.value.trim().toLowerCase();
            renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument);
        });
    }
}

async function loadDownloadModelsCatalog(
    catalogContainer,
    catalogTimeoutMillis = LIBRARY_CATALOG_TIMEOUT_MILLIS
) {
    const catalogAbortController = new AbortController();
    const catalogTimeout = setTimeout(
        () => catalogAbortController.abort(),
        catalogTimeoutMillis
    );
    try {
        const catalogResponse = await fetch(
            LIBRARY_CATALOG_URL,
            { signal: catalogAbortController.signal }
        );
        if (!catalogResponse.ok) {
            return renderDownloadModelsUnavailableState(catalogContainer);
        }
        const catalogDocument = await catalogResponse.json();
        downloadModelsCatalogDocument = catalogDocument;
        await refreshDownloadModelsServingCeiling();
        downloadModelsServingCeilingReadAtMillis = Date.now();
        return renderDownloadModelsCatalogDocument(catalogDocument, catalogContainer);
    } catch {
        return renderDownloadModelsUnavailableState(catalogContainer);
    } finally {
        clearTimeout(catalogTimeout);
    }
}

function renderDownloadModelsCatalogDocument(catalogDocument, catalogContainer) {
    const resolvedCatalogContainer = catalogContainer
        || document.getElementById("download-models-catalog");
    if (!resolvedCatalogContainer) {
        return "unavailable";
    }
    // The 1s download poll re-enters this function every tick; when no render
    // input moved, skip the rebuild so in-progress text selection and focus
    // survive (replacing nodes cuts selections out from under an active drag).
    const renderStateFingerprint = downloadModelsFullRenderFingerprint(catalogDocument);
    const structuralFingerprint = downloadModelsStructuralRenderFingerprint(catalogDocument);
    if (renderStateFingerprint === downloadModelsRenderedStateFingerprint) {
        return downloadModelsRenderedStateOutcome;
    }
    // When only live download progress bytes/rate or free-disk GB changed,
    // patch those labels in place instead of replacing #download-models-catalog.
    if (downloadModelsRenderedStateOutcome === "ready"
        && structuralFingerprint === downloadModelsRenderedStructuralFingerprint) {
        updateDownloadModelsLiveMetricsInPlace(resolvedCatalogContainer);
        downloadModelsRenderedStateFingerprint = renderStateFingerprint;
        return downloadModelsRenderedStateOutcome;
    }
    // A rebuild would cut the person's text selection out from under them;
    // it waits (the fingerprint is left unchanged so the next poll retries)
    // and only the running download's progress moves meanwhile.
    if (downloadModelsRenderedStateOutcome === "ready" && isDownloadModelsSelectionHeld(resolvedCatalogContainer)) {
        updateDownloadModelsBannerInPlace(resolvedCatalogContainer);
        return downloadModelsRenderedStateOutcome;
    }
    downloadModelsRenderedStateFingerprint = renderStateFingerprint;
    const catalogRows = downloadModelsCatalogRowsFromDocument(catalogDocument);
    if (catalogRows === null) {
        downloadModelsRenderedStructuralFingerprint = null;
        downloadModelsRenderedStateOutcome = "unavailable";
        return renderDownloadModelsUnavailableState(resolvedCatalogContainer);
    }
    if (catalogRows.length === 0) {
        downloadModelsRenderedStructuralFingerprint = null;
        downloadModelsRenderedStateOutcome = "empty";
        return renderDownloadModelsEmptyState(resolvedCatalogContainer);
    }

    const statusMessage = resolveDownloadModelsStatusMessage();
    statusMessage.className = "download-models-catalog-state download-models-catalog-status-only";
    statusMessage.textContent = "Model catalog loaded.";
    resolvedCatalogContainer.dataset.downloadModelsState = "ready";

    // Snapshot the active search input BEFORE building the replacement bar:
    // the element being replaced is still the one the user is typing into,
    // and elements created for this render can shadow it in id lookups.
    // Capturing after the rebuild would observe the fresh, unfocused input
    // and silently drop focus on every keystroke.
    const searchSnapshot = captureDownloadModelsSearchSnapshot();
    const viewportScroll = captureDownloadModelsViewportScroll();
    resolvedCatalogContainer.replaceChildren(
        statusMessage,
        ...createDownloadModelsPageSections(catalogRows)
    );
    // Restore focus and caret only after the replacement bar is connected to
    // the container, so the id lookup resolves the fresh input the user is
    // meant to keep typing into.
    restoreDownloadModelsSearchSnapshot(searchSnapshot);
    restoreDownloadModelsViewportScroll(viewportScroll);
    downloadModelsRenderedStructuralFingerprint = structuralFingerprint;
    syncInstalledModelsPageFromCatalog(catalogRows);
    downloadModelsRenderedStateOutcome = "ready";
    return "ready";
}

function syncInstalledModelsPageFromCatalog(catalogRows) {
    if (typeof configurationEditorState === "undefined") return;
    const installedSignature = catalogRows
        .filter(isDownloadModelsRowOnThisMac)
        .map(downloadModelsRowName)
        .sort()
        .join("|");
    const installedChanged = downloadModelsLastInstalledSignature !== null
        && downloadModelsLastInstalledSignature !== installedSignature;
    downloadModelsLastInstalledSignature = installedSignature;
    if (installedChanged && typeof refreshConfigurationDocumentIfUnedited === "function") {
        downloadModelsLastModelsPageSignature = null;
        refreshConfigurationDocumentIfUnedited();
        return;
    }
    if (configurationEditorState.schema === null
        || configurationEditorState.workingDocument === null
        || typeof renderTuningPage !== "function") {
        return;
    }
    const nextModelsPageSignature = downloadModelsInstalledPageCatalogSignature(catalogRows);
    if (nextModelsPageSignature === downloadModelsLastModelsPageSignature) {
        return;
    }
    downloadModelsLastModelsPageSignature = nextModelsPageSignature;
    renderTuningPage();
}

// The catalog as the render fingerprint sees it. Free disk space moves with
// every file any program writes; counting raw bytes would rebuild the page every
// second and cut through text selections, so it counts only as the whole
// gigabytes the page shows.
function downloadModelsFingerprintedCatalogDocument(catalogDocument) {
    if (!catalogDocument || typeof catalogDocument !== "object") return catalogDocument;
    const freeBytes = catalogDocument.models_directory_free_bytes;
    if (!Number.isFinite(freeBytes)) return catalogDocument;
    return { ...catalogDocument, models_directory_free_bytes: formatDownloadModelsFreeDiskText(freeBytes) };
}

function captureDownloadModelsSearchSnapshot() {
    const searchInput = document.getElementById("download-models-search");
    if (!searchInput) {
        return null;
    }
    return {
        focused: document.activeElement === searchInput,
        value: typeof searchInput.value === "string" ? searchInput.value : "",
        selectionStart: Number.isInteger(searchInput.selectionStart)
            ? searchInput.selectionStart
            : null
    };
}

function downloadModelsSearchCaretIndex(capturedCaretIndex, valueLength) {
    const caretIndex = capturedCaretIndex != null ? capturedCaretIndex : valueLength;
    return Math.min(Math.max(caretIndex, 0), valueLength);
}

function restoreDownloadModelsSearchSnapshot(searchSnapshot) {
    if (!searchSnapshot?.focused) {
        return;
    }
    const searchInput = document.getElementById("download-models-search");
    if (!searchInput || typeof searchInput.focus !== "function") {
        return;
    }
    // The filter bar can be above the viewport while the user is browsing
    // results; restoring keyboard focus must not move the page to that bar.
    searchInput.focus({ preventScroll: true });
    if (typeof searchInput.setSelectionRange === "function") {
        // Keep the caret where the user placed it so typing mid-query keeps
        // inserting there instead of jumping to the end of the text.
        const caretIndex = downloadModelsSearchCaretIndex(
            searchSnapshot.selectionStart,
            searchInput.value.length
        );
        searchInput.setSelectionRange(caretIndex, caretIndex);
    }
}

function downloadModelsCatalogRowsFromDocument(catalogDocument) {
    if (!catalogDocument
        || catalogDocument.schema_version !== LIBRARY_CATALOG_SCHEMA_VERSION
        || !Array.isArray(catalogDocument.entries)) {
        return null;
    }
    const catalogRows = [];
    for (const catalogEntry of catalogDocument.entries) {
        if (!isRenderableDownloadModelsCatalogEntry(catalogEntry)) {
            return null;
        }
        catalogRows.push(downloadModelsCatalogRowFromEntry(catalogEntry));
    }
    return catalogRows;
}

function downloadModelsCatalogRowFromEntry(catalogEntry) {
    const capabilities = catalogEntry.capabilities || {};
    return {
        huggingfaceId: catalogEntry.huggingface_id,
        modelId: catalogEntry.model_id,
        family: catalogEntry.family,
        approximateSizeBytes: catalogEntry.approximate_size_bytes,
        approximateMemoryBytes: catalogEntry.approximate_memory_bytes,
        role: catalogEntry.role,
        getStarted: catalogEntry.get_started === true,
        experimental: catalogEntry.experimental === true,
        minimumMemoryBytes: isDownloadModelsStreamingFloor(catalogEntry.minimum_memory_bytes)
            ? catalogEntry.minimum_memory_bytes
            : null,
        readyOnThisMac: catalogEntry.ready_on_this_mac === true,
        servedOnThisMac: catalogEntry.served_on_this_mac === true,
        removableFromDisk: catalogEntry.removable_from_disk === true,
        destinationDirectory: typeof catalogEntry.destination_directory === "string"
            ? catalogEntry.destination_directory
            : null,
        downloadState: catalogEntry.download_state || null,
        upstreamLicense: typeof catalogEntry.upstream_license === "string"
            ? catalogEntry.upstream_license
            : null,
        requestableModelId: typeof catalogEntry.requestable_model_id === "string"
            ? catalogEntry.requestable_model_id
            : null,
        buildOf: downloadModelsOptionalText(catalogEntry.build_of),
        buildDifference: downloadModelsOptionalText(catalogEntry.build_difference),
        bundledDrafter: catalogEntry.bundled_drafter === "dflash" || catalogEntry.bundled_drafter === "dflash2"
            ? catalogEntry.bundled_drafter
            : null,
        availableUpdate: typeof parseDownloadModelsAvailableUpdate === "function"
            ? parseDownloadModelsAvailableUpdate(catalogEntry.available_update)
            : null,
        supportsReasoning: capabilities.supports_reasoning === true,
        supportsVision: capabilities.supports_vision === true,
        supportsToolCalls: capabilities.supports_tool_calls === true,
        supportsImageGeneration: capabilities.supports_image_generation === true,
        supportsEmbeddings: capabilities.supports_embeddings === true,
        supportsDecisions: capabilities.supports_decisions === true,
        supportsSpeech: capabilities.supports_speech === true,
        supportsTranscription: capabilities.supports_transcription === true,
        contextWindow: typeof capabilities.context_window === "number"
            ? capabilities.context_window
            : null,
        maxOutputTokens: typeof capabilities.max_output_tokens === "number"
            ? capabilities.max_output_tokens
            : null
    };
}

function downloadModelsOptionalText(catalogText) {
    return typeof catalogText === "string" && catalogText.trim().length > 0 ? catalogText : null;
}

function isRenderableDownloadModelsCatalogEntry(catalogEntry) {
    return catalogEntry !== null
        && typeof catalogEntry === "object"
        && typeof catalogEntry.huggingface_id === "string"
        && catalogEntry.huggingface_id.trim().length > 0
        && typeof catalogEntry.revision === "string"
        && /^[0-9a-f]{40}$/i.test(catalogEntry.revision)
        && typeof catalogEntry.model_id === "string"
        && catalogEntry.model_id.trim().length > 0
        && typeof catalogEntry.family === "string"
        && catalogEntry.family.trim().length > 0
        && Number.isSafeInteger(catalogEntry.approximate_size_bytes)
        && catalogEntry.approximate_size_bytes > 0
        && Number.isSafeInteger(catalogEntry.approximate_memory_bytes)
        && catalogEntry.approximate_memory_bytes > 0
        && DOWNLOAD_MODELS_ROLES.includes(catalogEntry.role)
        && catalogEntry.public === true;
}

async function refreshDownloadModelsServingCeiling() {
    const statusDocument = await fetchDownloadModelsStatusDocument();
    downloadModelsServingCeilingBytes = readDownloadModelsServingCeilingBytes(statusDocument);
    downloadModelsCeilingIsUserLimit = readDownloadModelsCeilingIsUserLimit(statusDocument);
}

// Memory ceiling is advisory: any failure leaves it unknown rather than
// failing the catalog, so the page still renders without fit labels.
async function fetchDownloadModelsStatusDocument() {
    const statusAbortController = new AbortController();
    const statusTimeout = setTimeout(
        () => statusAbortController.abort(),
        LIBRARY_CATALOG_TIMEOUT_MILLIS
    );
    try {
        const statusResponse = await fetch(
            DOWNLOAD_MODELS_STATUS_URL,
            { signal: statusAbortController.signal }
        );
        if (!statusResponse.ok) return null;
        return await statusResponse.json();
    } catch {
        return null;
    } finally {
        clearTimeout(statusTimeout);
    }
}

// Prefer the effective ceiling: the engine serves within the user's configured
// maximum, so a model above it will not run in memory even on a Mac with more RAM.
// The machine maximum is only a fallback for status documents that omit the effective value.
function readDownloadModelsServingCeilingBytes(statusDocument) {
    const effectiveCeilingBytes = statusDocument?.mlx_memory_ceiling_bytes;
    if (isPositiveFiniteByteCount(effectiveCeilingBytes)) return effectiveCeilingBytes;
    const machineCeilingBytes = statusDocument?.machine_mlx_memory_ceiling_bytes;
    return isPositiveFiniteByteCount(machineCeilingBytes) ? machineCeilingBytes : null;
}

// The daemon omits the floor for models that must fit whole; anything that is
// not a positive safe integer is treated the same way, so a malformed floor can
// never turn into a streaming promise.
function isDownloadModelsStreamingFloor(minimumMemoryBytes) {
    return Number.isSafeInteger(minimumMemoryBytes) && minimumMemoryBytes > 0;
}

// A configured maximum below the machine's own ceiling is a limit the user
// chose; a missing configuration, or one at or above the machine, is not.
function readDownloadModelsCeilingIsUserLimit(statusDocument) {
    const configuredGigabytes = statusDocument?.configured_maximum_mlx_memory_gb;
    const machineCeilingBytes = statusDocument?.machine_mlx_memory_ceiling_bytes;
    if (!Number.isFinite(configuredGigabytes) || !isPositiveFiniteByteCount(machineCeilingBytes)) {
        return false;
    }
    return configuredGigabytes * 1073741824 < machineCeilingBytes;
}

// Free bytes on the disk that holds the models folder, as the catalog reports
// them; null when the daemon could not read the disk.
function downloadModelsFreeDiskBytes() {
    const freeBytes = downloadModelsCatalogDocument?.models_directory_free_bytes;
    return Number.isSafeInteger(freeBytes) && freeBytes >= 0 ? freeBytes : null;
}

function isPositiveFiniteByteCount(byteCount) {
    return Number.isFinite(byteCount) && byteCount > 0;
}

function downloadModelsDestinationPath(catalogRow) {
    const activeDownload = downloadModelsCurrentDownload.huggingface_id === catalogRow.huggingfaceId
        ? downloadModelsCurrentDownload : null;
    return activeDownload?.destination_directory || catalogRow.destinationDirectory || "";
}

function downloadModelsProgressPercent(activeDownload) {
    if (!activeDownload || !(activeDownload.bytes_total > 0)) return 0;
    return Math.min(
        99,
        Math.floor(activeDownload.bytes_completed * 100 / activeDownload.bytes_total)
    );
}

/** The download state one row shows. The status poll is the live truth for the model it names.
 * The catalog's copy is only a fallback from before that poll, and it is ignored once the poll
 * names another model: only one download holds the download slot, so the copy is stale, and its
 * Resume and Cancel buttons would act on the other model's download. */
function downloadModelsRowDownloadState(catalogRow) {
    const currentModelId = downloadModelsCurrentDownload.huggingface_id;
    if (currentModelId === catalogRow.huggingfaceId) return downloadModelsCurrentDownload.state;
    return currentModelId ? null : catalogRow.downloadState;
}

// "9.2 of 21.9 GB · 41 MB/s · about 12 minutes left" for a running download;
// the speed and time are left out until the transfer rate has been measured,
// rather than guessed.
function downloadModelsTransferProgressText(activeDownload) {
    const transferredText = formatDownloadModelsGigabyteCount(activeDownload.bytes_completed)
        + " of " + formatDownloadModelsCardSize(activeDownload.bytes_total);
    const bytesPerSecond = downloadModelsMeasuredBytesPerSecond;
    if (activeDownload.state !== "downloading" || !(bytesPerSecond > 0)) return transferredText;
    const remainingBytes = activeDownload.bytes_total - activeDownload.bytes_completed;
    return transferredText + " · " + formatDownloadModelsTransferRate(bytesPerSecond)
        + " · " + formatDownloadModelsRemainingTime(remainingBytes / bytesPerSecond);
}

// The speed in megabytes of 1,048,576 bytes per second, matching the 2^30
// gigabyte the page uses for sizes. A whole number reads steadily at the usual
// tens of MB/s; one decimal keeps a slow link from showing as 0.
function formatDownloadModelsTransferRate(bytesPerSecond) {
    const megabytesPerSecond = bytesPerSecond / 1_048_576;
    return (megabytesPerSecond < 10 ? megabytesPerSecond.toFixed(1) : String(Math.round(megabytesPerSecond))) + " MB/s";
}

function smoothDownloadModelsTransferRate(previousBytesPerSecond, measuredBytesPerSecond) {
    if (!(previousBytesPerSecond > 0)) return measuredBytesPerSecond;
    // A quarter of each new sample reacts within a few polls while preventing one CDN burst or
    // quiet interval from turning a large model's estimate into misleading hours.
    return previousBytesPerSecond * 0.75 + measuredBytesPerSecond * 0.25;
}

function recordDownloadModelsProgressMeasurement(activeDownload, sampledAtMillis = Date.now()) {
    const previousSample = downloadModelsProgressSample;
    const canMeasure = activeDownload?.state === "downloading"
        && typeof activeDownload.huggingface_id === "string"
        && Number.isFinite(activeDownload.bytes_completed)
        && previousSample?.huggingfaceId === activeDownload.huggingface_id
        && activeDownload.bytes_completed >= previousSample.bytesCompleted;
    if (canMeasure) {
        const elapsedSeconds = (sampledAtMillis - previousSample.sampledAtMillis) / 1_000;
        const receivedBytes = activeDownload.bytes_completed - previousSample.bytesCompleted;
        if (elapsedSeconds > 0 && receivedBytes > 0) {
            downloadModelsMeasuredBytesPerSecond = smoothDownloadModelsTransferRate(
                downloadModelsMeasuredBytesPerSecond,
                receivedBytes / elapsedSeconds
            );
        }
    } else {
        downloadModelsMeasuredBytesPerSecond = null;
    }
    downloadModelsProgressSample = activeDownload?.state === "downloading"
        && activeDownload.huggingface_id
        && Number.isFinite(activeDownload.bytes_completed)
        ? {
            huggingfaceId: activeDownload.huggingface_id,
            bytesCompleted: activeDownload.bytes_completed,
            sampledAtMillis
        }
        : null;
}

function formatDownloadModelsRemainingTime(remainingSeconds) {
    if (!(remainingSeconds > 0) || !Number.isFinite(remainingSeconds)) {
        return "working out the time left";
    }
    if (remainingSeconds < 60) return "less than a minute left";
    const remainingMinutes = Math.round(remainingSeconds / 60);
    if (remainingMinutes < 60) {
        return remainingMinutes === 1
            ? "about 1 minute left"
            : "about " + remainingMinutes + " minutes left";
    }
    const remainingHours = Math.round(remainingMinutes / 60);
    return remainingHours === 1
        ? "about 1 hour left"
        : "about " + remainingHours + " hours left";
}

// What stopped a download, in a sentence the person can act on.
function downloadModelsFailureExplanation(errorCode) {
    const explanations = {
        insufficient_disk: "This Mac does not have enough free space for it. Remove a model on the Models page or free up space, then try again.",
        download_gated: "Hugging Face asks for permission before sharing this model, so it cannot be downloaded from here.",
        checksum_mismatch: "The files that arrived did not pass their check. Trying again downloads the damaged parts.",
        model_already_present: "Another model already uses this download location. Move it elsewhere, then cancel this download and try again.",
        model_not_executable: "This version of Astronomical cannot run this model. Cancel it to download another model."
    };
    return explanations[errorCode] || "The connection dropped. What arrived is saved, so it picks up where it left off.";
}

// Failures that trying again cannot fix: the same files would be refused again,
// so the banner offers only Cancel instead of a Try again that fails the same way.
const DOWNLOAD_MODELS_CANCEL_ONLY_ERROR_CODES = ["model_already_present", "model_not_executable"];

// The controls for the one download in flight: what the person can do next and
// nothing else. A finished transfer that is being checked offers no control.
function downloadModelsActionButtons(catalogRow) {
    const isCurrentDownload = downloadModelsCurrentDownload.huggingface_id === catalogRow.huggingfaceId;
    const isUpdatingExistingModel = Boolean(catalogRow.availableUpdate) && isCurrentDownload;
    const state = downloadModelsRowDownloadState(catalogRow);
    // A live Hugging Face update can download while the older copy on disk still
    // matches the release catalog pin, so keep transfer controls visible when
    // that update owns the active download slot.
    if (catalogRow.readyOnThisMac && !isUpdatingExistingModel) return [];
    if (!state || state === "idle" || state === "verifying" || state === "publishing") return [];
    if (isCurrentDownload && state === "failed"
        && DOWNLOAD_MODELS_CANCEL_ONLY_ERROR_CODES.includes(downloadModelsCurrentDownload.error_code)) {
        return [downloadModelsActionButton("Cancel", "cancel")];
    }
    if (state === "paused") {
        return [downloadModelsActionButton("Resume", "resume"), downloadModelsActionButton("Cancel", "cancel")];
    }
    if (state === "failed") {
        return [downloadModelsActionButton("Try again", "resume"), downloadModelsActionButton("Cancel", "cancel")];
    }
    return [downloadModelsActionButton("Pause", "pause"), downloadModelsActionButton("Cancel", "cancel")];
}

function downloadModelsActionButton(label, action, huggingfaceId = null, extraClassName = "") {
    const button = document.createElement("button");
    const buttonStyle = action === "cancel" ? "button button-quiet" : "button button-secondary";
    button.className = extraClassName ? buttonStyle + " " + extraClassName : buttonStyle;
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", () => performDownloadModelsAction(action, huggingfaceId));
    return button;
}

async function performDownloadModelsAction(action, huggingfaceId) {
    if (action === "start") return startDownloadModelsDownload(huggingfaceId);
    const actionPath = LIBRARY_DOWNLOAD_URL + "/" + action;
    const request = { method: "POST", headers: {} };
    try {
        const actionResponse = await fetch(actionPath, request);
        const actionDocument = await actionResponse.json();
        if (!actionResponse.ok) {
            throw new Error(actionDocument?.error?.message || "Download control failed");
        }
        // A pause, resume or cancel answers with the download alone; the list
        // stays as last read until the next poll, rather than vanishing.
        downloadModelsCurrentDownload = { ...actionDocument, queue: downloadModelsCurrentDownload.queue };
    } catch {
        downloadModelsCurrentDownload = { state: "failed", error_code: "download_failed" };
    }
    renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument);
}

function refreshDownloadModelsDownloadState() {
    if (downloadModelsRefreshPromise !== null) return downloadModelsRefreshPromise;
    downloadModelsRefreshPromise = refreshDownloadModelsDownloadStateOnce()
        .finally(() => { downloadModelsRefreshPromise = null; });
    return downloadModelsRefreshPromise;
}

async function refreshDownloadModelsDownloadStateOnce() {
    try {
        if (!downloadModelsCatalogDocument) {
            const catalogContainer = document.getElementById("download-models-catalog");
            if (!catalogContainer) return;
            if (downloadModelsCatalogLoadPromise !== null) {
                await downloadModelsCatalogLoadPromise;
            }
            if (downloadModelsCatalogDocument) {
                renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument, catalogContainer);
            } else {
                await loadDownloadModelsCatalog(catalogContainer);
            }
            if (!downloadModelsCatalogDocument) return;
        }
        const downloadResponse = await fetch(LIBRARY_DOWNLOAD_URL);
        if (!downloadResponse.ok) return;
        downloadModelsCurrentDownload = await downloadResponse.json();
        recordDownloadModelsProgressMeasurement(downloadModelsCurrentDownload);
        if (downloadModelsCurrentDownload.state === "idle"
            || downloadModelsCurrentDownload.state === "verifying"
            || downloadModelsCurrentDownload.state === "publishing") {
            await refetchDownloadModelsCatalogDocument();
        }
        renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument);
    } catch {
        // Polling is self-healing and must never cancel daemon-owned work.
    }
}

// The ceiling is re-read while still unknown (the worker reports it after
// startup) and otherwise at most every DOWNLOAD_MODELS_CEILING_REFRESH_MILLIS, so a
// memory limit changed on the Settings page reaches the fit labels within
// seconds without doubling every request of the idle 1s catalog poll.
async function refetchDownloadModelsCatalogDocument(nowMillis = Date.now()) {
    const catalogResponse = await fetch(LIBRARY_CATALOG_URL);
    if (!catalogResponse.ok) return;
    downloadModelsCatalogDocument = await catalogResponse.json();
    const isCeilingStale = nowMillis - downloadModelsServingCeilingReadAtMillis
        >= DOWNLOAD_MODELS_CEILING_REFRESH_MILLIS;
    if (downloadModelsServingCeilingBytes === null || isCeilingStale) {
        await refreshDownloadModelsServingCeiling();
        downloadModelsServingCeilingReadAtMillis = nowMillis;
    }
}

function renderDownloadModelsEmptyState(catalogContainer) {
    return renderDownloadModelsStatusState(
        catalogContainer,
        "empty",
        "No catalog entries are available in this release."
    );
}

function renderDownloadModelsUnavailableState(catalogContainer) {
    return renderDownloadModelsStatusState(
        catalogContainer,
        "unavailable",
        "The model catalog is unavailable."
    );
}

function renderDownloadModelsStatusState(catalogContainer, downloadModelsState, message) {
    const statusMessage = resolveDownloadModelsStatusMessage();
    statusMessage.className = "download-models-catalog-state";
    catalogContainer.dataset.downloadModelsState = downloadModelsState;
    // Preserve one live-region node so assistive technology observes state
    // transitions reliably.
    catalogContainer.replaceChildren(statusMessage);
    statusMessage.textContent = message;
    return downloadModelsState;
}

function resolveDownloadModelsStatusMessage() {
    const existingStatusMessage = document.getElementById("download-models-catalog-status");
    if (existingStatusMessage) {
        return existingStatusMessage;
    }
    const statusMessage = document.createElement("p");
    statusMessage.id = "download-models-catalog-status";
    statusMessage.setAttribute("role", "status");
    statusMessage.setAttribute("aria-live", "polite");
    return statusMessage;
}
