// Astronomical Observatory Models page: keeping text selectable while a
// download runs. The page rebuilds its rows whenever what it shows changes,
// and a running download changes every second, so without this a person who
// drags across a model's name or a folder path loses the selection a moment
// later. While text is selected, or the mouse button is held down to select
// it, the rebuild waits, and only the download's own progress moves.

let isDownloadModelsPointerSelecting = false;
let isDownloadModelsSelectionGuardWired = false;

// Pointer state is tracked on the whole document: a drag that starts on the
// page can end outside it, and its mouseup must still end the hold. Wired
// once, since the page itself can be wired again.
function wireDownloadModelsSelectionGuard(catalogContainer) {
    if (isDownloadModelsSelectionGuardWired || typeof catalogContainer?.addEventListener !== "function"
        || typeof document.addEventListener !== "function") {
        return;
    }
    isDownloadModelsSelectionGuardWired = true;
    catalogContainer.addEventListener("pointerdown", (pointerEvent) => {
        if (pointerEvent.button === 0) isDownloadModelsPointerSelecting = true;
    });
    document.addEventListener("pointerup", releaseDownloadModelsPointerSelection);
    document.addEventListener("pointercancel", releaseDownloadModelsPointerSelection);
}

function releaseDownloadModelsPointerSelection() {
    if (!isDownloadModelsPointerSelecting) return;
    isDownloadModelsPointerSelecting = false;
    // A click that selected nothing should not leave the page a second
    // behind; a finished drag that did select something keeps the hold.
    if (typeof downloadModelsCatalogDocument !== "undefined" && downloadModelsCatalogDocument) {
        renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument);
    }
}

// True while the person is selecting, or has selected, text on the page.
function isDownloadModelsSelectionHeld(catalogContainer) {
    if (isDownloadModelsPointerSelecting) return true;
    const pageSelection = typeof window !== "undefined" && window.getSelection ? window.getSelection() : null;
    if (!pageSelection || pageSelection.isCollapsed || pageSelection.rangeCount === 0) return false;
    const selectedRange = pageSelection.getRangeAt(0);
    return catalogContainer.contains(selectedRange.startContainer)
        || catalogContainer.contains(selectedRange.endContainer);
}

// While a rebuild waits — or when only numeric progress or free disk space
// changed — update live progress text and bars in place without detaching DOM
// nodes or disturbing scroll position.
function updateDownloadModelsBannerInPlace(catalogContainer) {
    if (!catalogContainer || typeof catalogContainer.querySelector !== "function") return;
    const banner = catalogContainer.querySelector(".download-models-banner");
    if (!banner || downloadModelsCurrentDownload.state !== "downloading") return;
    const progressPercent = downloadModelsProgressPercent(downloadModelsCurrentDownload);
    const progressTrack = banner.querySelector(".download-models-download-progress");
    if (progressTrack && typeof progressTrack.setAttribute === "function") {
        progressTrack.setAttribute("aria-valuenow", String(progressPercent));
    }
    const progressFill = banner.querySelector(".download-models-download-progress-fill");
    if (progressFill) {
        progressFill.style.width = progressPercent + "%";
    }
    const bannerDetail = banner.querySelector(".download-models-banner-detail");
    const pageSelection = typeof window !== "undefined" && window.getSelection ? window.getSelection() : null;
    const isDetailSelected = pageSelection && !pageSelection.isCollapsed && bannerDetail
        && pageSelection.containsNode(bannerDetail, true);
    if (bannerDetail && !isDetailSelected) {
        const nextDetailText = downloadModelsTransferProgressText(downloadModelsCurrentDownload);
        if (bannerDetail.textContent !== nextDetailText) {
            bannerDetail.textContent = nextDetailText;
        }
    }
}

function updateDownloadModelsLiveMetricsInPlace(catalogContainer) {
    updateDownloadModelsBannerInPlace(catalogContainer);
    if (!catalogContainer || typeof catalogContainer.querySelector !== "function") return;
    if (downloadModelsCurrentDownload.state === "downloading"
        && typeof downloadModelsCurrentDownload.huggingface_id === "string"
        && typeof catalogContainer.querySelectorAll === "function") {
        const activeId = downloadModelsCurrentDownload.huggingface_id;
        const nextStatusText = downloadModelsRowStatusText({ huggingfaceId: activeId }, "downloading");
        for (const statusElement of catalogContainer.querySelectorAll("[data-download-progress-for]")) {
            const rowId = typeof statusElement.getAttribute === "function"
                ? statusElement.getAttribute("data-download-progress-for") : null;
            if (rowId === activeId && statusElement.textContent !== nextStatusText) {
                statusElement.textContent = nextStatusText;
            }
        }
    }
    if (typeof downloadModelsWaitingModels === "function" && typeof downloadModelsQueueSummaryText === "function") {
        const waitingModels = downloadModelsWaitingModels();
        const queueSummary = catalogContainer.querySelector(".download-models-queue-summary");
        if (queueSummary && waitingModels.length > 0) {
            const nextQueueText = downloadModelsQueueSummaryText(waitingModels);
            if (queueSummary.textContent !== nextQueueText) {
                queueSummary.textContent = nextQueueText;
            }
        }
    }
    if (typeof downloadModelsAddHeadingMetaText === "function") {
        const metaElement = catalogContainer.querySelector("[data-download-models-add-meta]");
        if (metaElement) {
            const nextMetaText = downloadModelsAddHeadingMetaText(
                downloadModelsServingCeilingBytes,
                downloadModelsFreeDiskBytes()
            );
            if (metaElement.textContent !== nextMetaText) {
                metaElement.textContent = nextMetaText;
            }
        }
    }
}

// Excludes per-second live transfer bytes/rate and fluctuating free-disk GB
// so active downloads and SSD writes update metrics in place instead of
// replacing #download-models-catalog and snapping scroll position. Presence
// of free disk bytes remains structural so null <-> finite still adds/removes
// the heading metadata element.
function downloadModelsStructuralCatalogDocument(catalogDocument) {
    if (!catalogDocument || typeof catalogDocument !== "object") return catalogDocument;
    const { models_directory_free_bytes: freeDiskBytes, ...structuralCatalog } = catalogDocument;
    return {
        ...structuralCatalog,
        has_free_disk_bytes: Number.isSafeInteger(freeDiskBytes) && freeDiskBytes >= 0,
    };
}

function downloadModelsStructuralDownloadState(activeDownload) {
    if (!activeDownload || typeof activeDownload !== "object") return activeDownload;
    return {
        state: activeDownload.state || "idle",
        huggingface_id: activeDownload.huggingface_id || null,
        error_code: activeDownload.error_code || null,
        has_total_bytes: Number.isFinite(activeDownload.bytes_total) && activeDownload.bytes_total > 0,
        destination_directory: activeDownload.destination_directory || null,
        queue: activeDownload.queue || null,
    };
}

// Captures ONLY the catalog state rendered on /models so /download-models-only
// changes (free disk space, active download byte ticks, Download tab search/sort)
// never rebuild #tuning-list or #tuning-detail while the user scrolls /models.
function downloadModelsInstalledPageCatalogSignature(catalogRows) {
    const installedSummary = catalogRows
        .filter(isDownloadModelsRowOnThisMac)
        .map((catalogRow) => ({
            modelName: downloadModelsRowName(catalogRow),
            huggingfaceId: catalogRow.huggingfaceId,
            role: catalogRow.role,
            approximateSizeBytes: catalogRow.approximateSizeBytes,
            approximateMemoryBytes: catalogRow.approximateMemoryBytes,
            minimumMemoryBytes: catalogRow.minimumMemoryBytes,
            removableFromDisk: catalogRow.removableFromDisk,
            destinationDirectory: catalogRow.destinationDirectory,
            availableUpdate: catalogRow.availableUpdate,
            isUpdating: typeof isDownloadModelsRowUpdating === "function" && isDownloadModelsRowUpdating(catalogRow),
            voicePhase: typeof downloadModelsVoiceSamplePhase === "function"
                ? downloadModelsVoiceSamplePhase(catalogRow.huggingfaceId) : null,
        }))
        .sort((left, right) => left.modelName.localeCompare(right.modelName));
    return JSON.stringify([
        installedSummary,
        downloadModelsServingCeilingBytes,
        downloadModelsCeilingIsUserLimit,
        typeof downloadModelsUpdateCheckFeedbackText === "function" ? downloadModelsUpdateCheckFeedbackText() : "",
        ...downloadModelsRemovalRenderState(),
    ]);
}

function downloadModelsCommonRenderFingerprintFields() {
    return [
        downloadModelsSearchQuery,
        downloadModelsActiveFilter,
        downloadModelsFitsOnly,
        downloadModelsNotInstalledOnly,
        downloadModelsSortKey,
        downloadModelsSortAscending,
        downloadModelsExpandedModelId,
        downloadModelsUnfoldedLeadIds,
        downloadModelsInstalledSortKey,
        downloadModelsInstalledSortAscending,
        downloadModelsOpenMenuHuggingfaceId,
        downloadModelsLoadedModelId(),
        downloadModelsVoiceSample,
        downloadModelsLinkedModelId,
        downloadModelsServingCeilingBytes,
        downloadModelsCeilingIsUserLimit,
        ...downloadModelsRemovalRenderState(),
    ];
}

function downloadModelsFullRenderFingerprint(catalogDocument) {
    return JSON.stringify([
        downloadModelsFingerprintedCatalogDocument(catalogDocument),
        downloadModelsCurrentDownload,
        downloadModelsMeasuredBytesPerSecond,
        ...downloadModelsCommonRenderFingerprintFields(),
    ]);
}

function downloadModelsStructuralRenderFingerprint(catalogDocument) {
    return JSON.stringify([
        downloadModelsStructuralCatalogDocument(catalogDocument),
        downloadModelsStructuralDownloadState(downloadModelsCurrentDownload),
        ...downloadModelsCommonRenderFingerprintFields(),
    ]);
}

function captureDownloadModelsViewportScroll() {
    if (typeof window !== "undefined" && Number.isFinite(window.scrollX) && Number.isFinite(window.scrollY)) {
        return { scrollX: window.scrollX, scrollY: window.scrollY };
    }
    return null;
}

function restoreDownloadModelsViewportScroll(viewportScroll) {
    if (!viewportScroll || typeof window === "undefined" || typeof window.scrollTo !== "function") return;
    if (window.scrollX === viewportScroll.scrollX && window.scrollY === viewportScroll.scrollY) return;
    window.scrollTo({ left: viewportScroll.scrollX, top: viewportScroll.scrollY, behavior: "instant" });
}
