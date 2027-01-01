// Astronomical Observatory Models configuration drawer: renders the right-side
// slide-over sheet for either All models (global defaults) or a single model's
// overview, quick actions, specs grid, and schema-driven settings.

// Snapshot and restore page and drawer scroll offsets across genuine structural
// redraws so updating a setting, toggling Advanced, or opening the drawer never
// yanks either the Models table or the drawer back to the top.
function captureConfigurationViewportScroll() {
    if (typeof window !== "undefined"
        && Number.isFinite(window.scrollX)
        && Number.isFinite(window.scrollY)) {
        return { scrollX: window.scrollX, scrollY: window.scrollY };
    }
    if (typeof document !== "undefined" && document.scrollingElement) {
        return {
            scrollX: document.scrollingElement.scrollLeft || 0,
            scrollY: document.scrollingElement.scrollTop || 0,
        };
    }
    return null;
}

function restoreConfigurationViewportScroll(viewportScroll) {
    if (!viewportScroll || typeof window === "undefined" || typeof window.scrollTo !== "function") {
        return;
    }
    if (window.scrollX === viewportScroll.scrollX && window.scrollY === viewportScroll.scrollY) {
        return;
    }
    window.scrollTo({ left: viewportScroll.scrollX, top: viewportScroll.scrollY, behavior: "instant" });
}

function findModelsDrawerBodyElement(detailContainer) {
    if (!detailContainer) { return null; }
    if (typeof detailContainer.querySelector === "function") {
        return detailContainer.querySelector(".models-drawer-body");
    }
    for (const childElement of detailContainer.children || []) {
        if (childElement.classList && childElement.classList.contains("models-drawer-body")) {
            return childElement;
        }
    }
    return null;
}

function captureModelsDrawerScrollState(detailContainer) {
    const drawerBody = findModelsDrawerBodyElement(detailContainer);
    const drawerScroll = drawerBody && Number.isFinite(drawerBody.scrollTop)
        ? { scrollTop: drawerBody.scrollTop, scrollLeft: Number.isFinite(drawerBody.scrollLeft) ? drawerBody.scrollLeft : 0 }
        : null;
    return {
        viewportScroll: captureConfigurationViewportScroll(),
        drawerScroll,
    };
}

function restoreModelsDrawerScrollState(detailContainer, scrollState, shouldPreserveDrawerScroll) {
    if (!scrollState) { return; }
    if (shouldPreserveDrawerScroll && scrollState.drawerScroll) {
        const drawerBody = findModelsDrawerBodyElement(detailContainer);
        if (drawerBody) {
            drawerBody.scrollTop = scrollState.drawerScroll.scrollTop;
            drawerBody.scrollLeft = scrollState.drawerScroll.scrollLeft;
        }
    }
    restoreConfigurationViewportScroll(scrollState.viewportScroll);
}

function installedModelAneVisionNoteText(visionReport) {
    if (!visionReport || typeof visionReport !== "object") { return ""; }
    const savedGb = ((visionReport.gpu_memory_saved_bytes || 0) / 1073741824).toFixed(2) + " GB";
    const imagesCount = visionReport.images_encoded_count || 0;
    const imagesSuffix = imagesCount > 0
        ? ` · ${imagesCount} ${imagesCount === 1 ? "image" : "images"} encoded`
        : "";
    return `Apple Neural Engine: ${visionReport.layer_count}-layer vision tower · -${savedGb} GPU${imagesSuffix}`;
}

// Live ANE vision and drafting counters update every second during multi-image
// prefill; mutating the existing note in place keeps the table DOM and page
// scroll untouched instead of tearing down #tuning-list and #tuning-detail.
function syncInstalledModelsLiveTelemetry() {
    const listContainer = document.getElementById("tuning-list");
    if (listContainer && typeof listContainer.querySelectorAll === "function") {
        const activeModelId = typeof loadedModelId === "string" ? loadedModelId : null;
        const nextAneNote = activeModelId && typeof loadedNeuralEngineVision === "object"
            ? installedModelAneVisionNoteText(loadedNeuralEngineVision)
            : "";
        let updatedExistingNote = false;
        listContainer.querySelectorAll("[data-models-ane-note-for]").forEach((noteElement) => {
            const noteModelId = typeof noteElement.getAttribute === "function"
                ? noteElement.getAttribute("data-models-ane-note-for") : null;
            if (nextAneNote && noteModelId === activeModelId) {
                if (noteElement.textContent !== nextAneNote) { noteElement.textContent = nextAneNote; }
                updatedExistingNote = true;
            } else if (typeof noteElement.remove === "function") {
                noteElement.remove();
            }
        });
        if (nextAneNote && !updatedExistingNote) {
            for (const nameCell of listContainer.querySelectorAll("[data-models-name-cell-for]")) {
                const cellModelId = typeof nameCell.getAttribute === "function"
                    ? nameCell.getAttribute("data-models-name-cell-for") : null;
                if (cellModelId !== activeModelId) { continue; }
                const aneNoteElement = configurationElement("p", "download-models-installed-ane-note", nextAneNote);
                aneNoteElement.setAttribute("data-models-ane-note-for", activeModelId);
                const finderLine = typeof nameCell.querySelector === "function"
                    ? nameCell.querySelector(".models-finder-line") : null;
                if (finderLine && typeof nameCell.insertBefore === "function") {
                    nameCell.insertBefore(aneNoteElement, finderLine);
                } else {
                    nameCell.append(aneNoteElement);
                }
                break;
            }
        }
    }
    syncInstalledModelsDrawerLiveTelemetry();
}

// Updates live drafter telemetry inside an already-rendered drawer without
// rebuilding DOM nodes or disturbing scroll position or input focus.
function syncInstalledModelsDrawerLiveTelemetry() {
    const detailContainer = document.getElementById("tuning-detail");
    if (!detailContainer || typeof detailContainer.querySelectorAll !== "function"
        || typeof downloadModelsDrafterLine !== "function") {
        return;
    }
    detailContainer.querySelectorAll("[data-models-drafter-note-for]").forEach((drafterNoteElement) => {
        const modelIdentifier = typeof drafterNoteElement.getAttribute === "function"
            ? drafterNoteElement.getAttribute("data-models-drafter-note-for")
            : null;
        if (!modelIdentifier) { return; }
        const catalogRow = catalogRowForInstalledModel(modelIdentifier);
        const nextDrafterLine = catalogRow ? (downloadModelsDrafterLine(catalogRow) || "") : "";
        if (drafterNoteElement.textContent !== nextDrafterLine) {
            drafterNoteElement.textContent = nextDrafterLine;
        }
        const shouldHide = nextDrafterLine.length === 0;
        if (drafterNoteElement.hidden !== shouldHide) {
            drafterNoteElement.hidden = shouldHide;
        }
    });
}

function tuningAdvancedToggle() {
    const toggle = configurationElement("button", "tuning-advanced-toggle", "Advanced");
    toggle.type = "button";
    toggle.setAttribute("aria-expanded", String(configurationEditorState.isAdvancedOpen));
    toggle.addEventListener("click", () => {
        configurationEditorState.isAdvancedOpen = !configurationEditorState.isAdvancedOpen;
        renderTuningPage();
    });
    return toggle;
}

function buildDrawerHeader(eyebrowText, titleText, isLoaded, actionsElement) {
    const header = configurationElement("div", "models-drawer-header");
    const topBar = configurationElement("div", "models-drawer-header-top");
    const titleGroup = configurationElement("div", "models-drawer-title-group");
    titleGroup.append(configurationElement("p", "models-drawer-eyebrow", eyebrowText));
    const titleRow = configurationElement("div", "models-detail-title-row");
    const heading = configurationElement("h2", "tuning-title models-detail-title", titleText);
    heading.id = "models-drawer-heading";
    if (eyebrowText === "DEFAULT SETTINGS") { heading.classList.add("is-prose"); }
    titleRow.append(heading);
    if (isLoaded) {
        titleRow.append(configurationElement("span", "download-models-in-memory", "In memory"));
    }
    titleGroup.append(titleRow);
    const closeButton = configurationElement("button", "models-drawer-close", "✕");
    closeButton.type = "button";
    closeButton.setAttribute("aria-label", "Close settings drawer");
    closeButton.addEventListener("click", closeModelsConfigurationDrawer);
    topBar.append(titleGroup, closeButton);
    header.append(topBar);
    if (actionsElement) { header.append(actionsElement); }
    return header;
}

function renderAllModelsDetail(detailContainer, tuningGroups) {
    const header = buildDrawerHeader("DEFAULT SETTINGS", "All models", false, null);
    const body = configurationElement("div", "models-drawer-body");
    body.append(configurationElement("p", "tuning-subtitle models-drawer-subtitle",
        "Every model starts from these values. Any setting you change on a specific model overrides it."));
    const scope = { modelIdentifier: CONFIGURATION_ALL_MODELS_SCOPE, isLoadedModel: false };
    for (const group of configurationGroupsForAllModels(configurationEditorState.schema, tuningGroups)) {
        body.append(renderConfigurationGroup(group, scope));
    }
    detailContainer.replaceChildren(header, body);
}

function renderUninstalledModelNotice(entry) {
    const noticeDetails = configurationUninstalledModelNotice(entry);
    const notice = configurationElement("div", "tuning-uninstalled-notice");
    notice.append(configurationElement("p", "tuning-uninstalled-message", noticeDetails.message));
    const actionButton = configurationButton(
        noticeDetails.actionLabel, "button-secondary tuning-uninstalled-action", resetSelectedConfigurationModel);
    notice.append(actionButton);
    return notice;
}

function buildInstalledModelActions(entry, catalogRow) {
    const actionsRow = configurationElement("div", "models-detail-actions");
    if (entry.servesChat && typeof openThinTalkFromDownloadModels === "function") {
        actionsRow.append(configurationButton("Open in Chat", "button-primary",
            () => openThinTalkFromDownloadModels(entry.id)));
    } else if (catalogRow && catalogRow.supportsSpeech && typeof toggleDownloadModelsVoiceSample === "function") {
        const phase = downloadModelsVoiceSamplePhase(catalogRow.huggingfaceId);
        const voiceLabel = phase === "playing" ? "Stop sample" : phase === "loading" ? "Loading sample…" : "Play sample";
        actionsRow.append(configurationButton(voiceLabel, "button-primary",
            () => { void toggleDownloadModelsVoiceSample(catalogRow); }));
    }
    const copyButton = configurationButton("Copy ID", "button-secondary", () => {
        if (typeof copyDownloadModelsTextToClipboard === "function") {
            void copyDownloadModelsTextToClipboard(entry.id);
        }
        copyButton.textContent = "Copied";
        setTimeout(() => { copyButton.textContent = "Copy ID"; }, 1400);
    });
    actionsRow.append(copyButton);
    if (typeof revealDownloadModelsModelInFinder === "function") {
        actionsRow.append(createInstalledModelFinderButton(entry, catalogRow, "button-secondary"));
    }
    if (catalogRow && typeof openDownloadModelsOnHuggingFace === "function") {
        actionsRow.append(configurationButton("Hugging Face", "button-secondary",
            () => openDownloadModelsOnHuggingFace(catalogRow)));
    }
    if (entry.settingCount > 0) {
        actionsRow.append(configurationButton("Reset settings", "button-secondary", resetSelectedConfigurationModel));
    }
    if (catalogRow && typeof canRemoveDownloadModelsModelFromDisk === "function"
        && canRemoveDownloadModelsModelFromDisk(catalogRow)) {
        const trashButton = configurationButton("Move to Trash…", "button-secondary models-detail-danger",
            () => askToRemoveDownloadModelsModel(catalogRow));
        trashButton.disabled = typeof downloadModelsRemovalInFlightId !== "undefined"
            && downloadModelsRemovalInFlightId !== null;
        actionsRow.append(trashButton);
    }
    return actionsRow;
}

function buildInstalledModelSpecTile(label, primaryValue, secondaryValue) {
    const tile = configurationElement("div", "models-spec-tile");
    tile.append(
        configurationElement("span", "models-spec-label", label),
        configurationElement("span", "models-spec-value", primaryValue)
    );
    if (secondaryValue) {
        tile.append(configurationElement("span", "models-spec-sub", secondaryValue));
    }
    return tile;
}

function buildInstalledModelSpecsGrid(catalogRow) {
    const grid = configurationElement("div", "models-specs-grid");
    const ceilingBytes = typeof downloadModelsServingCeilingBytes === "number"
        ? downloadModelsServingCeilingBytes : null;
    const isUserLimit = typeof downloadModelsCeilingIsUserLimit === "boolean"
        ? downloadModelsCeilingIsUserLimit : false;
    const fitLabel = ceilingBytes && typeof downloadModelsFitLabel === "function"
        ? downloadModelsFitLabel(catalogRow, ceilingBytes, isUserLimit)
        : formatDownloadModelsCardSize(catalogRow.approximateMemoryBytes);
    const streamNote = catalogRow.minimumMemoryBytes
        ? `Streams from ${formatDownloadModelsCardSize(catalogRow.minimumMemoryBytes)}`
        : "Resident in RAM";
    const sourcePath = typeof downloadModelsDestinationPath === "function"
        ? downloadModelsDestinationPath(catalogRow) : "";
    const sourceLabel = typeof isDownloadModelsRowInHuggingFaceFolder === "function"
        && isDownloadModelsRowInHuggingFaceFolder(catalogRow)
        ? "Shared Hugging Face folder"
        : (sourcePath || "Local model folder");
    const contextText = catalogRow.contextWindow
        ? `${catalogRow.contextWindow.toLocaleString("en-US")} tokens`
        : (catalogRow.upstreamLicense || "—");
    grid.append(
        buildInstalledModelSpecTile("Memory", fitLabel || "—", streamNote),
        buildInstalledModelSpecTile("Disk", formatDownloadModelsCardSize(catalogRow.approximateSizeBytes), sourceLabel),
        buildInstalledModelSpecTile("Source", catalogRow.huggingfaceId, contextText)
    );
    return grid;
}

function appendDrawerModelOverview(bodyContainer, entry, catalogRow) {
    if (catalogRow && typeof createDownloadModelsRemovalStrip === "function") {
        const removalStrip = createDownloadModelsRemovalStrip(catalogRow);
        if (removalStrip) { bodyContainer.append(removalStrip); }
    }
    if (catalogRow && typeof downloadModelsRemovalNoticeFor === "function") {
        const refusalText = downloadModelsRemovalNoticeFor(catalogRow);
        if (refusalText) { bodyContainer.append(createDownloadModelsNotice(refusalText)); }
    }
    if (catalogRow && typeof downloadModelsDrafterLine === "function") {
        const drafterLine = downloadModelsDrafterLine(catalogRow);
        if (drafterLine) {
            const drafterNote = configurationElement("p", "models-detail-subnote", drafterLine);
            drafterNote.setAttribute("data-models-drafter-note-for", entry.id);
            bodyContainer.append(drafterNote);
        }
    }
    if (catalogRow && typeof isDownloadModelsRowInHuggingFaceFolder === "function"
        && isDownloadModelsRowInHuggingFaceFolder(catalogRow)) {
        bodyContainer.append(configurationElement("p", "models-detail-subnote",
            "Managed in your shared Hugging Face folder (remove in Finder so other apps keep working)."));
    }
    if (catalogRow) { bodyContainer.append(buildInstalledModelSpecsGrid(catalogRow)); }
}

function renderModelDetail(detailContainer, entry, tuningGroups) {
    const catalogRow = entry.isDiscovered ? catalogRowForInstalledModel(entry.id) : null;
    const actionsRow = entry.isDiscovered ? buildInstalledModelActions(entry, catalogRow) : null;
    const header = buildDrawerHeader(
        entry.isDiscovered ? "MODEL SETTINGS" : "SAVED SETTINGS",
        entry.id,
        isInstalledEntryLoaded(entry),
        actionsRow
    );
    const body = configurationElement("div", "models-drawer-body");
    if (entry.isDiscovered) {
        appendDrawerModelOverview(body, entry, catalogRow);
    } else {
        body.append(renderUninstalledModelNotice(entry));
    }
    if (!entry.servesChat && entry.settingCount === 0) {
        body.append(configurationElement("p", "tuning-empty",
            "No per-model generation settings apply to this model."));
        detailContainer.replaceChildren(header, body);
        return;
    }
    const isLoadedModel = isInstalledEntryLoaded(entry);
    const scope = {
        modelIdentifier: configurationEntryKeyForModel(configurationEditorState.workingDocument, entry.id),
        isLoadedModel
    };
    const isAdvancedGroup = (group) => CONFIGURATION_ADVANCED_TIERS.includes(group.tier);
    tuningGroups.filter((group) => !isAdvancedGroup(group))
        .forEach((group) => body.append(renderConfigurationGroup(group, scope)));
    body.append(tuningAdvancedToggle());
    if (configurationEditorState.isAdvancedOpen) {
        tuningGroups.filter(isAdvancedGroup)
            .forEach((group) => body.append(renderConfigurationGroup(group, scope)));
    }
    detailContainer.replaceChildren(header, body);
}
