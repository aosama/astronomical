// Astronomical Observatory configuration pages: draws the Settings page (settings
// that apply to the whole instance) and the Models page (a full-width local model
// manager table paired with a slide-over configuration drawer). Both pages read and
// write the one working copy owned by configuration.js, so edits save together.

const CONFIGURATION_ALL_MODELS_SCOPE = null;
const CONFIGURATION_ADVANCED_TIERS = ["advanced", "diagnostic"];
const renderedModelsNoticeSignatures = new WeakMap();
const renderedModelsKindChipSignatures = new WeakMap();

const MODELS_TABLE_COLUMNS = [
    { key: "name", label: "Model", className: "download-models-col-name" },
    { key: "kind", label: "Kind", className: "download-models-col-kind" },
    { key: "ram", label: "RAM", className: "download-models-col-ram" },
    { key: "disk", label: "Disk", className: "download-models-col-disk" }
];

// The memory control is static markup that memory-control.js wired once, and the page
// redraws its rows. The control is lifted out on first draw and set back into each new
// row, so its listeners and element ids survive every redraw.
function captureConfigurationMemoryControl() {
    if (configurationMemoryControlElement) { return; }
    const holder = document.getElementById("configuration-memory-control-holder");
    if (!holder) { return; }
    configurationMemoryControlElement = holder.firstElementChild;
    configurationMemoryStatusElement = configurationMemoryControlElement.querySelector("#maximum-mlx-memory-status");
}

function clearConfigurationPages() {
    document.getElementById("settings-groups").replaceChildren();
    document.getElementById("tuning-list").replaceChildren();
    document.getElementById("tuning-detail").replaceChildren();
}

function renderSettingsPage() {
    const groupsContainer = document.getElementById("settings-groups");
    const viewportScroll = typeof captureConfigurationViewportScroll === "function"
        ? captureConfigurationViewportScroll() : null;
    const groups = configurationPageGroups(configurationEditorState.schema, "settings",
        configurationEditorState.unavailableSettingPaths);
    const groupElements = groups.map((group) => renderConfigurationGroup(group,
        { modelIdentifier: CONFIGURATION_ALL_MODELS_SCOPE, isLoadedModel: false }));
    groupsContainer.replaceChildren(...groupElements);
    if (typeof restoreConfigurationViewportScroll === "function") {
        restoreConfigurationViewportScroll(viewportScroll);
    }
}

function configurationTuningEntries() {
    const state = configurationEditorState;
    return configurationTuningListEntries(state.discoveredModels, state.workingDocument,
        state.addedModelIdentifiers);
}

function resolveSelectedConfigurationModel(entries) {
    const currentLoadedIdentifier = typeof loadedModelId !== "undefined" ? loadedModelId : undefined;
    return configurationDefaultSelectedModel(
        entries, configurationEditorState.selectedModelIdentifier, currentLoadedIdentifier);
}

function selectConfigurationModel(modelIdentifier) {
    configurationEditorState.selectedModelIdentifier = modelIdentifier;
    configurationEditorState.isDrawerOpen = true;
    renderTuningPage();
}

function syncModelsDrawerVisibility() {
    const drawer = document.getElementById("models-drawer");
    const backdrop = document.getElementById("models-drawer-backdrop");
    const isOpen = Boolean(configurationEditorState.isDrawerOpen);
    if (drawer) { drawer.hidden = !isOpen; }
    if (backdrop) { backdrop.hidden = !isOpen; }
}

function catalogRowForInstalledModel(modelIdentifier) {
    if (typeof downloadModelsCatalogDocument === "undefined" || !downloadModelsCatalogDocument) {
        return null;
    }
    const catalogRows = typeof downloadModelsCatalogRowsFromDocument === "function"
        ? downloadModelsCatalogRowsFromDocument(downloadModelsCatalogDocument)
        : null;
    if (!Array.isArray(catalogRows)) { return null; }
    return catalogRows.find((catalogRow) =>
        downloadModelsRowName(catalogRow) === modelIdentifier || catalogRow.modelId === modelIdentifier
    ) || null;
}

function installedEntryKindKey(entry, catalogRow) {
    if (catalogRow && typeof downloadModelsKindKey === "function") {
        return downloadModelsKindKey(catalogRow);
    }
    return entry.servesChat ? "chat" : "other";
}

function installedEntryKindLabel(entry, catalogRow) {
    if (catalogRow && typeof downloadModelsKindLabel === "function") {
        return downloadModelsKindLabel(catalogRow);
    }
    return entry.servesChat ? "Chat" : "Model";
}

function isInstalledEntryLoaded(entry) {
    return typeof loadedModelId === "string" && loadedModelId === entry.id;
}

function isInstalledEntryEdited(entry) {
    return configurationModelHasUnsavedEdits(
        configurationEditorState.savedDocument, configurationEditorState.workingDocument, entry.id);
}

function renderModelsPageSummaryAndNotice(installedEntries) {
    const summaryElement = document.getElementById("models-page-summary");
    if (summaryElement) {
        let totalDiskBytes = 0;
        let countedBytes = false;
        let loadedCount = 0;
        for (const entry of installedEntries) {
            if (isInstalledEntryLoaded(entry)) { loadedCount += 1; }
            const catalogRow = catalogRowForInstalledModel(entry.id);
            if (catalogRow && catalogRow.approximateSizeBytes > 0) {
                totalDiskBytes += catalogRow.approximateSizeBytes;
                countedBytes = true;
            }
        }
        const summaryParts = [
            installedEntries.length === 1 ? "1 downloaded model" : `${installedEntries.length} downloaded models`
        ];
        if (countedBytes && typeof formatDownloadModelsCardSize === "function") {
            summaryParts.push(`${formatDownloadModelsCardSize(totalDiskBytes)} on disk`);
        }
        if (loadedCount > 0) {
            summaryParts.push(`${loadedCount} in memory`);
        }
        const nextSummaryText = summaryParts.join(" · ");
        if (summaryElement.textContent !== nextSummaryText) {
            summaryElement.textContent = nextSummaryText;
        }
    }
    renderModelsPageRemovalNotice();
}

function renderModelsPageRemovalNotice() {
    const noticeElement = document.getElementById("models-page-notice");
    if (!noticeElement) { return; }
    const catalogRows = typeof downloadModelsCatalogDocument !== "undefined" && downloadModelsCatalogDocument
        && typeof downloadModelsCatalogRowsFromDocument === "function"
        ? downloadModelsCatalogRowsFromDocument(downloadModelsCatalogDocument)
        : null;
    const removalNotice = Array.isArray(catalogRows) && typeof createDownloadModelsRemovalNotice === "function"
        ? createDownloadModelsRemovalNotice(catalogRows)
        : null;
    const updateFeedbackText = typeof downloadModelsUpdateCheckFeedbackText === "function"
        ? downloadModelsUpdateCheckFeedbackText()
        : "";
    const nextNoticeSignature = `${removalNotice ? removalNotice.textContent : ""}\n${updateFeedbackText}`;
    if (renderedModelsNoticeSignatures.get(noticeElement) === nextNoticeSignature) { return; }
    renderedModelsNoticeSignatures.set(noticeElement, nextNoticeSignature);
    const noticeChildren = [];
    if (removalNotice) { noticeChildren.push(removalNotice); }
    if (updateFeedbackText && typeof createDownloadModelsNotice === "function") {
        noticeChildren.push(createDownloadModelsNotice(
            updateFeedbackText,
            "download-models-notice download-models-notice-page"
        ));
    }
    noticeElement.replaceChildren(...noticeChildren);
    const shouldHideNotice = noticeChildren.length === 0;
    if (noticeElement.hidden !== shouldHideNotice) { noticeElement.hidden = shouldHideNotice; }
}

function renderModelsToolbar(installedEntries) {
    const toolbar = document.getElementById("models-toolbar");
    if (!toolbar) { return; }
    const shouldHideToolbar = installedEntries.length === 0;
    if (toolbar.hidden !== shouldHideToolbar) { toolbar.hidden = shouldHideToolbar; }
    if (installedEntries.length === 0) { return; }

    const chipsContainer = document.getElementById("models-kind-chips");
    if (chipsContainer) {
        const occupiedKindKeys = new Set(installedEntries.map((entry) =>
            installedEntryKindKey(entry, catalogRowForInstalledModel(entry.id))));
        const kindChips = [{ key: "all", label: "All" }];
        const allKinds = typeof DOWNLOAD_MODELS_FLAT_KINDS !== "undefined" ? DOWNLOAD_MODELS_FLAT_KINDS : [];
        for (const kind of allKinds) {
            if (occupiedKindKeys.has(kind.key)) { kindChips.push(kind); }
        }
        if (occupiedKindKeys.has("other")) { kindChips.push({ key: "other", label: "Other" }); }
        if (!kindChips.some((chip) => chip.key === configurationEditorState.installedKindFilter)) {
            configurationEditorState.installedKindFilter = "all";
        }
        const nextChipsSignature = `${configurationEditorState.installedKindFilter}|${kindChips.map((chip) => chip.key).join(",")}`;
        if (renderedModelsKindChipSignatures.get(chipsContainer) !== nextChipsSignature) {
            renderedModelsKindChipSignatures.set(chipsContainer, nextChipsSignature);
            chipsContainer.replaceChildren(...kindChips.map(createInstalledKindChip));
        }
    }

    const customizedWrap = document.getElementById("models-customized-toggle-wrap");
    const customizedInput = document.getElementById("models-customized-only");
    const hasCustomizedModel = installedEntries.some((entry) => entry.settingCount > 0 || isInstalledEntryEdited(entry));
    if (customizedWrap && customizedWrap.hidden !== !hasCustomizedModel) { customizedWrap.hidden = !hasCustomizedModel; }
    if (!hasCustomizedModel && configurationEditorState.installedCustomizedOnly) {
        configurationEditorState.installedCustomizedOnly = false;
        if (customizedInput) { customizedInput.checked = false; }
    }
}

function createInstalledKindChip(kindChip) {
    const isPressed = configurationEditorState.installedKindFilter === kindChip.key;
    const button = configurationElement(
        "button",
        isPressed ? "download-models-chip download-models-chip-pressed" : "download-models-chip",
        kindChip.label
    );
    button.type = "button";
    button.setAttribute("aria-pressed", String(isPressed));
    button.addEventListener("click", () => {
        configurationEditorState.installedKindFilter = kindChip.key;
        renderTuningPage();
    });
    return button;
}

function installedEntryMatchesFilters(entry, catalogRow) {
    const activeKind = configurationEditorState.installedKindFilter || "all";
    if (activeKind !== "all" && installedEntryKindKey(entry, catalogRow) !== activeKind) {
        return false;
    }
    if (configurationEditorState.installedCustomizedOnly
        && entry.settingCount === 0 && !isInstalledEntryEdited(entry)) {
        return false;
    }
    const searchQuery = configurationEditorState.installedSearchQuery || "";
    if (!searchQuery) { return true; }
    const kindTitle = installedEntryKindLabel(entry, catalogRow);
    const publisherText = catalogRow && typeof downloadModelsPublisher === "function"
        ? downloadModelsPublisher(catalogRow) : "";
    const tagText = catalogRow && typeof downloadModelsFactualTags === "function"
        ? downloadModelsFactualTags(catalogRow).join(" ") : "";
    return `${entry.id} ${kindTitle} ${publisherText} ${tagText}`.toLowerCase().includes(searchQuery);
}

function compareInstalledEntries(firstEntry, secondEntry) {
    const sortKey = configurationEditorState.installedSortKey || "default";
    const direction = configurationEditorState.installedSortAscending ? 1 : -1;
    const firstRow = catalogRowForInstalledModel(firstEntry.id);
    const secondRow = catalogRowForInstalledModel(secondEntry.id);
    if (sortKey === "default") {
        const firstLoadedRank = isInstalledEntryLoaded(firstEntry) ? 0 : 1;
        const secondLoadedRank = isInstalledEntryLoaded(secondEntry) ? 0 : 1;
        return (firstLoadedRank - secondLoadedRank)
            || firstEntry.id.localeCompare(secondEntry.id, undefined, { sensitivity: "base" });
    }
    let comparison = 0;
    if (sortKey === "ram") {
        comparison = (firstRow ? firstRow.approximateMemoryBytes : 0) - (secondRow ? secondRow.approximateMemoryBytes : 0);
    } else if (sortKey === "disk") {
        comparison = (firstRow ? firstRow.approximateSizeBytes : 0) - (secondRow ? secondRow.approximateSizeBytes : 0);
    } else if (sortKey === "kind") {
        comparison = installedEntryKindLabel(firstEntry, firstRow).localeCompare(installedEntryKindLabel(secondEntry, secondRow));
    } else {
        comparison = firstEntry.id.localeCompare(secondEntry.id, undefined, { sensitivity: "base" });
    }
    return (comparison * direction)
        || firstEntry.id.localeCompare(secondEntry.id, undefined, { sensitivity: "base" });
}

function toggleInstalledModelsSort(columnKey) {
    if (configurationEditorState.installedSortKey === columnKey) {
        configurationEditorState.installedSortAscending = !configurationEditorState.installedSortAscending;
    } else {
        configurationEditorState.installedSortKey = columnKey;
        configurationEditorState.installedSortAscending = columnKey !== "ram" && columnKey !== "disk";
    }
    renderTuningPage();
}

function createInstalledTableHeader() {
    const thead = document.createElement("thead");
    const headerRow = document.createElement("tr");
    for (const column of MODELS_TABLE_COLUMNS) {
        const headerCell = configurationElement("th", column.className);
        const isSorted = configurationEditorState.installedSortKey === column.key;
        const arrow = isSorted ? (configurationEditorState.installedSortAscending ? " ↑" : " ↓") : "";
        headerCell.setAttribute("aria-sort", isSorted ? (configurationEditorState.installedSortAscending ? "ascending" : "descending") : "none");
        const sortButton = configurationElement(
            "button",
            isSorted ? "download-models-sort-btn is-sorted" : "download-models-sort-btn",
            column.label + arrow
        );
        sortButton.type = "button";
        sortButton.addEventListener("click", () => toggleInstalledModelsSort(column.key));
        headerCell.append(sortButton);
        headerRow.append(headerCell);
    }
    headerRow.append(configurationElement("th", "models-col-actions", "Actions"));
    thead.append(headerRow);
    return thead;
}

function createInlineCopyIdButton(modelIdentifier) {
    const copyButton = configurationElement("button", "models-inline-copy", "Copy");
    copyButton.type = "button";
    copyButton.title = `Copy model ID (${modelIdentifier})`;
    copyButton.setAttribute("aria-label", `Copy model ID ${modelIdentifier}`);
    copyButton.addEventListener("click", (clickEvent) => {
        clickEvent.stopPropagation();
        if (typeof copyDownloadModelsTextToClipboard === "function") {
            void copyDownloadModelsTextToClipboard(modelIdentifier);
        }
        copyButton.textContent = "Copied";
        copyButton.classList.add("is-copied");
        setTimeout(() => {
            copyButton.textContent = "Copy";
            copyButton.classList.remove("is-copied");
        }, 1400);
    });
    return copyButton;
}

function createInstalledModelNameCell(entry, catalogRow) {
    const modelCell = configurationElement("td", "download-models-col-name");
    modelCell.setAttribute("data-models-name-cell-for", entry.id);
    const titleLine = configurationElement("div", "models-table-title-line");
    const nameButton = configurationElement("button", "download-models-table-name", entry.id);
    nameButton.type = "button";
    nameButton.addEventListener("click", () => selectConfigurationModel(entry.id));
    titleLine.append(nameButton, createInlineCopyIdButton(entry.id));
    if (isInstalledEntryLoaded(entry)) {
        titleLine.append(configurationElement("span", "download-models-in-memory", "In memory"));
    }
    if (catalogRow && typeof isDownloadModelsRowUpdating === "function" && isDownloadModelsRowUpdating(catalogRow)) {
        titleLine.append(configurationElement("span", "models-update-pill", "Updating…"));
    } else if (catalogRow && typeof downloadModelsRowAvailableUpdate === "function"
        && downloadModelsRowAvailableUpdate(catalogRow)) {
        titleLine.append(configurationElement("span", "models-update-pill", "Update available"));
    }
    if (isInstalledEntryEdited(entry)) {
        const editDot = configurationElement("i", "tuning-list-edit-dot");
        editDot.title = "Unsaved changes";
        titleLine.append(editDot);
    } else if (entry.settingCount > 0) {
        titleLine.append(configurationElement("span", "models-custom-pill", `${entry.settingCount} custom`));
    }

    const metaLine = configurationElement("div", "download-models-table-meta");
    const publisherText = catalogRow && typeof downloadModelsPublisher === "function"
        ? downloadModelsPublisher(catalogRow) : "";
    if (publisherText) {
        metaLine.append(configurationElement("span", "download-models-table-publisher", publisherText));
    }
    if (catalogRow && typeof downloadModelsFactualTags === "function") {
        for (const tagText of downloadModelsFactualTags(catalogRow)) {
            const tagClass = tagText === "Apple Neural Engine"
                ? "download-models-table-tag download-models-table-tag-ane"
                : "download-models-table-tag";
            metaLine.append(configurationElement("span", tagClass, tagText));
        }
    } else if (!catalogRow && /(?:^|[-_])ane(?:$|[-_])/i.test(entry.id || "")) {
        metaLine.append(configurationElement("span", "download-models-table-tag download-models-table-tag-ane", "Apple Neural Engine"));
    }
    if (catalogRow && typeof isDownloadModelsRowInHuggingFaceFolder === "function"
        && isDownloadModelsRowInHuggingFaceFolder(catalogRow)) {
        metaLine.append(configurationElement("span", "download-models-table-tag", "HF folder"));
    } else if (!catalogRow) {
        metaLine.append(configurationElement("span", "download-models-table-tag", "Local folder"));
    }
    const modelCellChildren = [titleLine, metaLine];
    const aneNoteText = isInstalledEntryLoaded(entry) && typeof loadedNeuralEngineVision === "object"
        ? installedModelAneVisionNoteText(loadedNeuralEngineVision)
        : "";
    if (aneNoteText) {
        const aneNoteElement = configurationElement("p", "download-models-installed-ane-note", aneNoteText);
        aneNoteElement.setAttribute("data-models-ane-note-for", entry.id);
        modelCellChildren.push(aneNoteElement);
    }
    modelCellChildren.push(createInstalledModelFinderLine(entry, catalogRow));
    modelCell.append(...modelCellChildren);
    return modelCell;
}

// Show in Finder is on every installed model row: the page names the model,
// never a path, and the daemon resolves the folder from the model ID, so the
// button works even for a copy the catalog does not list.
function createInstalledModelFinderLine(entry, catalogRow) {
    const finderLine = configurationElement("div", "models-finder-line");
    finderLine.append(createInstalledModelFinderButton(entry, catalogRow));
    return finderLine;
}

// The drawer and the models table share this one button, so a failed reveal
// and a later successful one both leave the label true to the last attempt.
function createInstalledModelFinderButton(entry, catalogRow, buttonStyle = "button-secondary models-row-btn") {
    const finderButton = configurationButton("Show in Finder", buttonStyle, async () => {
        if (typeof revealDownloadModelsModelInFinder !== "function") { return; }
        const revealed = await revealDownloadModelsModelInFinder({
            huggingfaceId: catalogRow ? catalogRow.huggingfaceId : "",
            modelId: entry.id,
        });
        finderButton.textContent = revealed ? "Show in Finder" : "Could not open Finder";
    });
    finderButton.title = `Show ${entry.id} in Finder`;
    return finderButton;
}

function createInstalledModelRamCell(catalogRow) {
    const ramCell = configurationElement("td", "download-models-col-ram");
    if (!catalogRow) {
        ramCell.textContent = "—";
        return ramCell;
    }
    const fitMeter = typeof createDownloadModelsFitMeter === "function"
        ? createDownloadModelsFitMeter(catalogRow) : null;
    if (fitMeter) {
        ramCell.append(fitMeter);
    } else if (typeof formatDownloadModelsCardSize === "function") {
        ramCell.textContent = formatDownloadModelsCardSize(catalogRow.approximateMemoryBytes);
    } else {
        ramCell.textContent = "—";
    }
    return ramCell;
}

function createInstalledModelRowActions(entry, catalogRow) {
    const actionCell = configurationElement("td", "models-col-actions");
    const actionGroup = configurationElement("div", "models-row-actions");
    if (catalogRow && typeof downloadModelsRowAvailableUpdate === "function"
        && downloadModelsRowAvailableUpdate(catalogRow)
        && !(typeof isDownloadModelsRowUpdating === "function" && isDownloadModelsRowUpdating(catalogRow))
        && typeof openDownloadModelsUpdateDialog === "function") {
        actionGroup.append(configurationButton("Update…", "button-primary models-row-btn models-row-update",
            () => openDownloadModelsUpdateDialog(catalogRow)));
    }
    if (entry.servesChat && typeof openThinTalkFromDownloadModels === "function") {
        actionGroup.append(configurationButton("Chat", "button-secondary models-row-btn",
            () => openThinTalkFromDownloadModels(entry.id)));
    } else if (catalogRow && catalogRow.supportsSpeech && typeof toggleDownloadModelsVoiceSample === "function") {
        const phase = downloadModelsVoiceSamplePhase(catalogRow.huggingfaceId);
        const voiceLabel = phase === "playing" ? "Stop" : phase === "loading" ? "Loading…" : "Play";
        actionGroup.append(configurationButton(voiceLabel, "button-secondary models-row-btn",
            () => { void toggleDownloadModelsVoiceSample(catalogRow); }));
    }
    const configureButton = configurationButton("Configure", "button-secondary models-row-btn",
        () => selectConfigurationModel(entry.id));
    if (configurationEditorState.isDrawerOpen && configurationEditorState.selectedModelIdentifier === entry.id) {
        configureButton.classList.add("is-active");
    }
    actionGroup.append(configureButton);
    if (catalogRow && typeof canRemoveDownloadModelsModelFromDisk === "function"
        && canRemoveDownloadModelsModelFromDisk(catalogRow)) {
        const trashButton = configurationElement("button", "models-row-trash", "Trash");
        trashButton.type = "button";
        trashButton.title = `Move ${entry.id} to Trash`;
        trashButton.disabled = typeof downloadModelsRemovalInFlightId !== "undefined"
            && downloadModelsRemovalInFlightId !== null;
        trashButton.addEventListener("click", () => askToRemoveDownloadModelsModel(catalogRow));
        if (typeof focusDownloadModelsRemovalControlIfRequested === "function") {
            focusDownloadModelsRemovalControlIfRequested(catalogRow, "remove", trashButton);
        }
        actionGroup.append(trashButton);
    }
    actionCell.append(actionGroup);
    return actionCell;
}

function createInstalledModelTableRows(entry) {
    const catalogRow = catalogRowForInstalledModel(entry.id);
    const isSelected = configurationEditorState.isDrawerOpen
        && configurationEditorState.selectedModelIdentifier === entry.id;
    const tableRow = configurationElement(
        "tr",
        isSelected ? "download-models-table-row is-expanded" : "download-models-table-row"
    );
    const kindCell = configurationElement("td", "download-models-col-kind", installedEntryKindLabel(entry, catalogRow));
    const diskText = catalogRow && typeof formatDownloadModelsCardSize === "function"
        ? formatDownloadModelsCardSize(catalogRow.approximateSizeBytes) : "—";
    const diskCell = configurationElement("td", "download-models-col-disk", diskText);
    tableRow.append(
        createInstalledModelNameCell(entry, catalogRow),
        kindCell,
        createInstalledModelRamCell(catalogRow),
        diskCell,
        createInstalledModelRowActions(entry, catalogRow)
    );
    const renderedRows = [tableRow];
    if (catalogRow && !configurationEditorState.isDrawerOpen) {
        const removalStrip = typeof createDownloadModelsRemovalStrip === "function"
            ? createDownloadModelsRemovalStrip(catalogRow) : null;
        const refusalText = typeof downloadModelsRemovalNoticeFor === "function"
            ? downloadModelsRemovalNoticeFor(catalogRow) : null;
        if (removalStrip || refusalText) {
            const subRow = configurationElement("tr", "models-table-removal-row");
            const subCell = document.createElement("td");
            subCell.colSpan = 5;
            if (removalStrip) { subCell.append(removalStrip); }
            if (refusalText && typeof createDownloadModelsNotice === "function") {
                subCell.append(createDownloadModelsNotice(refusalText));
            }
            subRow.append(subCell);
            renderedRows.push(subRow);
        }
    }
    return renderedRows;
}

function createInstalledModelsEmptyState() {
    const emptyCard = configurationElement("div", "models-empty-card");
    emptyCard.append(
        configurationElement("h3", "models-empty-title", "No downloaded models yet"),
        configurationElement("p", "models-empty-copy",
            "Download a model to run it locally on this Mac and configure its per-model settings here.")
    );
    const browseButton = configurationElement("button", "button button-primary", "Browse & download models");
    browseButton.type = "button";
    browseButton.dataset.observatoryOpens = "download-models";
    browseButton.addEventListener("click", () => {
        const downloadNav = document.querySelector('[data-observatory-destination="download-models"]');
        if (downloadNav) { downloadNav.click(); }
    });
    emptyCard.append(browseButton);
    return emptyCard;
}

function renderNotOnThisMacCard(notOnThisMacEntries) {
    const card = configurationElement("section", "models-uninstalled-card");
    const header = configurationElement("div", "tuning-list-section-header models-uninstalled-header");
    header.append(configurationElement("span", "tuning-list-section-label", "Not on this Mac"));
    const savedNotOnThisMacCount = notOnThisMacEntries.filter((entry) => entry.hasFileEntry).length;
    if (savedNotOnThisMacCount >= 2) {
        const removeAllButton = configurationElement("button", "tuning-list-section-action", "Remove all");
        removeAllButton.type = "button";
        removeAllButton.addEventListener("click", removeAllNotOnThisMacConfigurationModels);
        header.append(removeAllButton);
    }
    card.append(header);
    const chipList = configurationElement("div", "models-uninstalled-list");
    for (const entry of notOnThisMacEntries) {
        const chipButton = configurationElement("button", "models-uninstalled-chip");
        chipButton.type = "button";
        chipButton.append(configurationElement("span", "models-uninstalled-chip-name", entry.id));
        if (isInstalledEntryEdited(entry)) {
            const editDot = configurationElement("i", "tuning-list-edit-dot");
            editDot.title = "Unsaved changes";
            chipButton.append(editDot);
        } else if (entry.settingCount > 0) {
            chipButton.append(configurationElement("span", "tuning-list-count", `${entry.settingCount}`));
        }
        chipButton.addEventListener("click", () => selectConfigurationModel(entry.id));
        chipList.append(chipButton);
    }
    card.append(chipList);
    return card;
}

function tuningAddModelControl() {
    const footer = configurationElement("div", "models-manager-footer");
    const addButton = configurationElement("button", "tuning-list-add", "+ Pre-configure by model ID");
    addButton.type = "button";
    addButton.addEventListener("click", () => {
        const input = configurationElement("input", "configuration-input models-add-id-input");
        input.placeholder = "Model ID, then Enter";
        input.setAttribute("aria-label", "Add settings for a model by its ID");
        input.addEventListener("keydown", (keyEvent) => {
            if (keyEvent.key === "Escape") { renderTuningPage(); }
            const modelIdentifier = input.value.trim();
            if (keyEvent.key !== "Enter" || modelIdentifier === "") { return; }
            configurationEditorState.addedModelIdentifiers.push(modelIdentifier);
            selectConfigurationModel(modelIdentifier);
        });
        addButton.replaceWith(input);
        input.focus({ preventScroll: true });
    });
    footer.append(addButton);
    return footer;
}

function renderTuningList(entries) {
    const listContainer = document.getElementById("tuning-list");
    const { installedEntries, notOnThisMacEntries } = configurationTuningListSections(entries);
    renderModelsPageSummaryAndNotice(installedEntries);
    renderModelsToolbar(installedEntries);
    syncDefaultSettingsButtonState();

    // Build the full replacement children before swapping atomically so
    // #tuning-list never transiently collapses to zero height and clamps scroll.
    const listChildren = [];
    if (installedEntries.length === 0) {
        listChildren.push(createInstalledModelsEmptyState());
    } else {
        const visibleEntries = installedEntries
            .filter((entry) => installedEntryMatchesFilters(entry, catalogRowForInstalledModel(entry.id)))
            .sort(compareInstalledEntries);
        if (visibleEntries.length === 0) {
            listChildren.push(configurationElement("p", "download-models-no-matches",
                "No downloaded models match those filters."));
        } else {
            const surface = configurationElement("div", "download-models-table-surface");
            const table = configurationElement("table", "download-models-table models-table");
            const tbody = document.createElement("tbody");
            tbody.replaceChildren(...visibleEntries.flatMap(createInstalledModelTableRows));
            table.append(createInstalledTableHeader(), tbody);
            surface.append(table);
            listChildren.push(surface);
        }
    }
    const searchQuery = configurationEditorState.installedSearchQuery || "";
    if (notOnThisMacEntries.length > 0 && !searchQuery) {
        listChildren.push(renderNotOnThisMacCard(notOnThisMacEntries));
    }
    listChildren.push(tuningAddModelControl());
    listContainer.replaceChildren(...listChildren);
}

function syncDefaultSettingsButtonState() {
    const defaultsButton = document.getElementById("models-defaults-button");
    if (!defaultsButton || !configurationEditorState.schema) { return; }
    const defaultPaths = configurationDefaultsForAllModels(configurationEditorState.schema);
    const hasUnsavedDefaultEdit = configurationChangedPaths(
        configurationEditorState.savedDocument, configurationEditorState.workingDocument
    ).some((changedPath) => changedPath[0] !== CONFIGURATION_MODELS_KEY && defaultPaths.has(changedPath.join(".")));
    defaultsButton.classList.toggle("is-edited", hasUnsavedDefaultEdit);
}

function renderTuningPage() {
    const detailContainer = document.getElementById("tuning-detail");
    const scrollState = typeof captureModelsDrawerScrollState === "function"
        ? captureModelsDrawerScrollState(detailContainer) : null;
    const previousRenderedModelIdentifier = configurationEditorState.lastRenderedDrawerModelIdentifier;
    const entries = configurationTuningEntries();
    const previouslySelected = configurationEditorState.selectedModelIdentifier;
    const selectedIdentifier = resolveSelectedConfigurationModel(entries);
    if (configurationEditorState.isDrawerOpen
        && typeof previouslySelected === "string"
        && selectedIdentifier !== previouslySelected) {
        configurationEditorState.isDrawerOpen = false;
    }
    configurationEditorState.selectedModelIdentifier = selectedIdentifier;
    renderTuningList(entries);
    const tuningGroups = configurationPageGroups(configurationEditorState.schema, "tuning");
    const isAllModels = selectedIdentifier === CONFIGURATION_ALL_MODELS_SCOPE;
    const selectedEntry = isAllModels
        ? undefined
        : entries.find((entry) => entry.id === selectedIdentifier);
    const resetMenuState = configurationModelResetMenuState(selectedEntry);
    const resetMenuButton = document.getElementById("tuning-reset-model");
    resetMenuButton.hidden = resetMenuState.isHidden;
    resetMenuButton.textContent = resetMenuState.label;
    if (isAllModels) {
        renderAllModelsDetail(detailContainer, tuningGroups);
    } else if (selectedEntry) {
        renderModelDetail(detailContainer, selectedEntry, tuningGroups);
    } else {
        detailContainer.replaceChildren();
    }
    configurationEditorState.lastRenderedDrawerModelIdentifier = selectedIdentifier;
    syncModelsDrawerVisibility();
    if (typeof restoreModelsDrawerScrollState === "function") {
        restoreModelsDrawerScrollState(
            detailContainer,
            scrollState,
            previousRenderedModelIdentifier === selectedIdentifier
        );
    }
}

function renderConfigurationPages() {
    if (configurationEditorState.schema === null || configurationEditorState.workingDocument === null) { return; }
    captureConfigurationMemoryControl();
    renderSettingsPage();
    renderTuningPage();
}
