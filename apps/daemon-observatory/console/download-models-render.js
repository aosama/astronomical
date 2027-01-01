// Astronomical Observatory Models page assembly: what is on this Mac (or the
// first-visit choice when nothing is), then the Add a model list with its
// filter chips and search. All catalog values enter the document only through
// textContent and created elements.

const DOWNLOAD_MODELS_STARTER_CARDS = [
    { role: "chat", title: "Chat", promise: "Talk, write, and ask about photos." },
    { role: "image_generation", title: "Make pictures", promise: "Turn a written description into a picture." },
    { role: "coding", title: "Write code", promise: "Help writing, reading, and fixing code." }
];

function createDownloadModelsElement(tagName, className, text) {
    const element = document.createElement(tagName);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
}

function createDownloadModelsParagraph(className, text) {
    return createDownloadModelsElement("p", className, text);
}

function createDownloadModelsPageSections(catalogRows) {
    const activeDownloadRow = downloadModelsActiveDownloadRow(catalogRows);
    const pageSections = [];
    const linkedSection = createDownloadModelsLinkedSection(catalogRows);
    if (linkedSection) pageSections.push(linkedSection);
    if (activeDownloadRow !== null || hasDownloadModelsQueueEntries()) {
        pageSections.push(createDownloadModelsActiveTransferSection(activeDownloadRow, catalogRows));
    }
    const removalNotice = createDownloadModelsRemovalNotice(catalogRows);
    if (removalNotice) pageSections.push(removalNotice);
    const queueNotice = createDownloadModelsQueueNotice();
    if (queueNotice) pageSections.push(queueNotice);
    pageSections.push(createDownloadModelsAddSection(catalogRows));
    return pageSections;
}

function createDownloadModelsActiveTransferSection(activeDownloadRow, catalogRows) {
    const section = createDownloadModelsElement("section", "download-models-active-transfers");
    const list = createDownloadModelsElement("div", "download-models-list");
    const transferElements = [];
    if (activeDownloadRow) transferElements.push(createDownloadModelsDownloadBanner(activeDownloadRow));
    const queueList = createDownloadModelsQueueList(catalogRows);
    if (queueList) transferElements.push(queueList);
    list.replaceChildren(...transferElements);
    section.replaceChildren(list);
    return section;
}

// After a move to the Trash the model has no line under On this Mac left to
// carry the outcome, so it is announced at page level. A refusal stays on the
// line of the model it is about (see createDownloadModelsInstalledLine).
function createDownloadModelsRemovalNotice(catalogRows) {
    for (const catalogRow of catalogRows) {
        if (catalogRow.readyOnThisMac) continue;
        const noticeText = downloadModelsRemovalNoticeFor(catalogRow);
        if (noticeText) return createDownloadModelsNotice(noticeText, "download-models-notice download-models-notice-page");
    }
    return null;
}

// A removal outcome is announced to assistive technology; it changes once, not
// every few seconds like download progress.
function createDownloadModelsNotice(noticeText, className = "download-models-notice") {
    const notice = createDownloadModelsParagraph(className, noticeText);
    notice.setAttribute("role", "status");
    return notice;
}

// First visit: one question and three answers, each a single download, so a
// newcomer never has to read the catalog to get going.
function createDownloadModelsFirstVisitSection(catalogRows) {
    const section = createDownloadModelsElement("section", "download-models-first-visit");
    const cardGrid = createDownloadModelsElement("div", "download-models-starter-grid");
    const starterCards = [];
    for (const starterCard of DOWNLOAD_MODELS_STARTER_CARDS) {
        const starterRow = catalogRows.find(
            (catalogRow) => catalogRow.role === starterCard.role && catalogRow.getStarted
        );
        if (starterRow) {
            starterCards.push(createDownloadModelsStarterCard(starterCard, starterRow, starterCards.length === 0));
        }
    }
    cardGrid.replaceChildren(...starterCards);
    section.replaceChildren(
        createDownloadModelsElement("h3", "download-models-first-visit-title", "What would you like to do first?"),
        createDownloadModelsParagraph(
            "download-models-first-visit-lede",
            "Pick one. It downloads once, then runs entirely on this Mac. You can add the others any time."
        ),
        cardGrid
    );
    return section;
}

function createDownloadModelsStarterCard(starterCard, starterRow, isRecommended) {
    const card = createDownloadModelsElement(
        "article",
        isRecommended ? "download-models-starter-card download-models-starter-card-recommended" : "download-models-starter-card"
    );
    const cardChildren = [];
    if (isRecommended) {
        cardChildren.push(createDownloadModelsElement("span", "download-models-starter-tag", "Start here"));
    }
    cardChildren.push(
        createDownloadModelsElement("h4", "download-models-starter-title", starterCard.title),
        createDownloadModelsParagraph("download-models-starter-promise", starterCard.promise)
    );
    const pick = createDownloadModelsElement("div", "download-models-starter-pick");
    const pickChildren = [
        createDownloadModelsParagraph("download-models-starter-model", downloadModelsRowName(starterRow))
    ];
    const fitMeter = createDownloadModelsFitMeter(starterRow);
    if (fitMeter) pickChildren.push(fitMeter);
    pick.replaceChildren(...pickChildren);
    cardChildren.push(pick, createDownloadModelsGetButton(starterRow, isRecommended));
    card.replaceChildren(...cardChildren);
    return card;
}

// Suggested for this Mac: a few cards, each a model and why it would be better
// here. Only the first card's Get is the strong button, so the page asks for
// one decision at a time.
function createDownloadModelsSuggestionsSection(catalogRows) {
    const suggestions = downloadModelsSuggestionCards(downloadModelsCatalogDocument, catalogRows);
    if (suggestions.length === 0) return null;
    const section = createDownloadModelsElement("section", "download-models-suggestions");
    const cardGrid = createDownloadModelsElement("div", "download-models-suggestion-grid");
    cardGrid.replaceChildren(...suggestions.map(
        (suggestion, suggestionIndex) => createDownloadModelsSuggestionCard(suggestion, suggestionIndex === 0)
    ));
    section.replaceChildren(
        createDownloadModelsElement("h3", "download-models-suggestions-title", "Suggested for this Mac"),
        cardGrid
    );
    return section;
}

function createDownloadModelsSuggestionCard(suggestion, isFirst) {
    const card = createDownloadModelsElement(
        "article", "download-models-suggestion-card download-models-suggestion-" + suggestion.kind.replace(/_/g, "-")
    );
    const cardChildren = [
        createDownloadModelsElement("span", "download-models-suggestion-tag", suggestion.tag),
        createDownloadModelsParagraph("download-models-suggestion-model", downloadModelsRowName(suggestion.catalogRow)),
        createDownloadModelsParagraph("download-models-suggestion-reason", suggestion.reason)
    ];
    const fitMeter = createDownloadModelsFitMeter(suggestion.catalogRow);
    if (fitMeter) cardChildren.push(fitMeter);
    cardChildren.push(createDownloadModelsRowAction(suggestion.catalogRow, isFirst));
    card.replaceChildren(...cardChildren);
    return card;
}

const DOWNLOAD_MODELS_TABLE_SORT_COLUMNS = [
    { key: "name", label: "Model", align: "left" },
    { key: "kind", label: "Kind", align: "left" },
    { key: "ram", label: "RAM", align: "left" },
    { key: "disk", label: "Disk", align: "right" }
];

function createDownloadModelsAddSection(catalogRows) {
    const section = createDownloadModelsElement("section", "download-models-add");
    const filterChips = downloadModelsKindFilterChips(catalogRows);
    const activeFilterKey = filterChips.some((filterChip) => filterChip.key === downloadModelsActiveFilter)
        ? downloadModelsActiveFilter
        : "all";
    const visibleRows = downloadModelsCatalogTableRows(catalogRows, {
        activeKind: activeFilterKey,
        fitsOnly: downloadModelsFitsOnly,
        notInstalledOnly: downloadModelsNotInstalledOnly,
        searchQuery: downloadModelsSearchQuery,
        sortKey: downloadModelsSortKey,
        sortAscending: downloadModelsSortAscending,
        servingCeilingBytes: downloadModelsServingCeilingBytes
    });
    const sectionChildren = [
        createDownloadModelsAddHeading(),
        createDownloadModelsFilterBar(filterChips, activeFilterKey),
        createDownloadModelsTableSummaryLine(visibleRows.length, catalogRows.length)
    ];
    if (visibleRows.length === 0) {
        sectionChildren.push(createDownloadModelsParagraph(
            "download-models-no-matches",
            "No catalog models match the current filter."
        ));
    } else {
        sectionChildren.push(createDownloadModelsFlatTable(visibleRows));
    }
    section.replaceChildren(...sectionChildren);
    return section;
}

function createDownloadModelsTableSummaryLine(visibleCount, totalCount) {
    const summaryLine = createDownloadModelsElement("div", "download-models-table-summary");
    summaryLine.replaceChildren(
        createDownloadModelsElement("span", "", `Showing ${visibleCount} of ${totalCount} catalog models`),
        createDownloadModelsElement("span", "", "Click any column header to sort · Click a model for source & specs")
    );
    return summaryLine;
}

function createDownloadModelsFlatTable(visibleRows) {
    const tableSurface = createDownloadModelsElement("div", "download-models-table-surface");
    const table = createDownloadModelsElement("table", "download-models-table");
    const thead = document.createElement("thead");
    const headerRow = document.createElement("tr");
    for (const sortColumn of DOWNLOAD_MODELS_TABLE_SORT_COLUMNS) {
        const headerCell = createDownloadModelsElement("th", "download-models-col-" + sortColumn.key);
        const isSorted = downloadModelsSortKey === sortColumn.key;
        const arrow = isSorted ? (downloadModelsSortAscending ? " ↑" : " ↓") : "";
        headerCell.setAttribute("aria-sort", isSorted ? (downloadModelsSortAscending ? "ascending" : "descending") : "none");
        const sortButton = createDownloadModelsElement(
            "button",
            isSorted ? "download-models-sort-btn is-sorted" : "download-models-sort-btn",
            sortColumn.label + arrow
        );
        sortButton.type = "button";
        sortButton.addEventListener("click", () => {
            if (downloadModelsSortKey === sortColumn.key) {
                downloadModelsSortAscending = !downloadModelsSortAscending;
            } else {
                downloadModelsSortKey = sortColumn.key;
                downloadModelsSortAscending = true;
            }
            renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument);
        });
        headerCell.appendChild(sortButton);
        headerRow.appendChild(headerCell);
    }
    headerRow.appendChild(createDownloadModelsElement("th", "download-models-col-action", "Action"));
    thead.appendChild(headerRow);
    const tbody = document.createElement("tbody");
    for (const catalogRow of visibleRows) {
        for (const rowElement of createDownloadModelsTableRowElements(catalogRow)) {
            tbody.appendChild(rowElement);
        }
    }
    table.replaceChildren(thead, tbody);
    tableSurface.appendChild(table);
    return tableSurface;
}

// The memory figure sits beside the list because it is what every memory bar
// in the list is measured against; the free disk figure beside it is the other
// limit a download meets.
function createDownloadModelsAddHeading() {
    const heading = createDownloadModelsElement("div", "download-models-section-heading");
    const headingChildren = [];
    const metaText = downloadModelsAddHeadingMetaText(downloadModelsServingCeilingBytes, downloadModelsFreeDiskBytes());
    if (metaText) {
        const metaElement = createDownloadModelsElement("span", "download-models-section-meta", metaText);
        metaElement.setAttribute("data-download-models-add-meta", "true");
        headingChildren.push(metaElement);
    }
    heading.replaceChildren(...headingChildren);
    return heading;
}

// "This Mac gives models 36.5 GB of memory · 362 GB free for downloads".
// Free space is the figure downloads are checked against, which leaves out
// space macOS could free on request, so it can read lower than Finder.
function downloadModelsAddHeadingMetaText(servingCeilingBytes, freeDiskBytes) {
    const metaParts = [];
    if (servingCeilingBytes > 0) {
        metaParts.push("This Mac gives models " + formatDownloadModelsCardSize(servingCeilingBytes) + " of memory");
    }
    if (freeDiskBytes !== null) metaParts.push(formatDownloadModelsFreeDiskText(freeDiskBytes) + " free for downloads");
    return metaParts.join(" · ");
}

function createDownloadModelsFilterToggle(labelText, isChecked, onToggle) {
    const label = createDownloadModelsElement("label", "download-models-filter-toggle");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = isChecked;
    checkbox.addEventListener("change", () => {
        onToggle(checkbox.checked);
        renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument);
    });
    label.replaceChildren(checkbox, createDownloadModelsElement("span", "", labelText));
    return label;
}

function createDownloadModelsFilterBar(filterChips, activeFilterKey) {
    const filterBar = createDownloadModelsElement("div", "download-models-filter-bar");
    const chipGroup = createDownloadModelsElement("div", "download-models-chips");
    chipGroup.setAttribute("role", "group");
    chipGroup.setAttribute("aria-label", "Filter by kind");
    chipGroup.replaceChildren(...filterChips.map(
        (filterChip) => createDownloadModelsFilterChip(filterChip, activeFilterKey)
    ));
    const rightControls = createDownloadModelsElement("div", "download-models-filter-right");
    if (downloadModelsServingCeilingBytes > 0) {
        rightControls.appendChild(createDownloadModelsFilterToggle(
            "Fits in RAM",
            downloadModelsFitsOnly,
            (checked) => { downloadModelsFitsOnly = checked; }
        ));
    }
    rightControls.appendChild(createDownloadModelsFilterToggle(
        "Not installed",
        downloadModelsNotInstalledOnly,
        (checked) => { downloadModelsNotInstalledOnly = checked; }
    ));
    const searchInput = createDownloadModelsElement("input", "download-models-search");
    searchInput.id = "download-models-search";
    searchInput.type = "search";
    searchInput.placeholder = "Search model ID or publisher…";
    searchInput.setAttribute("aria-label", "Search models");
    const previousSearchInput = document.getElementById("download-models-search");
    searchInput.value = previousSearchInput ? previousSearchInput.value : downloadModelsSearchQuery;
    rightControls.appendChild(searchInput);
    filterBar.replaceChildren(chipGroup, rightControls);
    setTimeout(wireDownloadModelsControls, 0);
    return filterBar;
}

// Keeps the active kind filter pressed even while searching, matching how
// downloadModelsCatalogTableRows combines activeKind and searchQuery.
function createDownloadModelsFilterChip(filterDefinition, activeFilterKey) {
    const isPressed = activeFilterKey === filterDefinition.key;
    const chip = createDownloadModelsElement(
        "button",
        isPressed ? "download-models-chip download-models-chip-pressed" : "download-models-chip",
        filterDefinition.label
    );
    chip.type = "button";
    chip.setAttribute("aria-pressed", String(isPressed));
    chip.addEventListener("click", () => selectDownloadModelsFilter(filterDefinition.key));
    return chip;
}

function selectDownloadModelsFilter(filterKey) {
    downloadModelsActiveFilter = filterKey;
    renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument);
}

function createDownloadModelsCatalogSection(catalogSection, catalogRows) {
    const sectionRows = catalogRows.filter(
        (catalogRow) => downloadModelsSectionKey(catalogRow) === catalogSection.key
            && downloadModelsRowMatchesQuery(catalogRow, downloadModelsSearchQuery)
    );
    if (sectionRows.length === 0) return null;
    const section = createDownloadModelsElement("section", "download-models-group");
    const heading = createDownloadModelsElement("div", "download-models-group-heading");
    heading.replaceChildren(
        createDownloadModelsElement("h4", "", catalogSection.title),
        createDownloadModelsElement("span", "download-models-group-note", catalogSection.note)
    );
    const rowList = createDownloadModelsElement("div", "download-models-list");
    rowList.replaceChildren(...downloadModelsFoldedRows(sectionRows).flatMap(createDownloadModelsFoldedRowElements));
    section.replaceChildren(heading, rowList);
    return section;
}


// A bar for the share of this Mac's model memory the model uses, plus the
// factual label: "23.0 of 36.5 GB" when it fits, "<size> GB · Streams from SSD"
// with a striped accent bar when streaming, or "<size> GB · Exceeds RAM" /
// "Above limit" with a hollow bar when it exceeds the ceiling without streaming.
function createDownloadModelsFitMeter(catalogRow) {
    const fitOutcome = downloadModelsFitOutcome(
        catalogRow, downloadModelsServingCeilingBytes, downloadModelsCeilingIsUserLimit
    );
    if (fitOutcome === null) return null;
    const meter = createDownloadModelsElement("span", "download-models-fit download-models-fit-" + fitOutcome);
    const bar = createDownloadModelsElement("span", "download-models-fit-bar");
    bar.setAttribute("aria-hidden", "true");
    const barFill = createDownloadModelsElement("span", "download-models-fit-bar-fill");
    barFill.style.width = downloadModelsMemoryBarPercent(catalogRow, downloadModelsServingCeilingBytes) + "%";
    bar.replaceChildren(barFill);
    meter.replaceChildren(
        createDownloadModelsElement(
            "span",
            "download-models-fit-label",
            downloadModelsFitLabel(catalogRow, downloadModelsServingCeilingBytes, downloadModelsCeilingIsUserLimit)
        ),
        bar
    );
    return meter;
}

// A lead row, then either a control that shows its other builds or the builds
// themselves under it. Most people want one build of a model; the others are a
// click away and each keeps its own name.
function createDownloadModelsFoldedRowElements(foldedRow) {
    const rowElements = [createDownloadModelsModelRow(foldedRow.catalogRow)];
    if (foldedRow.buildRows.length === 0) return rowElements;
    const leadModelId = foldedRow.catalogRow.modelId;
    const isUnfolded = downloadModelsUnfoldedLeadIds.includes(leadModelId) || Boolean(downloadModelsSearchQuery);
    if (!downloadModelsSearchQuery) {
        rowElements.push(createDownloadModelsFoldToggle(leadModelId, foldedRow.buildRows.length, isUnfolded));
    }
    if (isUnfolded) {
        const buildRows = [...foldedRow.buildRows].sort(
            (smallerRow, largerRow) => smallerRow.approximateMemoryBytes - largerRow.approximateMemoryBytes
        );
        for (const buildRow of buildRows) {
            rowElements.push(createDownloadModelsModelRow(buildRow, foldedRow.catalogRow));
        }
    }
    return rowElements;
}

function createDownloadModelsFoldToggle(leadModelId, buildCount, isUnfolded) {
    const buildsText = buildCount === 1 ? "1 other build" : buildCount + " other builds";
    const toggle = createDownloadModelsElement(
        "button",
        "download-models-fold-toggle",
        (isUnfolded ? "Hide " : "Show ") + buildsText + " of this model"
    );
    toggle.type = "button";
    toggle.setAttribute("aria-expanded", String(isUnfolded));
    toggle.addEventListener("click", () => {
        downloadModelsUnfoldedLeadIds = isUnfolded
            ? downloadModelsUnfoldedLeadIds.filter((unfoldedLeadId) => unfoldedLeadId !== leadModelId)
            : [...downloadModelsUnfoldedLeadIds, leadModelId];
        renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument);
    });
    return toggle;
}

// The button carries the size, the one number people weigh before a download.
function createDownloadModelsGetButton(catalogRow, isPrimary = true) {
    const getButton = downloadModelsActionButton(
        "Get · " + formatDownloadModelsCardSize(catalogRow.approximateSizeBytes),
        "start",
        catalogRow.huggingfaceId,
        "download-models-download-button"
    );
    getButton.className = (isPrimary ? "button button-primary" : "button button-secondary")
        + " download-models-download-button";
    focusDownloadModelsRemovalControlIfRequested(catalogRow, "download", getButton);
    return getButton;
}
