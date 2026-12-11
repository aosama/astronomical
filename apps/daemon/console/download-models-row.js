// Astronomical Observatory Models page: one row of the Add a model list. A row
// is one model, named by its model ID; the speed meter, the action and the
// details all describe that one download.

// A build folded under its lead passes that lead, so the row can say what sets
// the build apart.
function createDownloadModelsModelRow(catalogRow, leadRow = null) {
    const isExpanded = downloadModelsExpandedModelId === catalogRow.modelId;
    const rowClassNames = ["download-models-row"];
    if (isExpanded) rowClassNames.push("download-models-row-expanded");
    if (leadRow) rowClassNames.push("download-models-row-build");
    const row = createDownloadModelsElement("article", rowClassNames.join(" "));
    // On this Mac's Details scrolls here.
    row.id = "download-models-row-" + catalogRow.modelId;
    const rowLine = createDownloadModelsElement("div", "download-models-row-line");
    const rowControls = createDownloadModelsElement("div", "download-models-row-controls");
    const fitSlot = createDownloadModelsElement("div", "download-models-row-fit");
    const fitMeter = createDownloadModelsFitMeter(catalogRow);
    if (fitMeter) fitSlot.appendChild(fitMeter);
    const actionSlot = createDownloadModelsElement("div", "download-models-row-action");
    // List rows carry a quiet Get: the strong button belongs to the one model
    // the page suggests first, so a long list does not read as twenty calls to act.
    actionSlot.appendChild(createDownloadModelsRowAction(catalogRow, false));
    rowControls.replaceChildren(fitSlot, actionSlot);
    rowLine.replaceChildren(createDownloadModelsRowIdentity(catalogRow, isExpanded, leadRow), rowControls);
    row.appendChild(rowLine);
    if (isExpanded) row.appendChild(createDownloadModelsRowDetails(catalogRow));
    return row;
}

// The name is the control that opens the details, so the row needs no separate
// Details button competing with Get.
function createDownloadModelsRowIdentity(catalogRow, isExpanded, leadRow) {
    const identity = createDownloadModelsElement("div", "download-models-row-identity");
    const nameButton = createDownloadModelsElement("button", "download-models-row-name", downloadModelsRowName(catalogRow));
    nameButton.type = "button";
    nameButton.setAttribute("aria-expanded", String(isExpanded));
    nameButton.addEventListener("click", () => {
        downloadModelsExpandedModelId = isExpanded ? null : catalogRow.modelId;
        renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument);
    });
    const identityChildren = [nameButton];
    const differenceText = leadRow ? downloadModelsBuildDifferenceText(catalogRow, leadRow) : null;
    if (differenceText) {
        identityChildren.push(createDownloadModelsParagraph("download-models-row-difference", differenceText));
    }
    const summaryText = catalogRow.summary || catalogRow.description;
    if (summaryText) {
        identityChildren.push(createDownloadModelsParagraph("download-models-row-summary", summaryText));
    }
    const abilitiesText = downloadModelsAbilitiesText(catalogRow);
    if (abilitiesText) {
        identityChildren.push(createDownloadModelsParagraph("download-models-row-abilities", abilitiesText));
    }
    identity.replaceChildren(...identityChildren);
    return identity;
}

// Exactly one of: it is here, it is on its way, or Get. The controls of a
// download in flight live in its banner under On this Mac, not on the row.
function createDownloadModelsRowAction(catalogRow, isPrimary = true) {
    if (catalogRow.readyOnThisMac) {
        return createDownloadModelsElement("span", "download-models-row-status download-models-row-status-ready", "On this Mac");
    }
    const waitingPosition = downloadModelsWaitingPosition(catalogRow.huggingfaceId);
    if (waitingPosition !== null) {
        return createDownloadModelsElement(
            "span", "download-models-row-status", downloadModelsWaitingStatusText(waitingPosition)
        );
    }
    const downloadState = downloadModelsRowDownloadState(catalogRow);
    if (downloadState && downloadState !== "idle") {
        return createDownloadModelsElement(
            "span", "download-models-row-status", downloadModelsRowStatusText(catalogRow, downloadState)
        );
    }
    return createDownloadModelsGetButton(catalogRow, isPrimary);
}

function downloadModelsRowStatusText(catalogRow, downloadState) {
    const isCurrentDownload = downloadModelsCurrentDownload.huggingface_id === catalogRow.huggingfaceId;
    const percentText = isCurrentDownload && downloadModelsCurrentDownload.bytes_total > 0
        ? " · " + downloadModelsProgressPercent(downloadModelsCurrentDownload) + "%"
        : "";
    if (downloadState === "paused") return "Paused" + percentText;
    if (downloadState === "failed") return "Stopped";
    if (downloadState === "verifying" || downloadState === "publishing") return "Almost ready";
    if (downloadState === "downloading") return "Downloading" + percentText;
    return "Getting ready";
}

function createDownloadModelsRowDetails(catalogRow) {
    const details = createDownloadModelsElement("div", "download-models-row-details");
    const prose = createDownloadModelsElement("div", "download-models-row-prose");
    const proseChildren = [];
    if (catalogRow.description) {
        proseChildren.push(createDownloadModelsParagraph("download-models-row-description", catalogRow.description));
    }
    const fitOutcome = downloadModelsFitOutcome(
        catalogRow, downloadModelsServingCeilingBytes, downloadModelsCeilingIsUserLimit
    );
    if (fitOutcome !== null) {
        const fitCopy = DOWNLOAD_MODELS_FIT_COPY[fitOutcome];
        proseChildren.push(createDownloadModelsParagraph(
            "download-models-row-fit-explanation", fitCopy.label + ". " + fitCopy.explanation
        ));
    }
    prose.replaceChildren(...proseChildren);
    const facts = createDownloadModelsElement("div", "download-models-row-facts");
    const factChildren = [createDownloadModelsFactList(catalogRow)];
    const locationActions = createDownloadModelsLocationActions(catalogRow);
    if (locationActions) factChildren.push(locationActions);
    facts.replaceChildren(...factChildren);
    details.replaceChildren(prose, facts);
    return details;
}

// Everything technical lives here, one click below the plain row: the people
// who want the compression scheme or where the files come from know to open it.
// The Hugging Face identity is shown as a source, not as another name.
function downloadModelsFactEntries(catalogRow) {
    const factEntries = [
        ["Download", formatDownloadModelsCardSize(catalogRow.approximateSizeBytes)],
        ["Memory while running", formatDownloadModelsCardSize(catalogRow.approximateMemoryBytes)]
    ];
    const rememberedWordsText = downloadModelsRememberedWordsText(catalogRow.contextWindow);
    if (rememberedWordsText) factEntries.push(["Remembers", rememberedWordsText]);
    if (catalogRow.quantizationLabel) factEntries.push(["Compression", catalogRow.quantizationLabel]);
    if (catalogRow.upstreamLicense) factEntries.push(["License", catalogRow.upstreamLicense]);
    factEntries.push(["Downloaded from", catalogRow.huggingfaceId]);
    const destinationPath = downloadModelsDestinationPath(catalogRow);
    if (destinationPath) {
        factEntries.push([catalogRow.readyOnThisMac ? "Saved in" : "Will be saved in", destinationPath]);
    }
    return factEntries;
}

function createDownloadModelsFactList(catalogRow) {
    const factList = createDownloadModelsElement("dl", "download-models-fact-list");
    for (const [factLabel, factText] of downloadModelsFactEntries(catalogRow)) {
        factList.appendChild(createDownloadModelsElement("dt", "", factLabel));
        factList.appendChild(createDownloadModelsElement("dd", "", factText));
    }
    return factList;
}

// Finder can only show a folder that exists, so Show in Finder appears once the
// model is on this Mac; before that the path is where it will be saved.
function createDownloadModelsLocationActions(catalogRow) {
    const destinationPath = downloadModelsDestinationPath(catalogRow);
    if (!destinationPath) return null;
    const actionRow = createDownloadModelsElement("div", "download-models-location-actions");
    const copyButton = createDownloadModelsElement(
        "button", "button button-secondary download-models-copy-path-button", "Copy Path"
    );
    copyButton.type = "button";
    copyButton.addEventListener("click", () => copyDownloadModelsTextToClipboard(destinationPath));
    const actionButtons = catalogRow.readyOnThisMac
        ? [createDownloadModelsRevealButton(catalogRow.huggingfaceId), copyButton]
        : [copyButton];
    actionRow.replaceChildren(...actionButtons);
    return actionRow;
}

const LIBRARY_REVEAL_URL = "/v1/library/reveal";

// The page names the model, never a path: the daemon resolves the folder from
// its own discovery and download state and asks Finder to select it. A string
// is a Hugging Face identity; an object may also name the engine's model ID,
// which is how a copy the catalog does not list is still revealed. Returns
// whether Finder accepted the request.
async function revealDownloadModelsModelInFinder(modelIdentity) {
    const revealRequest = revealRequestForModelIdentity(modelIdentity);
    if (!revealRequest) return false;
    try {
        const revealResponse = await fetch(LIBRARY_REVEAL_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(revealRequest)
        });
        return revealResponse.ok;
    } catch {
        return false;
    }
}

function revealRequestForModelIdentity(modelIdentity) {
    if (typeof modelIdentity === "string" && modelIdentity) {
        return { huggingface_id: modelIdentity };
    }
    if (!modelIdentity || typeof modelIdentity !== "object") return null;
    const revealRequest = {};
    if (typeof modelIdentity.huggingfaceId === "string" && modelIdentity.huggingfaceId) {
        revealRequest.huggingface_id = modelIdentity.huggingfaceId;
    }
    if (typeof modelIdentity.modelId === "string" && modelIdentity.modelId) {
        revealRequest.model_id = modelIdentity.modelId;
    }
    return Object.keys(revealRequest).length > 0 ? revealRequest : null;
}

function createDownloadModelsRevealButton(huggingfaceId) {
    const revealButton = createDownloadModelsElement(
        "button", "button button-secondary download-models-reveal-button", "Show in Finder"
    );
    revealButton.type = "button";
    revealButton.addEventListener("click", async () => {
        const isRevealed = await revealDownloadModelsModelInFinder(huggingfaceId);
        if (!isRevealed) revealButton.textContent = "Could not open Finder";
    });
    return revealButton;
}

async function copyDownloadModelsTextToClipboard(copiedText) {
    try {
        await navigator.clipboard.writeText(copiedText);
    } catch {
        // Clipboard may be unavailable without a secure context or user gesture.
    }
}

// One flat table row (plus optional inline specs row) on the Download page.
function createDownloadModelsTableRowElements(catalogRow) {
    const isExpanded = downloadModelsExpandedModelId === catalogRow.modelId;
    const tableRow = createDownloadModelsElement(
        "tr",
        isExpanded ? "download-models-table-row is-expanded" : "download-models-table-row"
    );
    tableRow.id = "download-models-row-" + catalogRow.modelId;

    const modelCell = createDownloadModelsElement("td", "download-models-col-name");
    const nameButton = createDownloadModelsElement(
        "button",
        "download-models-table-name",
        downloadModelsRowName(catalogRow)
    );
    nameButton.type = "button";
    nameButton.setAttribute("aria-expanded", String(isExpanded));
    nameButton.addEventListener("click", () => {
        downloadModelsExpandedModelId = isExpanded ? null : catalogRow.modelId;
        renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument);
    });
    const metaLine = createDownloadModelsElement("div", "download-models-table-meta");
    const publisherText = downloadModelsPublisher(catalogRow);
    if (publisherText) {
        metaLine.appendChild(createDownloadModelsElement("span", "download-models-table-publisher", publisherText));
    }
    for (const tagText of downloadModelsFactualTags(catalogRow)) {
        metaLine.appendChild(createDownloadModelsElement("span", "download-models-table-tag", tagText));
    }
    modelCell.replaceChildren(nameButton, metaLine);

    const kindCell = createDownloadModelsElement("td", "download-models-col-kind", downloadModelsKindLabel(catalogRow));
    const precisionCell = createDownloadModelsElement(
        "td",
        "download-models-col-precision",
        downloadModelsShortPrecisionLabel(catalogRow)
    );

    const ramCell = createDownloadModelsElement("td", "download-models-col-ram");
    const fitMeter = createDownloadModelsFitMeter(catalogRow);
    if (fitMeter) {
        ramCell.appendChild(fitMeter);
    } else {
        ramCell.textContent = formatDownloadModelsCardSize(catalogRow.approximateMemoryBytes);
    }

    const diskCell = createDownloadModelsElement(
        "td",
        "download-models-col-disk",
        formatDownloadModelsCardSize(catalogRow.approximateSizeBytes)
    );

    const actionCell = createDownloadModelsElement("td", "download-models-col-action");
    actionCell.appendChild(createDownloadModelsCatalogTableAction(catalogRow));

    tableRow.replaceChildren(modelCell, kindCell, precisionCell, ramCell, diskCell, actionCell);
    if (!isExpanded) return [tableRow];
    return [tableRow, createDownloadModelsTableDetailsRow(catalogRow)];
}

function createDownloadModelsCatalogTableAction(catalogRow) {
    if (isDownloadModelsRowOnThisMac(catalogRow)) {
        const configureButton = createDownloadModelsElement(
            "button",
            "button button-secondary download-models-configure-link",
            "✓ Configure →"
        );
        configureButton.type = "button";
        configureButton.addEventListener("click", () => {
            if (typeof openObservatoryModelsPageForModel === "function") {
                openObservatoryModelsPageForModel(downloadModelsRowName(catalogRow));
            }
        });
        return configureButton;
    }
    const waitingPosition = downloadModelsWaitingPosition(catalogRow.huggingfaceId);
    if (waitingPosition !== null) {
        return createDownloadModelsElement(
            "span", "download-models-row-status", downloadModelsWaitingStatusText(waitingPosition)
        );
    }
    const downloadState = downloadModelsRowDownloadState(catalogRow);
    if (downloadState && downloadState !== "idle") {
        return createDownloadModelsElement(
            "span", "download-models-row-status", downloadModelsRowStatusText(catalogRow, downloadState)
        );
    }
    const getButton = downloadModelsActionButton(
        "Get", "start", catalogRow.huggingfaceId, "download-models-download-button"
    );
    if (typeof focusDownloadModelsRemovalControlIfRequested === "function") {
        focusDownloadModelsRemovalControlIfRequested(catalogRow, "download", getButton);
    }
    return getButton;
}

function createDownloadModelsTableDetailsRow(catalogRow) {
    const detailsRow = createDownloadModelsElement("tr", "download-models-table-details-row");
    const detailsCell = document.createElement("td");
    detailsCell.colSpan = 6;
    const container = createDownloadModelsElement("div", "download-models-table-details");

    const factEntries = [
        ["Precision", catalogRow.quantizationLabel || "—"],
        ["Memory while running", formatDownloadModelsCardSize(catalogRow.approximateMemoryBytes)],
        ["Streaming floor", catalogRow.minimumMemoryBytes ? formatDownloadModelsCardSize(catalogRow.minimumMemoryBytes) : "None (must fit in RAM)"],
        ["Download", formatDownloadModelsCardSize(catalogRow.approximateSizeBytes)]
    ];
    if (catalogRow.contextWindow) {
        factEntries.push(["Context", catalogRow.contextWindow.toLocaleString("en-US") + " tokens"]);
    }
    if (catalogRow.upstreamLicense) {
        factEntries.push(["License", catalogRow.upstreamLicense]);
    }
    factEntries.push(["Hugging Face", catalogRow.huggingfaceId]);
    const destinationPath = downloadModelsDestinationPath(catalogRow);
    if (destinationPath) {
        factEntries.push([catalogRow.readyOnThisMac ? "Saved in" : "Will be saved in", destinationPath]);
    }

    const factList = createDownloadModelsElement("dl", "download-models-fact-list");
    for (const [factLabel, factValue] of factEntries) {
        factList.appendChild(createDownloadModelsElement("dt", "", factLabel));
        factList.appendChild(createDownloadModelsElement("dd", "", factValue));
    }

    const actions = createDownloadModelsElement("div", "download-models-location-actions");
    const copyIdButton = createDownloadModelsElement("button", "button button-secondary", "Copy model ID");
    copyIdButton.type = "button";
    copyIdButton.addEventListener("click", () => {
        void copyDownloadModelsTextToClipboard(downloadModelsRowName(catalogRow));
        copyIdButton.textContent = "Copied";
        setTimeout(() => { copyIdButton.textContent = "Copy model ID"; }, 1400);
    });
    actions.appendChild(copyIdButton);
    if (typeof openDownloadModelsOnHuggingFace === "function") {
        const hfButton = createDownloadModelsElement("button", "button button-secondary", "Open on Hugging Face");
        hfButton.type = "button";
        hfButton.addEventListener("click", () => openDownloadModelsOnHuggingFace(catalogRow));
        actions.appendChild(hfButton);
    }
    if (catalogRow.readyOnThisMac) {
        actions.appendChild(createDownloadModelsRevealButton(catalogRow.huggingfaceId));
    }

    container.replaceChildren(factList, actions);
    detailsCell.appendChild(container);
    detailsRow.appendChild(detailsCell);
    return detailsRow;
}
