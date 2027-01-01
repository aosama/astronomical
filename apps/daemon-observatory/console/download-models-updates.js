// Astronomical Observatory model update prompts and on-demand Hugging Face checks.
// Uses a native modal <dialog> so top-layer modality, Escape dismissal, and focus
// restoration work natively. Every value enters the DOM via textContent.

const LIBRARY_UPDATES_CHECK_URL = "/v1/library/updates/check";
const LIBRARY_UPDATES_APPLY_URL = "/v1/library/updates/apply";
const LIBRARY_UPDATES_DEFER_URL = "/v1/library/updates/defer";
const MODEL_UPDATE_DIALOG_TITLE_ID = "model-update-permission-title";

let downloadModelsActiveUpdateRow = null;
let downloadModelsUpdateDialogError = "";
let downloadModelsUpdateDialogBusy = false;
let downloadModelsUpdateCheckInFlight = false;
let downloadModelsUpdateCheckStatus = "";

function parseDownloadModelsAvailableUpdate(rawUpdate) {
    if (!rawUpdate || typeof rawUpdate !== "object") return null;
    if (typeof rawUpdate.available_revision !== "string"
        || !/^[0-9a-f]{40}$/i.test(rawUpdate.available_revision)
        || !Number.isSafeInteger(rawUpdate.approximate_size_bytes)
        || rawUpdate.approximate_size_bytes <= 0) {
        return null;
    }
    return {
        installedRevision: typeof rawUpdate.installed_revision === "string"
            ? rawUpdate.installed_revision
            : null,
        availableRevision: rawUpdate.available_revision,
        source: rawUpdate.source === "catalog" ? "catalog" : "hugging_face",
        approximateSizeBytes: rawUpdate.approximate_size_bytes,
        replacesExistingInPlace: rawUpdate.replaces_existing_in_place === true,
        reminderDeferredUntilUnixMillis: Number.isSafeInteger(rawUpdate.reminder_deferred_until_unix_millis)
            ? rawUpdate.reminder_deferred_until_unix_millis
            : null
    };
}

function downloadModelsRowAvailableUpdate(catalogRow) {
    return catalogRow?.availableUpdate || null;
}

function isDownloadModelsRowUpdating(catalogRow) {
    if (!catalogRow) return false;
    return downloadModelsCurrentDownload.huggingface_id === catalogRow.huggingfaceId
        && DOWNLOAD_MODELS_ACTIVE_STATES.includes(downloadModelsCurrentDownload.state);
}

function downloadModelsUpdateCheckFeedbackText() {
    return downloadModelsUpdateCheckStatus;
}

function wireDownloadModelsUpdates() {
    const checkButton = document.getElementById("models-check-updates-button");
    if (checkButton) {
        checkButton.addEventListener("click", () => {
            void checkDownloadModelsForUpdates();
        });
    }
    const dialog = document.getElementById("model-update-permission-dialog");
    if (dialog) {
        dialog.setAttribute("aria-labelledby", MODEL_UPDATE_DIALOG_TITLE_ID);
        dialog.addEventListener("close", () => {
            dialog.returnValue = "";
            downloadModelsActiveUpdateRow = null;
            downloadModelsUpdateDialogError = "";
            downloadModelsUpdateDialogBusy = false;
        });
    }
}

function openDownloadModelsUpdateDialog(catalogRow) {
    const availableUpdate = downloadModelsRowAvailableUpdate(catalogRow);
    const dialog = document.getElementById("model-update-permission-dialog");
    if (!availableUpdate || !dialog) return;
    downloadModelsActiveUpdateRow = catalogRow;
    downloadModelsUpdateDialogError = "";
    downloadModelsUpdateDialogBusy = false;
    renderDownloadModelsUpdateDialog(dialog, catalogRow, availableUpdate);
    if (typeof dialog.showModal === "function") {
        dialog.showModal();
    } else {
        dialog.setAttribute("open", "");
    }
}

function closeDownloadModelsUpdateDialog() {
    const dialog = document.getElementById("model-update-permission-dialog");
    if (!dialog) return;
    if (typeof dialog.close === "function" && dialog.open) {
        dialog.close();
    } else {
        dialog.removeAttribute("open");
        dialog.returnValue = "";
        downloadModelsActiveUpdateRow = null;
        downloadModelsUpdateDialogError = "";
        downloadModelsUpdateDialogBusy = false;
    }
}

function renderDownloadModelsUpdateDialog(dialog, catalogRow, availableUpdate) {
    const modelName = downloadModelsRowName(catalogRow);
    const heading = createDownloadModelsElement(
        "h1",
        "model-update-dialog-title",
        "Newer version of " + modelName
    );
    heading.id = MODEL_UPDATE_DIALOG_TITLE_ID;
    const lead = createDownloadModelsParagraph(
        "model-update-dialog-lead",
        "A newer version of this model was published on Hugging Face. Newer releases are usually better than the existing copy on your Mac — with fixes, improved quality or speed, and expanded capabilities."
    );
    const revisionText = availableUpdate.installedRevision
        ? availableUpdate.installedRevision.slice(0, 7) + " → " + availableUpdate.availableRevision.slice(0, 7)
        : "New revision " + availableUpdate.availableRevision.slice(0, 7);
    const sourceText = availableUpdate.source === "catalog" ? "Release catalog" : "Hugging Face";
    const meta = createDownloadModelsParagraph(
        "model-update-dialog-meta",
        catalogRow.huggingfaceId
            + " · " + formatDownloadModelsCardSize(availableUpdate.approximateSizeBytes)
            + " · " + sourceText
            + " · " + revisionText
    );
    const safetyNote = createDownloadModelsParagraph(
        "model-update-dialog-note",
        availableUpdate.replacesExistingInPlace
            ? "Your existing copy stays usable while the update downloads and verifies. Once verified, the older folder moves safely to Trash."
            : "Astronomical will download and verify the newer version into its models folder while your existing copy stays usable."
    );
    const bodyChildren = [heading, lead, meta, safetyNote];
    if (downloadModelsUpdateDialogError) {
        const errorNotice = createDownloadModelsParagraph(
            "model-update-dialog-error",
            downloadModelsUpdateDialogError
        );
        errorNotice.setAttribute("role", "alert");
        bodyChildren.push(errorNotice);
    }
    bodyChildren.push(createDownloadModelsUpdateDialogActions(catalogRow, availableUpdate));
    dialog.replaceChildren(...bodyChildren);
}

function createDownloadModelsUpdateDialogActions(catalogRow, availableUpdate) {
    const actions = createDownloadModelsElement("div", "model-update-dialog-actions");
    const notNowButton = createDownloadModelsUpdateButton(
        "Not now",
        "button button-secondary",
        () => { void deferDownloadModelsUpdate(catalogRow, availableUpdate); }
    );
    notNowButton.disabled = downloadModelsUpdateDialogBusy;
    const downloadButton = createDownloadModelsUpdateButton(
        downloadModelsUpdateDialogBusy ? "Starting…" : "Download",
        "button button-primary",
        () => { void applyDownloadModelsUpdate(catalogRow, availableUpdate); }
    );
    downloadButton.disabled = downloadModelsUpdateDialogBusy;
    downloadButton.autofocus = true;
    actions.replaceChildren(notNowButton, downloadButton);
    return actions;
}

function createDownloadModelsUpdateButton(label, className, onClick) {
    const button = createDownloadModelsElement("button", className, label);
    button.type = "button";
    button.addEventListener("click", onClick);
    return button;
}

async function applyDownloadModelsUpdate(catalogRow, availableUpdate) {
    const dialog = document.getElementById("model-update-permission-dialog");
    downloadModelsUpdateDialogBusy = true;
    downloadModelsUpdateDialogError = "";
    if (dialog) renderDownloadModelsUpdateDialog(dialog, catalogRow, availableUpdate);
    try {
        const response = await fetch(LIBRARY_UPDATES_APPLY_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                huggingface_id: catalogRow.huggingfaceId,
                revision: availableUpdate.availableRevision
            })
        });
        const responseBody = await response.json().catch(() => ({}));
        if (!response.ok) {
            downloadModelsUpdateDialogBusy = false;
            downloadModelsUpdateDialogError = responseBody?.error?.message
                || "Could not start the model download.";
            if (dialog) renderDownloadModelsUpdateDialog(dialog, catalogRow, availableUpdate);
            return;
        }
        downloadModelsUpdateCheckStatus = "Downloading " + downloadModelsRowName(catalogRow)
            + " in the background. Your existing copy stays usable until verification finishes.";
        closeDownloadModelsUpdateDialog();
        await refreshDownloadModelsDownloadState();
        await refetchDownloadModelsCatalogDocument();
        renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument);
        if (typeof renderTuningPage === "function" && typeof configurationEditorState !== "undefined"
            && configurationEditorState.schema !== null && configurationEditorState.workingDocument !== null) {
            renderTuningPage();
        }
    } catch {
        downloadModelsUpdateDialogBusy = false;
        downloadModelsUpdateDialogError = "The local server did not answer. Try again.";
        if (dialog) renderDownloadModelsUpdateDialog(dialog, catalogRow, availableUpdate);
    }
}

async function deferDownloadModelsUpdate(catalogRow, availableUpdate) {
    closeDownloadModelsUpdateDialog();
    try {
        await fetch(LIBRARY_UPDATES_DEFER_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                huggingface_id: catalogRow.huggingfaceId,
                revision: availableUpdate.availableRevision
            })
        });
    } catch {
        // Closing "Not now" is non-blocking; the next reminder cycle asks again regardless.
    }
}

async function checkDownloadModelsForUpdates() {
    if (downloadModelsUpdateCheckInFlight) return;
    downloadModelsUpdateCheckInFlight = true;
    const checkButton = document.getElementById("models-check-updates-button");
    if (checkButton) {
        checkButton.disabled = true;
        checkButton.textContent = "Checking…";
    }
    downloadModelsUpdateCheckStatus = "Checking Hugging Face for newer model versions…";
    if (typeof renderModelsPageRemovalNotice === "function") renderModelsPageRemovalNotice();
    try {
        const response = await fetch(LIBRARY_UPDATES_CHECK_URL, { method: "POST" });
        const payload = await response.json().catch(() => ({ updates: [] }));
        if (!response.ok) {
            downloadModelsUpdateCheckStatus = "Could not check Hugging Face right now.";
        } else {
            const pendingCount = Array.isArray(payload.updates) ? payload.updates.length : 0;
            downloadModelsUpdateCheckStatus = pendingCount === 0
                ? "All installed catalog models are up to date."
                : pendingCount === 1
                    ? "1 model update is available."
                    : pendingCount + " model updates are available.";
        }
        await refetchDownloadModelsCatalogDocument();
        renderDownloadModelsCatalogDocument(downloadModelsCatalogDocument);
        if (typeof renderTuningPage === "function" && typeof configurationEditorState !== "undefined"
            && configurationEditorState.schema !== null && configurationEditorState.workingDocument !== null) {
            renderTuningPage();
        }
    } catch {
        downloadModelsUpdateCheckStatus = "Could not reach the local server to check for updates.";
        if (typeof renderModelsPageRemovalNotice === "function") renderModelsPageRemovalNotice();
    } finally {
        downloadModelsUpdateCheckInFlight = false;
        if (checkButton) {
            checkButton.disabled = false;
            checkButton.textContent = "Check for updates";
        }
    }
}
