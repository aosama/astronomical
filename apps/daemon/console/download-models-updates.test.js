const {
    ASYNC_TEST_OPTIONS,
    assert,
    createDownloadModelsContext,
    createDownloadModelsDocument,
    createDownloadModelsElement,
    findRenderedElement,
    observatoryShell,
    renderedTexts,
    test,
    validCatalogEntry
} = require("./download-models-test-support");

function attachDialogToDocument(document) {
    const dialog = createDownloadModelsElement("dialog");
    dialog.id = "model-update-permission-dialog";
    dialog.open = false;
    dialog.returnValue = "";
    dialog.showModal = function () {
        this.open = true;
    };
    dialog.close = function () {
        this.open = false;
        this.dispatch("close");
    };
    const originalGetElementById = document.getElementById.bind(document);
    document.getElementById = (elementId) => {
        if (elementId === "model-update-permission-dialog") return dialog;
        return originalGetElementById(elementId);
    };
    return dialog;
}

test("should_load_download_models_updates_script_and_dialog_in_observatory_shell", () => {
    assert.match(observatoryShell, /<script src="\/download-models-updates\.js" defer><\/script>/);
    assert.match(observatoryShell, /<dialog id="model-update-permission-dialog"/);
    assert.match(observatoryShell, /id="models-check-updates-button"/);
});

test("should_show_only_download_or_not_now_and_apply_approved_update", ASYNC_TEST_OPTIONS, async () => {
    const scriptContext = createDownloadModelsContext();
    const fakeDocument = createDownloadModelsDocument();
    const dialog = attachDialogToDocument(fakeDocument);
    const postedRequests = [];
    const catalogDocument = {
        schema_version: 7,
        entries: [
            validCatalogEntry({
                huggingface_id: "ahmedihamdy/Ternary-Bonsai-2-2B-ANE",
                model_id: "Ternary-Bonsai-2-2B-ANE",
                ready_on_this_mac: true,
                served_on_this_mac: true,
                available_update: {
                    installed_revision: "1111111111111111111111111111111111111111",
                    available_revision: "2222222222222222222222222222222222222222",
                    source: "hugging_face",
                    approximate_size_bytes: 2_813_203_579,
                    replaces_existing_in_place: true
                }
            })
        ]
    };
    scriptContext.document = fakeDocument;
    scriptContext.fetch = async (url, init = {}) => {
        postedRequests.push({ url, method: init.method || "GET", body: init.body || null });
        if (url === "/v1/library/updates/apply") {
            return {
                ok: true,
                async json() {
                    return {
                        status: "starting",
                        huggingface_id: "ahmedihamdy/Ternary-Bonsai-2-2B-ANE",
                        revision: "2222222222222222222222222222222222222222"
                    };
                }
            };
        }
        if (url === "/v1/library/download") {
            return {
                ok: true,
                async json() {
                    return {
                        state: "downloading",
                        huggingface_id: "ahmedihamdy/Ternary-Bonsai-2-2B-ANE",
                        bytes_completed: 536_870_912,
                        bytes_total: 2_813_203_579
                    };
                }
            };
        }
        if (url === "/v1/library/catalog") {
            return { ok: true, async json() { return catalogDocument; } };
        }
        return { ok: false, async json() { return {}; } };
    };
    scriptContext.wireDownloadModelsUpdates();
    scriptContext.downloadModelsCatalogDocument = catalogDocument;
    scriptContext.renderDownloadModelsCatalogDocument(catalogDocument, fakeDocument.catalogContainer);

    const updateButton = findRenderedElement(
        fakeDocument.catalogContainer,
        (element) => element.tagName === "BUTTON" && element.textContent === "Update…"
    );
    assert.ok(updateButton, "installed row with verified update must expose an Update… button");
    updateButton.dispatch("click");

    assert.equal(dialog.open, true);
    const dialogText = renderedTexts(dialog).join(" ");
    assert.match(dialogText, /usually better than the existing copy/i);
    assert.match(dialogText, /1111111 → 2222222/);
    assert.match(dialogText, /Trash/);

    assert.equal(findRenderedElement(dialog, (element) => element.textContent === "Skip this version"), undefined);
    assert.equal(findRenderedElement(dialog, (element) => element.textContent === "Open on Hugging Face"), undefined);

    const downloadButton = findRenderedElement(
        dialog,
        (element) => element.tagName === "BUTTON" && element.textContent === "Download"
    );
    assert.ok(downloadButton);
    downloadButton.dispatch("click");
    await new Promise((resolve) => setTimeout(resolve, 20));

    const applyCall = postedRequests.find((request) => request.url === "/v1/library/updates/apply");
    assert.ok(applyCall, "approving update must POST /v1/library/updates/apply");
    assert.deepEqual(JSON.parse(applyCall.body), {
        huggingface_id: "ahmedihamdy/Ternary-Bonsai-2-2B-ANE",
        revision: "2222222222222222222222222222222222222222"
    });
    assert.equal(dialog.open, false);

    const activeRow = scriptContext.downloadModelsActiveDownloadRow(
        scriptContext.downloadModelsCatalogRowsFromDocument(catalogDocument)
    );
    assert.ok(activeRow, "active live HF update must surface in the active download banner");
    assert.equal(activeRow.huggingfaceId, "ahmedihamdy/Ternary-Bonsai-2-2B-ANE");
});

test("should_download_in_app_for_shared_copy_and_defer_on_not_now", ASYNC_TEST_OPTIONS, async () => {
    const scriptContext = createDownloadModelsContext();
    const fakeDocument = createDownloadModelsDocument();
    const dialog = attachDialogToDocument(fakeDocument);
    const postedRequests = [];
    scriptContext.document = fakeDocument;
    scriptContext.fetch = async (url, init = {}) => {
        postedRequests.push({ url, method: init.method || "GET", body: init.body || null });
        if (url === "/v1/library/updates/apply") {
            return {
                ok: false,
                async json() {
                    return { error: { code: "library_busy", message: "Another model download is already running." } };
                }
            };
        }
        return { ok: true, async json() { return { deferred: true, remind_after_unix_millis: 99999 }; } };
    };
    scriptContext.wireDownloadModelsUpdates();

    const sharedRow = scriptContext.downloadModelsCatalogRowFromEntry(validCatalogEntry({
        huggingface_id: "acme/shared-model",
        ready_on_this_mac: false,
        served_on_this_mac: true,
        available_update: {
            available_revision: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            source: "hugging_face",
            approximate_size_bytes: 1_073_741_824,
            replaces_existing_in_place: false
        }
    }));
    scriptContext.openDownloadModelsUpdateDialog(sharedRow);
    assert.equal(findRenderedElement(dialog, (element) => element.textContent === "Open on Hugging Face"), undefined);
    const downloadButton = findRenderedElement(
        dialog,
        (element) => element.tagName === "BUTTON" && element.textContent === "Download"
    );
    assert.ok(downloadButton, "shared-folder copies must still offer in-app Download");
    downloadButton.dispatch("click");
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(dialog.open, true);
    assert.match(renderedTexts(dialog).join(" "), /Another model download is already running/);

    const notNowButton = findRenderedElement(
        dialog,
        (element) => element.tagName === "BUTTON" && element.textContent === "Not now"
    );
    assert.ok(notNowButton);
    notNowButton.dispatch("click");
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(dialog.open, false);
    const deferCall = postedRequests.find((request) => request.url === "/v1/library/updates/defer");
    assert.ok(deferCall, "Not now must POST /v1/library/updates/defer");
});

test("should_reject_malformed_available_update_metadata_and_keep_deferred_updates_accessible", () => {
    const scriptContext = createDownloadModelsContext();
    assert.equal(scriptContext.parseDownloadModelsAvailableUpdate(null), null);
    assert.equal(scriptContext.parseDownloadModelsAvailableUpdate({ available_revision: "short" }), null);
    assert.equal(
        scriptContext.parseDownloadModelsAvailableUpdate({
            available_revision: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            approximate_size_bytes: 0
        }),
        null
    );
    const deferredRow = scriptContext.downloadModelsCatalogRowFromEntry(validCatalogEntry({
        available_update: {
            available_revision: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            source: "catalog",
            approximate_size_bytes: 1_073_741_824,
            replaces_existing_in_place: true,
            reminder_deferred_until_unix_millis: 1_900_000_000_000
        }
    }));
    assert.ok(
        scriptContext.downloadModelsRowAvailableUpdate(deferredRow) !== null,
        "snoozed updates must stay manually downloadable from Observatory"
    );
});
