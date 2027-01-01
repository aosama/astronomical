// Models page coordinator tests: catalog validity, the search box across re-renders,
// and the controls each download state offers.

const {
    assert,
    createDownloadModelsContext,
    createDownloadModelsDocument,
    findRenderedElement,
    test,
    validCatalogEntry,
    vm
} = require("./download-models-test-support.js");

// Renders the catalog the way loadDownloadModelsCatalog does and wires the
// controls, so a test can pretend a browser is ready for the user to type.
function createTypingSession() {
    const scriptContext = createDownloadModelsContext();
    const downloadModelsDocument = createDownloadModelsDocument();
    scriptContext.document = downloadModelsDocument;
    scriptContext.catalogDocument = {
        schema_version: 7,
        entries: [
            validCatalogEntry(),
            validCatalogEntry({
                huggingface_id: "astronomical-test/example-flux",
                model_id: "Example flux",
                family: "flux2_klein"
            })
        ]
    };

    assert.equal(
        vm.runInContext(
            "renderDownloadModelsCatalogDocument(catalogDocument)",
            scriptContext
        ),
        "ready"
    );
    // Simulate what loadDownloadModelsCatalog does — it is the only code path that
    // assigns downloadModelsCatalogDocument in production.
    vm.runInContext("downloadModelsCatalogDocument = catalogDocument", scriptContext);
    // A real browser wires the handlers one tick after the first render,
    // well before the user types the first character.
    vm.runInContext("wireDownloadModelsControls()", scriptContext);

    const currentSearchInput = () => findRenderedElement(
        downloadModelsDocument.catalogContainer,
        (element) => element.id === "download-models-search"
    );
    return { downloadModelsDocument, currentSearchInput };
}

test("restores the caret where the user placed it when typing mid-query", () => {
    const { downloadModelsDocument, currentSearchInput } = createTypingSession();
    const originalSearchInput = currentSearchInput();
    downloadModelsDocument.activeElement = originalSearchInput;
    // A click between characters leaves the caret there, and the browser
    // reports that position on the input event after a key press.
    originalSearchInput.value = "qwen3-max";
    originalSearchInput.setSelectionRange(2, 2);
    originalSearchInput.dispatch("input");

    const rebuiltSearchInput = currentSearchInput();
    assert.equal(rebuiltSearchInput.value, "qwen3-max");
    assert.deepEqual(rebuiltSearchInput.selectionRange, [2, 2]);
});

test("renders an empty catalog through the bounded empty state", () => {
    const scriptContext = createDownloadModelsContext();
    const downloadModelsDocument = createDownloadModelsDocument();
    scriptContext.document = downloadModelsDocument;
    scriptContext.catalogDocument = { schema_version: 7, entries: [] };

    const renderedState = vm.runInContext(
        "renderDownloadModelsCatalogDocument(catalogDocument)",
        scriptContext
    );

    assert.equal(renderedState, "empty");
    assert.equal(downloadModelsDocument.catalogContainer.dataset.downloadModelsState, "empty");
    assert.equal(downloadModelsDocument.catalogContainer.children.length, 1);
    assert.equal(downloadModelsDocument.catalogContainer.children[0].attributes.role, "status");
});

test("accepts the largest catalog size that JavaScript can represent exactly", () => {
    const scriptContext = createDownloadModelsContext();
    scriptContext.catalogEntry = validCatalogEntry({
        model_id: "Largest exact size",
        approximate_size_bytes: Number.MAX_SAFE_INTEGER
    });

    assert.equal(
        vm.runInContext("isRenderableDownloadModelsCatalogEntry(catalogEntry)", scriptContext),
        true
    );
    scriptContext.catalogEntry.approximate_size_bytes = Number.MAX_SAFE_INTEGER + 1;
    assert.equal(
        vm.runInContext("isRenderableDownloadModelsCatalogEntry(catalogEntry)", scriptContext),
        false
    );
});

test("rejects an incomplete entry even when its visible fields are renderable", () => {
    const scriptContext = createDownloadModelsContext();
    scriptContext.catalogEntry = {
        model_id: "Incomplete model",
        family: "qwen3_5",
        approximate_size_bytes: 3_000_000_000
    };

    assert.equal(
        vm.runInContext("isRenderableDownloadModelsCatalogEntry(catalogEntry)", scriptContext),
        false
    );
});

function downloadControlLabelsFor(downloadState, errorCode) {
    const scriptContext = createDownloadModelsContext();
    scriptContext.document = createDownloadModelsDocument();
    scriptContext.currentDownload = {
        huggingface_id: "astronomical-test/example-qwen", state: downloadState, error_code: errorCode
    };
    return JSON.parse(JSON.stringify(vm.runInContext(
        `downloadModelsCurrentDownload = currentDownload;
         downloadModelsActionButtons({ huggingfaceId: "astronomical-test/example-qwen", readyOnThisMac: false })
             .map((controlButton) => controlButton.textContent)`,
        scriptContext
    )));
}

test("should_offer_only_the_controls_valid_for_each_download_state", () => {
    assert.deepEqual(downloadControlLabelsFor("downloading"), ["Pause", "Cancel"]);
    assert.deepEqual(downloadControlLabelsFor("checking_disk"), ["Pause", "Cancel"]);
    assert.deepEqual(downloadControlLabelsFor("paused"), ["Resume", "Cancel"]);
    assert.deepEqual(downloadControlLabelsFor("failed", "checksum_mismatch"), ["Try again", "Cancel"]);
});

test("should_offer_no_control_while_a_finished_transfer_is_checked_or_when_idle", () => {
    assert.deepEqual(downloadControlLabelsFor("verifying"), []);
    assert.deepEqual(downloadControlLabelsFor("publishing"), []);
    assert.deepEqual(downloadControlLabelsFor("idle"), []);
});

test("should_offer_only_cancel_when_another_model_occupies_the_download_location", () => {
    assert.deepEqual(downloadControlLabelsFor("failed", "model_already_present"), ["Cancel"]);
});

// Trying again would be refused the same way, so no Try again is offered.
test("should_offer_only_cancel_when_this_version_cannot_run_the_model", () => {
    assert.deepEqual(downloadControlLabelsFor("failed", "model_not_executable"), ["Cancel"]);
});

test("should_explain_each_failure_that_trying_again_cannot_fix_and_fall_back_for_the_rest", () => {
    const scriptContext = createDownloadModelsContext();
    const explanationFor = (errorCode) => vm.runInContext(
        `downloadModelsFailureExplanation(${JSON.stringify(errorCode)})`, scriptContext
    );

    assert.equal(
        explanationFor("model_not_executable"),
        "This version of Astronomical cannot run this model. Cancel it to download another model."
    );
    assert.match(explanationFor("model_already_present"), /cancel this download/);
    assert.match(explanationFor("some_unlisted_code"), /picks up where it left off/);
    assert.match(explanationFor(undefined), /picks up where it left off/);
});

test("should_keep_the_download_list_when_a_pause_answers_with_the_download_alone", async () => {
    const scriptContext = createDownloadModelsContext();
    scriptContext.renderDownloadModelsCatalogDocument = () => "ready";
    scriptContext.fetch = async () => ({ ok: true, json: async () => ({ state: "paused", huggingface_id: "a/one" }) });
    vm.runInContext(`downloadModelsCurrentDownload = {
        state: "downloading", huggingface_id: "a/one",
        queue: { waiting: [{ huggingface_id: "a/two", approximate_size_bytes: 1 }], failed: [] }
    };`, scriptContext);

    await vm.runInContext(`performDownloadModelsAction("pause")`, scriptContext);

    assert.equal(vm.runInContext("downloadModelsCurrentDownload.state", scriptContext), "paused");
    assert.equal(vm.runInContext("downloadModelsCurrentDownload.queue.waiting[0].huggingface_id", scriptContext), "a/two");
});

test("should_name_places_in_the_download_line_as_people_say_them", () => {
    const scriptContext = createDownloadModelsContext();
    const spokenPlaces = vm.runInContext(
        "[1, 2, 3, 4, 11, 12, 13, 21, 22, 101, 111].map(formatDownloadModelsLinePlace)",
        scriptContext
    );

    assert.deepEqual(
        Array.from(spokenPlaces),
        ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "101st", "111th"]
    );
});

test("should_add_the_wait_after_this_one_to_the_list_summary_only_once_the_rate_is_measured", () => {
    const scriptContext = createDownloadModelsContext();
    scriptContext.waitingModels = [
        { huggingface_id: "a/one", approximate_size_bytes: 2 * 1073741824 },
        { huggingface_id: "a/two", approximate_size_bytes: 3 * 1073741824 }
    ];

    const unmeasuredSummary = vm.runInContext("downloadModelsQueueSummaryText(waitingModels)", scriptContext);
    const measuredSummary = vm.runInContext(
        `downloadModelsMeasuredBytesPerSecond = 5 * 1073741824 / 600;
         downloadModelsQueueSummaryText(waitingModels)`,
        scriptContext
    );

    assert.equal(unmeasuredSummary, "2 models waiting · 5.0 GB");
    assert.equal(measuredSummary, "2 models waiting · 5.0 GB · about 10 minutes after this one");
});

test("should_keep_the_running_download_and_show_the_reason_when_get_is_refused", async () => {
    const scriptContext = createDownloadModelsContext();
    scriptContext.refreshDownloadModelsDownloadState = async () => {};
    scriptContext.fetch = async () => ({
        ok: false,
        json: async () => ({ error: { code: "insufficient_disk", message: "Not enough room on the disk: 61 GB needed, 48 GB is free." } })
    });
    vm.runInContext(`downloadModelsCurrentDownload = { huggingface_id: "a/one", state: "downloading" };`, scriptContext);

    await vm.runInContext(`startDownloadModelsDownload("a/two")`, scriptContext);

    assert.equal(vm.runInContext("downloadModelsCurrentDownload.state", scriptContext), "downloading");
    assert.equal(
        vm.runInContext("downloadModelsQueueNotice", scriptContext),
        "Not enough room on the disk: 61 GB needed, 48 GB is free."
    );
});

test("should_word_transfer_progress_with_time_left_only_once_the_rate_is_measured", () => {
    const scriptContext = createDownloadModelsContext();
    scriptContext.activeDownload = {
        state: "downloading", bytes_completed: 2 * 1073741824, bytes_total: 10 * 1073741824
    };

    const unmeasuredText = vm.runInContext("downloadModelsTransferProgressText(activeDownload)", scriptContext);
    const measuredText = vm.runInContext(
        `downloadModelsMeasuredBytesPerSecond = 8 * 1073741824 / 600;
         downloadModelsTransferProgressText(activeDownload)`,
        scriptContext
    );

    assert.equal(unmeasuredText, "2.0 of 10.0 GB");
    assert.equal(measuredText, "2.0 of 10.0 GB · 14 MB/s · about 10 minutes left");
});

test("should_word_the_transfer_rate_in_megabytes_per_second_with_a_decimal_only_when_slow", () => {
    const scriptContext = createDownloadModelsContext();
    const rateTexts = vm.runInContext(
        "[41 * 1048576, 10 * 1048576, 9.96 * 1048576, 2.5 * 1048576, 50 * 1024].map(formatDownloadModelsTransferRate)",
        scriptContext
    );

    assert.deepEqual(Array.from(rateTexts), ["41 MB/s", "10 MB/s", "10.0 MB/s", "2.5 MB/s", "0.0 MB/s"]);
});

test("should_leave_out_speed_and_time_while_the_download_is_paused", () => {
    const scriptContext = createDownloadModelsContext();
    scriptContext.activeDownload = {
        state: "paused", bytes_completed: 2 * 1073741824, bytes_total: 10 * 1073741824
    };

    const pausedText = vm.runInContext(
        `downloadModelsMeasuredBytesPerSecond = 40 * 1048576;
         downloadModelsTransferProgressText(activeDownload)`,
        scriptContext
    );

    assert.equal(pausedText, "2.0 of 10.0 GB");
});

test("should_read_the_model_id_and_keep_no_retired_name_or_prose_field", () => {
    const scriptContext = createDownloadModelsContext();
    scriptContext.catalogEntry = validCatalogEntry({
        huggingface_id: "astronomical-test/Example-9B-MLX-6bit"
    });
    const presentedRow = vm.runInContext("downloadModelsCatalogRowFromEntry(catalogEntry)", scriptContext);

    assert.equal(presentedRow.modelId, "Example-9B-MLX-6bit");
    for (const retiredField of ["displayName", "shortName", "versionLabel", "summary", "description"]) {
        assert.equal(retiredField in presentedRow, false, retiredField + " must not come back");
    }
});

test("should_refuse_a_catalog_entry_without_a_usable_model_id", () => {
    const scriptContext = createDownloadModelsContext();
    for (const unusableModelId of [undefined, null, "", "   ", 7]) {
        scriptContext.catalogEntry = validCatalogEntry({ model_id: unusableModelId });
        assert.equal(
            vm.runInContext("isRenderableDownloadModelsCatalogEntry(catalogEntry)", scriptContext),
            false,
            `model_id ${JSON.stringify(unusableModelId)} must not render`
        );
    }
    scriptContext.catalogEntry = validCatalogEntry();
    assert.equal(vm.runInContext("isRenderableDownloadModelsCatalogEntry(catalogEntry)", scriptContext), true);
});

test("should_count_free_disk_space_in_the_render_fingerprint_only_as_the_shown_figure", () => {
    const scriptContext = createDownloadModelsContext();
    const fingerprinted = (freeBytesJson) => JSON.parse(vm.runInContext(
        `JSON.stringify(downloadModelsFingerprintedCatalogDocument({ schema_version: 7, entries: [], models_directory_free_bytes: ${freeBytesJson} }))`,
        scriptContext
    ));

    assert.deepEqual(
        fingerprinted(388_694_573_056),
        fingerprinted(388_694_573_056 + 4096),
        "a few bytes written between polls must not rebuild the page"
    );
    assert.deepEqual(
        fingerprinted(388_694_573_056),
        fingerprinted(388_694_573_056 + 214_748_364),
        "a fifth of a gigabyte within the same whole gigabyte must not rebuild the page either"
    );
    assert.notDeepEqual(fingerprinted(388_694_573_056), fingerprinted(388_694_573_056 + 1073741824));
    assert.equal(fingerprinted("null").models_directory_free_bytes, null, "no figure stays as it came");
    assert.equal(vm.runInContext("downloadModelsFingerprintedCatalogDocument(null)", scriptContext), null);
});

test("should_update_download_progress_and_free_disk_in_place_without_rebuilding_catalog_or_models_page", () => {
    const scriptContext = createDownloadModelsContext();
    const downloadModelsDocument = createDownloadModelsDocument();
    scriptContext.document = downloadModelsDocument;
    const fakeWindow = {
        scrollX: 0,
        scrollY: 320,
        scrollTo(options) {
            fakeWindow.scrollX = options.left;
            fakeWindow.scrollY = options.top;
        }
    };
    scriptContext.window = fakeWindow;
    scriptContext.configurationEditorState = { schema: {}, workingDocument: {} };
    let tuningPageRenderCount = 0;
    scriptContext.renderTuningPage = () => { tuningPageRenderCount += 1; };

    let catalogReplaceCount = 0;
    const originalReplaceChildren = downloadModelsDocument.catalogContainer.replaceChildren.bind(
        downloadModelsDocument.catalogContainer
    );
    downloadModelsDocument.catalogContainer.replaceChildren = (...children) => {
        catalogReplaceCount += 1;
        fakeWindow.scrollY = 0;
        return originalReplaceChildren(...children);
    };

    const baseCatalog = {
        schema_version: 7,
        models_directory_free_bytes: 200 * 1073741824,
        entries: [
            validCatalogEntry({
                huggingface_id: "astronomical-test/installed-chat",
                model_id: "Installed-Chat",
                ready_on_this_mac: true
            }),
            validCatalogEntry({
                huggingface_id: "astronomical-test/active-download",
                model_id: "Active-Download",
                approximate_size_bytes: 10 * 1073741824,
                ready_on_this_mac: false
            })
        ]
    };
    scriptContext.catalogDocument = baseCatalog;
    vm.runInContext(`
        downloadModelsServingCeilingBytes = 36 * 1073741824;
        downloadModelsCatalogDocument = catalogDocument;
        downloadModelsCurrentDownload = {
            state: "downloading",
            huggingface_id: "astronomical-test/active-download",
            bytes_completed: 2 * 1073741824,
            bytes_total: 10 * 1073741824
        };
        renderDownloadModelsCatalogDocument(catalogDocument);
    `, scriptContext);

    assert.equal(catalogReplaceCount, 1);
    assert.equal(tuningPageRenderCount, 1, "initial catalog sync updates /models once");
    assert.equal(fakeWindow.scrollY, 320, "structural render preserves viewport scroll");

    // Live download progress tick + free-disk GB shift must patch in place without rebuilding either page.
    scriptContext.nextCatalogDocument = {
        ...baseCatalog,
        models_directory_free_bytes: 197 * 1073741824
    };
    vm.runInContext(`
        downloadModelsCatalogDocument = nextCatalogDocument;
        downloadModelsCurrentDownload = {
            state: "downloading",
            huggingface_id: "astronomical-test/active-download",
            bytes_completed: 5 * 1073741824,
            bytes_total: 10 * 1073741824
        };
        downloadModelsMeasuredBytesPerSecond = 50 * 1048576;
        renderDownloadModelsCatalogDocument(nextCatalogDocument);
    `, scriptContext);

    assert.equal(catalogReplaceCount, 1, "live download & free-disk ticks must not call replaceChildren");
    assert.equal(tuningPageRenderCount, 1, "live download & free-disk ticks must never rebuild /models");
    const progressFill = downloadModelsDocument.catalogContainer.querySelector(".download-models-download-progress-fill");
    const rowStatus = downloadModelsDocument.catalogContainer.querySelector("[data-download-progress-for]");
    const addMeta = downloadModelsDocument.catalogContainer.querySelector("[data-download-models-add-meta]");
    assert.equal(progressFill.style.width, "50%");
    assert.equal(rowStatus.textContent, "Downloading · 50%");
    assert.match(addMeta.textContent, /197 GB free for downloads/);

    // Download-tab-only UI state (sorting) rebuilds #download-models-catalog once, preserves scroll,
    // and STILL skips rebuilding /models.
    vm.runInContext(`
        downloadModelsSortAscending = false;
        renderDownloadModelsCatalogDocument(nextCatalogDocument);
    `, scriptContext);
    assert.equal(catalogReplaceCount, 2);
    assert.equal(tuningPageRenderCount, 1, "Download-tab sort must not rebuild /models");
    assert.equal(fakeWindow.scrollY, 320);

    // Boundary: when serving ceiling actually changes (affecting RAM bars on /models), /models updates once.
    vm.runInContext(`
        downloadModelsServingCeilingBytes = 24 * 1073741824;
        renderDownloadModelsCatalogDocument(nextCatalogDocument);
    `, scriptContext);
    assert.equal(tuningPageRenderCount, 2);

    // Boundary: free-disk metadata transitioning from finite to null is structural so the heading updates cleanly.
    scriptContext.withoutFreeDiskCatalog = { ...baseCatalog, models_directory_free_bytes: null };
    vm.runInContext(`
        downloadModelsCatalogDocument = withoutFreeDiskCatalog;
        renderDownloadModelsCatalogDocument(withoutFreeDiskCatalog);
    `, scriptContext);
    assert.equal(catalogReplaceCount, 4);
    assert.equal(tuningPageRenderCount, 2, "free-disk presence change on /download-models still skips /models");
});
