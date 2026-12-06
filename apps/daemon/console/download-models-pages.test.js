// Download page tests: flat, ungrouped sortable catalog table, filter chips,
// search, active transfer/queue states, inline specs row, and neutral memory labels.

const {
    assert,
    createDownloadModelsContext,
    createDownloadModelsDocument,
    findRenderedElementsByClass,
    renderedTexts,
    test,
    validCatalogEntry,
    vm
} = require("./download-models-test-support.js");

const GIGABYTE = 1073741824;

function renderDownloadPage(catalogEntries, pageStateScript = "") {
    const scriptContext = createDownloadModelsContext();
    const downloadModelsDocument = createDownloadModelsDocument();
    scriptContext.document = downloadModelsDocument;
    scriptContext.catalogDocument = { schema_version: 5, entries: catalogEntries };
    const renderedState = vm.runInContext(
        `downloadModelsCatalogDocument = catalogDocument;
         ${pageStateScript}
         renderDownloadModelsCatalogDocument(catalogDocument)`,
        scriptContext
    );
    return { scriptContext, downloadModelsDocument, renderedState };
}

function textsOfClass(rootElement, className) {
    return findRenderedElementsByClass(rootElement, className).map((element) => element.textContent);
}

function clickRendered(renderedElement) {
    for (const clickListener of renderedElement.listeners.click) clickListener();
}

function entryNamed(modelId, overrides = {}) {
    return validCatalogEntry({
        huggingface_id: "astronomical-test/" + modelId,
        summary: modelId + " in one line.",
        ...overrides
    });
}

const MIXED_CATALOG_ENTRIES = [
    entryNamed("Coder", { role: "coding", get_started: true, approximate_size_bytes: 22 * GIGABYTE }),
    entryNamed("Painter", { role: "image_generation", get_started: true, approximate_size_bytes: 4 * GIGABYTE }),
    entryNamed("Talker", { role: "chat", get_started: true, approximate_size_bytes: 6 * GIGABYTE }),
    entryNamed("Other-talker", { role: "chat" })
];

test("should_render_a_flat_catalog_table_without_starter_cards_or_on_this_mac_section", () => {
    const { downloadModelsDocument, renderedState } = renderDownloadPage(MIXED_CATALOG_ENTRIES);
    const catalogContainer = downloadModelsDocument.catalogContainer;

    assert.equal(renderedState, "ready");
    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-first-visit"), []);
    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-installed"), []);
    assert.deepEqual(
        textsOfClass(catalogContainer, "download-models-table-name"),
        ["Coder", "Other-talker", "Painter", "Talker"]
    );
});

test("should_keep_only_the_active_kind_chip_pressed_and_filter_rows_by_kind_and_search", () => {
    const filtered = renderDownloadPage(
        [entryNamed("Talker"), entryNamed("Painter", { role: "image_generation" })],
        `downloadModelsActiveFilter = "chat";`
    );
    const searching = renderDownloadPage(
        [entryNamed("Talker"), entryNamed("Old", { experimental: true })],
        `downloadModelsActiveFilter = "all"; downloadModelsSearchQuery = "old";`
    );

    assert.deepEqual(textsOfClass(filtered.downloadModelsDocument.catalogContainer, "download-models-chip-pressed"), ["Chat"]);
    assert.deepEqual(textsOfClass(filtered.downloadModelsDocument.catalogContainer, "download-models-table-name"), ["Talker"]);
    assert.deepEqual(textsOfClass(searching.downloadModelsDocument.catalogContainer, "download-models-table-name"), ["Old"]);
});

test("should_say_nothing_matches_instead_of_showing_an_empty_table", () => {
    const { downloadModelsDocument } = renderDownloadPage([entryNamed("Talker")], `downloadModelsSearchQuery = "zebra";`);
    const catalogContainer = downloadModelsDocument.catalogContainer;

    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-table-row"), []);
    assert.equal(textsOfClass(catalogContainer, "download-models-no-matches").length, 1);
});

test("should_show_one_flat_table_row_per_model_and_sort_by_clicked_column", () => {
    const ascending = renderDownloadPage(
        [
            entryNamed("Zeta-Small", { approximate_size_bytes: Math.round(3.7 * GIGABYTE) }),
            entryNamed("Alpha-Large", { approximate_size_bytes: 8 * GIGABYTE }),
            entryNamed("Mid-Size", { approximate_size_bytes: 6 * GIGABYTE })
        ],
        `downloadModelsSortKey = "disk"; downloadModelsSortAscending = true;`
    );
    const catalogContainer = ascending.downloadModelsDocument.catalogContainer;
    const modelRows = findRenderedElementsByClass(catalogContainer, "download-models-table-row");

    assert.deepEqual(
        modelRows.map((modelRow) => textsOfClass(modelRow, "download-models-table-name")[0]),
        ["Zeta-Small", "Mid-Size", "Alpha-Large"]
    );
    assert.deepEqual(
        modelRows.map((modelRow) => textsOfClass(modelRow, "download-models-download-button")),
        [["Get"], ["Get"], ["Get"]]
    );
    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-version-picker"), []);

    const descending = renderDownloadPage(
        [
            entryNamed("Zeta-Small", { approximate_size_bytes: Math.round(3.7 * GIGABYTE) }),
            entryNamed("Alpha-Large", { approximate_size_bytes: 8 * GIGABYTE }),
            entryNamed("Mid-Size", { approximate_size_bytes: 6 * GIGABYTE })
        ],
        `downloadModelsSortKey = "disk"; downloadModelsSortAscending = false;`
    );
    assert.deepEqual(
        textsOfClass(descending.downloadModelsDocument.catalogContainer, "download-models-table-name"),
        ["Alpha-Large", "Mid-Size", "Zeta-Small"]
    );
});

test("should_filter_download_table_by_fits_in_ram_and_not_installed_toggles", () => {
    const entries = [
        entryNamed("Installed-Small", { approximate_memory_bytes: 4 * GIGABYTE, ready_on_this_mac: true }),
        entryNamed("Available-Small", { approximate_memory_bytes: 6 * GIGABYTE }),
        entryNamed("Available-Streaming", { approximate_memory_bytes: 20 * GIGABYTE, minimum_memory_bytes: 4 * GIGABYTE })
    ];
    const fitsOnly = renderDownloadPage(
        entries,
        `downloadModelsServingCeilingBytes = ${8 * GIGABYTE}; downloadModelsFitsOnly = true;`
    );
    assert.deepEqual(
        textsOfClass(fitsOnly.downloadModelsDocument.catalogContainer, "download-models-table-name"),
        ["Available-Small", "Installed-Small"]
    );

    const notInstalledOnly = renderDownloadPage(
        entries,
        `downloadModelsServingCeilingBytes = ${8 * GIGABYTE}; downloadModelsNotInstalledOnly = true;`
    );
    assert.deepEqual(
        textsOfClass(notInstalledOnly.downloadModelsDocument.catalogContainer, "download-models-table-name"),
        ["Available-Small", "Available-Streaming"]
    );
});

test("should_show_configure_link_for_a_model_already_on_this_mac_instead_of_get", () => {
    const { downloadModelsDocument } = renderDownloadPage([entryNamed("Talker", { ready_on_this_mac: true })]);
    const modelRow = findRenderedElementsByClass(downloadModelsDocument.catalogContainer, "download-models-table-row")[0];

    assert.deepEqual(textsOfClass(modelRow, "download-models-configure-link"), ["✓ Configure →"]);
    assert.deepEqual(textsOfClass(modelRow, "download-models-download-button"), []);
});

test("should_keep_get_usable_while_another_model_downloads_so_it_can_join_the_list", () => {
    const { downloadModelsDocument } = renderDownloadPage(
        [entryNamed("Talker"), entryNamed("Painter", { role: "image_generation" })],
        `downloadModelsCurrentDownload = { huggingface_id: "astronomical-test/Talker", state: "downloading", bytes_total: 10, bytes_completed: 4 };`
    );
    const catalogContainer = downloadModelsDocument.catalogContainer;
    const getButtons = findRenderedElementsByClass(catalogContainer, "download-models-download-button");

    assert.deepEqual(getButtons.map((getButton) => Boolean(getButton.disabled)), [false]);
    assert.deepEqual(textsOfClass(catalogContainer, "download-models-busy-hint"), []);
    assert.deepEqual(textsOfClass(catalogContainer, "download-models-row-status"), ["Downloading · 40%"]);
});

test("should_show_a_waiting_model_with_its_place_in_line_instead_of_get", () => {
    const { downloadModelsDocument } = renderDownloadPage(
        [entryNamed("Talker"), entryNamed("Painter", { role: "image_generation" })],
        `downloadModelsCurrentDownload = {
            huggingface_id: "astronomical-test/Talker", state: "downloading", bytes_total: 10, bytes_completed: 4,
            queue: { waiting: [{ huggingface_id: "astronomical-test/Painter", approximate_size_bytes: ${2 * GIGABYTE} }], failed: [] }
        };`
    );
    const catalogContainer = downloadModelsDocument.catalogContainer;

    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-download-button"), []);
    assert.deepEqual(
        textsOfClass(catalogContainer, "download-models-row-status"),
        ["Waiting · 2nd in line", "Downloading · 40%"]
    );
    assert.deepEqual(textsOfClass(catalogContainer, "download-models-queue-summary"), ["1 model waiting · 2.0 GB"]);
    assert.equal(findRenderedElementsByClass(catalogContainer, "download-models-queue-remove").length, 1);
});

test("should_list_a_model_that_could_not_finish_with_try_again_and_remove", () => {
    const { downloadModelsDocument } = renderDownloadPage(
        [entryNamed("Talker"), entryNamed("Painter", { role: "image_generation" })],
        `downloadModelsCurrentDownload = {
            huggingface_id: "astronomical-test/Talker", state: "downloading", bytes_total: 10, bytes_completed: 4,
            queue: { waiting: [], failed: [{ huggingface_id: "astronomical-test/Painter", error_code: "insufficient_disk" }] }
        };`
    );
    const catalogContainer = downloadModelsDocument.catalogContainer;
    const failedTexts = renderedTexts(findRenderedElementsByClass(catalogContainer, "download-models-queue-line-failed")[0]);

    assert.equal(failedTexts.includes("Couldn't finish Painter"), true);
    assert.equal(failedTexts.includes("Try again"), true);
    assert.equal(failedTexts.includes("Remove from list"), true);
    assert.deepEqual(textsOfClass(catalogContainer, "download-models-queue-summary"), []);
});

test("should_show_get_and_no_list_when_nothing_is_downloading_or_listed", () => {
    const { downloadModelsDocument } = renderDownloadPage([entryNamed("Talker")]);
    const catalogContainer = downloadModelsDocument.catalogContainer;

    assert.deepEqual(
        findRenderedElementsByClass(catalogContainer, "download-models-download-button").map((getButton) => Boolean(getButton.disabled)),
        [false]
    );
    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-queue"), []);
});

test("should_show_memory_use_and_neutral_streaming_or_ram_labels_on_each_row", () => {
    const { downloadModelsDocument } = renderDownloadPage(
        [
            entryNamed("Small", { approximate_memory_bytes: 4 * GIGABYTE }),
            entryNamed("Streaming", { approximate_memory_bytes: 20 * GIGABYTE, minimum_memory_bytes: 4 * GIGABYTE }),
            entryNamed("Huge", { approximate_memory_bytes: 20 * GIGABYTE })
        ],
        `downloadModelsServingCeilingBytes = ${8 * GIGABYTE};
         downloadModelsSortKey = "name";
         downloadModelsSortAscending = true;`
    );
    const catalogContainer = downloadModelsDocument.catalogContainer;

    assert.deepEqual(
        textsOfClass(catalogContainer, "download-models-fit-label"),
        ["20.0 GB · Exceeds RAM", "4.0 of 8.0 GB", "20.0 GB · Streams from SSD"]
    );
    assert.deepEqual(
        findRenderedElementsByClass(catalogContainer, "download-models-fit-bar-fill").map((barFill) => barFill.style.width),
        ["100%", "50%", "100%"]
    );
});

test("should_put_free_disk_space_beside_the_memory_figure_when_the_daemon_reports_it", () => {
    const { downloadModelsDocument } = renderDownloadPage(
        [entryNamed("Talker")],
        `downloadModelsServingCeilingBytes = ${36.5 * GIGABYTE};
         downloadModelsCatalogDocument = { ...catalogDocument, models_directory_free_bytes: ${Math.round(362.9 * GIGABYTE)} };`
    );

    assert.deepEqual(
        textsOfClass(downloadModelsDocument.catalogContainer, "download-models-section-meta"),
        ["This Mac gives models 36.5 GB of memory · 362 GB free for downloads"]
    );
});

test("should_word_free_disk_space_alone_and_leave_out_a_malformed_figure", () => {
    const scriptContext = createDownloadModelsContext();
    const metaText = (servingCeilingBytes, freeBytesJson) => vm.runInContext(
        `downloadModelsCatalogDocument = { models_directory_free_bytes: ${freeBytesJson} };
         downloadModelsAddHeadingMetaText(${servingCeilingBytes}, downloadModelsFreeDiskBytes())`,
        scriptContext
    );

    assert.equal(metaText(null, 0), "0 GB free for downloads", "a full disk is still a figure");
    assert.equal(metaText(null, "-1"), "", "a negative figure is no figure");
    assert.equal(metaText(null, '"a lot"'), "");
    assert.equal(metaText(8 * GIGABYTE, "undefined"), "This Mac gives models 8.0 GB of memory");
});

test("should_show_no_speed_meter_and_no_memory_figure_while_the_ceiling_is_unknown", () => {
    const { downloadModelsDocument } = renderDownloadPage([entryNamed("Talker")]);
    const catalogContainer = downloadModelsDocument.catalogContainer;

    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-fit"), []);
    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-section-meta"), []);
});

test("should_open_inline_specs_from_the_model_name_and_keep_technical_facts_inside_them", () => {
    const { downloadModelsDocument } = renderDownloadPage([entryNamed("Talker")]);
    const catalogContainer = downloadModelsDocument.catalogContainer;
    const collapsedTexts = renderedTexts(catalogContainer);
    assert.equal(collapsedTexts.includes("astronomical-test/Talker"), false, "full repo ID stays in expanded specs");
    assert.equal(collapsedTexts.includes("Talker"), true, "row shows the model ID");

    const nameButton = findRenderedElementsByClass(catalogContainer, "download-models-table-name")[0];
    assert.equal(nameButton.attributes["aria-expanded"], "false");
    clickRendered(nameButton);

    const expandedTexts = renderedTexts(catalogContainer);
    for (const technicalFact of ["Hugging Face", "astronomical-test/Talker", "6-bit affine (group 64)", "MIT", "32,768 tokens"]) {
        assert.equal(expandedTexts.includes(technicalFact), true, technicalFact);
    }
    assert.equal(
        findRenderedElementsByClass(catalogContainer, "download-models-table-name")[0].attributes["aria-expanded"], "true"
    );
});

test("should_treat_a_missing_or_malformed_streaming_floor_as_no_streaming", () => {
    const scriptContext = createDownloadModelsContext();
    for (const malformedFloor of [undefined, null, 0, -1, "4000000000", 1.5]) {
        scriptContext.catalogEntry = validCatalogEntry({ minimum_memory_bytes: malformedFloor });
        assert.equal(
            vm.runInContext("downloadModelsCatalogRowFromEntry(catalogEntry).minimumMemoryBytes", scriptContext),
            null,
            `floor ${String(malformedFloor)} must not become a streaming promise`
        );
    }
    scriptContext.catalogEntry = validCatalogEntry({ minimum_memory_bytes: 4_451_287_808 });
    assert.equal(
        vm.runInContext("downloadModelsCatalogRowFromEntry(catalogEntry).minimumMemoryBytes", scriptContext),
        4_451_287_808
    );
});

test("should_return_no_fit_label_when_the_serving_ceiling_is_unknown", () => {
    const scriptContext = createDownloadModelsContext();
    scriptContext.catalogRow = { approximateMemoryBytes: 8_000_000_000, minimumMemoryBytes: 4_000_000_000 };
    for (const unknownCeiling of ["null", "0", "undefined"]) {
        assert.equal(
            vm.runInContext(`downloadModelsFitLabel(catalogRow, ${unknownCeiling})`, scriptContext),
            null,
            `a ${unknownCeiling} ceiling must show no fit label`
        );
    }
});

test("should_render_the_unavailable_state_for_a_catalog_of_an_older_schema", () => {
    const scriptContext = createDownloadModelsContext();
    const downloadModelsDocument = createDownloadModelsDocument();
    scriptContext.document = downloadModelsDocument;
    scriptContext.catalogDocument = { schema_version: 3, entries: [validCatalogEntry()] };

    assert.equal(
        vm.runInContext("renderDownloadModelsCatalogDocument(catalogDocument)", scriptContext),
        "unavailable"
    );
    assert.equal(downloadModelsDocument.catalogContainer.dataset.downloadModelsState, "unavailable");
});

test("should_treat_only_a_configured_maximum_below_the_machine_as_a_user_limit", () => {
    const scriptContext = createDownloadModelsContext();
    const machineCeilingBytes = 48 * GIGABYTE;
    const isUserLimit = (configuredGigabytes) => {
        scriptContext.statusDocument = {
            configured_maximum_mlx_memory_gb: configuredGigabytes,
            machine_mlx_memory_ceiling_bytes: machineCeilingBytes
        };
        return vm.runInContext("readDownloadModelsCeilingIsUserLimit(statusDocument)", scriptContext);
    };
    assert.equal(isUserLimit(32), true);
    assert.equal(isUserLimit(47), true, "one gigabyte under the machine is a user limit");
    assert.equal(isUserLimit(48), false, "a maximum equal to the machine limits nothing");
    assert.equal(isUserLimit(null), false, "no configured maximum is no user limit");
    scriptContext.statusDocument = { configured_maximum_mlx_memory_gb: 32 };
    assert.equal(
        vm.runInContext("readDownloadModelsCeilingIsUserLimit(statusDocument)", scriptContext),
        false,
        "without the machine ceiling nothing can be claimed"
    );
});

test("should_offer_kind_filter_chips_only_for_occupied_kinds_and_fall_back_to_all", () => {
    const allKinds = renderDownloadPage([
        entryNamed("Talker"),
        entryNamed("Coder", { role: "coding" }),
        entryNamed("Painter", { role: "image_generation" }),
        entryNamed("Reader", { role: "speech" }),
        entryNamed("Decider", { role: "decision" }),
        entryNamed("Searcher", { role: "helper" }),
        entryNamed("Early", { experimental: true })
    ]);
    assert.deepEqual(
        textsOfClass(allKinds.downloadModelsDocument.catalogContainer, "download-models-chip"),
        ["All", "Chat", "Pictures", "Speech", "Decisions", "Embeddings"]
    );
    assert.deepEqual(findRenderedElementsByClass(allKinds.downloadModelsDocument.catalogContainer, "download-models-group-heading"), []);

    const decisionsOnly = renderDownloadPage(
        [entryNamed("Talker"), entryNamed("Decider", { role: "decision" })],
        `downloadModelsActiveFilter = "decisions";`
    );
    const emptiedKind = renderDownloadPage([entryNamed("Talker")], `downloadModelsActiveFilter = "decisions";`);

    assert.deepEqual(textsOfClass(decisionsOnly.downloadModelsDocument.catalogContainer, "download-models-table-name"), ["Decider"]);
    assert.deepEqual(textsOfClass(decisionsOnly.downloadModelsDocument.catalogContainer, "download-models-chip-pressed"), ["Decisions"]);
    assert.deepEqual(textsOfClass(emptiedKind.downloadModelsDocument.catalogContainer, "download-models-table-name"), ["Talker"]);
    assert.deepEqual(textsOfClass(emptiedKind.downloadModelsDocument.catalogContainer, "download-models-chip-pressed"), ["All"]);
});
