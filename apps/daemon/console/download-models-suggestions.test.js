// Download page unopinionated / ungrouped tests: even when the catalog carries
// legacy suggestions, get_started picks, or build_of links, the Download page
// renders every model flat without starter cards, suggestion cards, or fold toggles.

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

function gigabytes(gigabyteCount) {
    return Math.round(gigabyteCount * GIGABYTE);
}

function entryNamed(modelId, overrides = {}) {
    return validCatalogEntry({
        huggingface_id: "astronomical-test/" + modelId,
        summary: modelId + " in one line.",
        ...overrides
    });
}

function catalogWithBuildsAndPicks(overridesByModelId = {}) {
    const entryFor = (modelId, fields) => entryNamed(modelId, { ...fields, ...(overridesByModelId[modelId] || {}) });
    return [
        entryFor("Small", { get_started: true, approximate_memory_bytes: gigabytes(6.6), minimum_memory_bytes: gigabytes(1.7) }),
        entryFor("Small-6bit", { approximate_memory_bytes: gigabytes(8.7), build_of: "Small", build_difference: "more_detail" }),
        entryFor("Large", { role: "coding", get_started: true, approximate_memory_bytes: gigabytes(23), minimum_memory_bytes: gigabytes(4.1) }),
        entryFor("Large-draft", { approximate_memory_bytes: gigabytes(24), build_of: "Large", build_difference: "draft_model" }),
        entryFor("Large-6bit", { approximate_memory_bytes: gigabytes(28.3), build_of: "Large", build_difference: "more_detail" }),
        entryFor("Painter", { role: "image_generation", get_started: true, approximate_memory_bytes: gigabytes(6.2) })
    ];
}

function renderDownloadPage(catalogEntries, pageStateScript = "", suggestions = []) {
    const scriptContext = createDownloadModelsContext();
    const downloadModelsDocument = createDownloadModelsDocument();
    scriptContext.document = downloadModelsDocument;
    scriptContext.catalogDocument = { schema_version: 5, suggestions, entries: catalogEntries };
    vm.runInContext(
        `downloadModelsCatalogDocument = catalogDocument;
         ${pageStateScript}
         renderDownloadModelsCatalogDocument(catalogDocument)`,
        scriptContext
    );
    return downloadModelsDocument.catalogContainer;
}

function textsOfClass(rootElement, className) {
    return findRenderedElementsByClass(rootElement, className).map((element) => element.textContent);
}

test("should_fold_builds_under_their_lead_and_list_a_build_alone_when_its_lead_is_not_listed", () => {
    const scriptContext = createDownloadModelsContext();
    scriptContext.catalogDocument = { schema_version: 5, entries: catalogWithBuildsAndPicks() };
    const foldedModelIds = (modelIdsToKeep) => JSON.parse(vm.runInContext(
        `JSON.stringify(downloadModelsFoldedRows(
            downloadModelsCatalogRowsFromDocument(catalogDocument)
                .filter((catalogRow) => ${JSON.stringify(modelIdsToKeep)}.includes(catalogRow.modelId))
         ).map((foldedRow) => [foldedRow.catalogRow.modelId, foldedRow.buildRows.map((buildRow) => buildRow.modelId)]))`,
        scriptContext
    ));

    assert.deepEqual(foldedModelIds(["Small", "Small-6bit", "Large", "Large-draft", "Large-6bit"]), [
        ["Small", ["Small-6bit"]],
        ["Large", ["Large-draft", "Large-6bit"]]
    ]);
    assert.deepEqual(foldedModelIds(["Large-6bit"]), [["Large-6bit", []]]);
});

test("should_render_no_first_visit_starter_cards_or_suggestions_when_nothing_is_installed", () => {
    const catalogContainer = renderDownloadPage(
        catalogWithBuildsAndPicks(),
        `downloadModelsServingCeilingBytes = ${gigabytes(36.5)};`,
        [{ kind: "best_fit", huggingface_id: "astronomical-test/Small", model_id: "Small", tag: "Pick", reason: "Fits." }]
    );

    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-first-visit"), []);
    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-suggestions"), []);
    assert.equal(findRenderedElementsByClass(catalogContainer, "download-models-table-row").length, 6);
});

test("should_render_all_builds_flat_with_no_fold_toggles_and_no_suggestion_cards", () => {
    const catalogContainer = renderDownloadPage(
        catalogWithBuildsAndPicks({ Small: { ready_on_this_mac: true } }),
        `downloadModelsServingCeilingBytes = ${gigabytes(36.5)};`,
        [
            { kind: "stronger", huggingface_id: "astronomical-test/Large", model_id: "Large", tag: "A stronger model", reason: "Larger." },
            { kind: "pictures", huggingface_id: "astronomical-test/Painter", model_id: "Painter", tag: "Make pictures", reason: "Pictures." }
        ]
    );

    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-fold-toggle"), []);
    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-suggestions"), []);
    assert.deepEqual(
        textsOfClass(catalogContainer, "download-models-table-name"),
        ["Large", "Large-6bit", "Large-draft", "Painter", "Small", "Small-6bit"]
    );
});

test("should_filter_matching_models_flat_while_searching_without_grouping", () => {
    const catalogContainer = renderDownloadPage(catalogWithBuildsAndPicks(), 'downloadModelsSearchQuery = "large";');

    assert.deepEqual(findRenderedElementsByClass(catalogContainer, "download-models-fold-toggle"), []);
    assert.deepEqual(
        textsOfClass(catalogContainer, "download-models-table-name"),
        ["Large", "Large-6bit", "Large-draft"]
    );
});

test("should_list_a_models_size_and_memory_without_a_speed", () => {
    const catalogContainer = renderDownloadPage(
        [entryNamed("Measured", {})],
        'downloadModelsExpandedModelId = "Measured";'
    );
    const detailTexts = renderedTexts(catalogContainer).join("\n");

    assert.equal(detailTexts.includes("tokens a second"), false);
    assert.equal(detailTexts.includes("Memory while running"), true);
});
