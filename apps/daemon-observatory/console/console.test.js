const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const { createConsoleContext, attachRecordingElements } = require("./console-test-support.js");

test("formats exact Stable and dirty Development build identities from status", () => {
    const scriptContext = createConsoleContext();

    assert.equal(
        scriptContext.applicationIdentityTitle({
            version: "0.2.0",
            channel_display_name: "Stable",
            commit: "abcdef1",
            is_dirty: false
        }),
        "0.2.0 · Stable · abcdef1"
    );
    assert.equal(
        scriptContext.applicationIdentityTitle({
            version: "0.2.0",
            channel_display_name: "Development",
            commit: "1234567",
            is_dirty: true
        }),
        "0.2.0 · Development · 1234567-dirty"
    );
});

function createNavigationButton(observatoryDestination) {
    return {
        dataset: { observatoryDestination },
        attributes: {},
        addEventListener() {},
        setAttribute(attributeName, attributeText) { this.attributes[attributeName] = attributeText; },
        removeAttribute(attributeName) { delete this.attributes[attributeName]; }
    };
}

function createObservatoryView(observatoryView) {
    return { dataset: { observatoryView }, hidden: false };
}

test("defaults Observatory navigation to Overview", () => {
    const scriptContext = createConsoleContext();
    const navigationButtons = [createNavigationButton("overview"), createNavigationButton("chat")];
    const observatoryViews = [createObservatoryView("overview"), createObservatoryView("chat")];
    scriptContext.navigationButtons = navigationButtons;
    scriptContext.observatoryViews = observatoryViews;

    const activeViewIdentifier = vm.runInContext(
        "activateObservatoryView(null, navigationButtons, observatoryViews)",
        scriptContext
    );

    assert.equal(activeViewIdentifier, "overview");
    assert.equal(navigationButtons[0].attributes["aria-current"], "page");
    assert.equal(navigationButtons[1].attributes["aria-current"], undefined);
    assert.equal(observatoryViews[0].hidden, false);
    assert.equal(observatoryViews[1].hidden, true);
});

test("moves Observatory visibility and current state to a selected destination", () => {
    const scriptContext = createConsoleContext();
    const navigationButtons = [createNavigationButton("overview"), createNavigationButton("download-models")];
    const observatoryViews = [createObservatoryView("overview"), createObservatoryView("download-models")];
    scriptContext.navigationButtons = navigationButtons;
    scriptContext.observatoryViews = observatoryViews;

    const activeViewIdentifier = vm.runInContext(
        'activateObservatoryView("download-models", navigationButtons, observatoryViews)',
        scriptContext
    );

    assert.equal(activeViewIdentifier, "download-models");
    assert.equal(navigationButtons[0].attributes["aria-current"], undefined);
    assert.equal(navigationButtons[1].attributes["aria-current"], "page");
    assert.equal(observatoryViews[0].hidden, true);
    assert.equal(observatoryViews[1].hidden, false);
});

test("activates a directly requested Observatory path without replacing it", () => {
    const scriptContext = createConsoleContext();
    const navigationButtons = [createNavigationButton("overview"), createNavigationButton("download-models")];
    const observatoryViews = [createObservatoryView("overview"), createObservatoryView("download-models")];
    const replacedPaths = [];
    scriptContext.document = {
        querySelectorAll(selector) {
            if (selector === "[data-observatory-opens]") return [];
            return selector === "[data-observatory-destination]" ? navigationButtons : observatoryViews;
        }
    };
    scriptContext.window = {
        location: { pathname: "/download-models" },
        addEventListener() {}
    };
    scriptContext.history = {
        pushState() {},
        replaceState(unusedState, unusedTitle, observatoryPath) {
            replacedPaths.push(observatoryPath);
        }
    };

    vm.runInContext("wireObservatoryNavigation()", scriptContext);

    assert.equal(navigationButtons[1].attributes["aria-current"], "page");
    assert.equal(observatoryViews[1].hidden, false);
    assert.deepEqual(replacedPaths, []);
});

test("should_open_overview_for_the_retired_model_path_and_show_its_address", () => {
    const scriptContext = createConsoleContext();
    const navigationButtons = [createNavigationButton("overview"), createNavigationButton("download-models")];
    const observatoryViews = [createObservatoryView("overview"), createObservatoryView("download-models")];
    const replacedPaths = [];
    scriptContext.document = {
        querySelectorAll(selector) {
            if (selector === "[data-observatory-opens]") return [];
            return selector === "[data-observatory-destination]" ? navigationButtons : observatoryViews;
        }
    };
    scriptContext.window = { location: { pathname: "/model" }, addEventListener() {} };
    scriptContext.history = {
        pushState() {},
        replaceState(unusedState, unusedTitle, observatoryPath) {
            replacedPaths.push(observatoryPath);
        }
    };

    vm.runInContext("wireObservatoryNavigation()", scriptContext);

    assert.equal(observatoryViews[0].hidden, false, "the model facts now live on Overview");
    assert.equal(navigationButtons[0].attributes["aria-current"], "page");
    assert.deepEqual(replacedPaths, ["/overview"]);
});

test("should_open_download_models_for_the_retired_library_path_and_show_its_address", () => {
    const scriptContext = createConsoleContext();
    const navigationButtons = [createNavigationButton("overview"), createNavigationButton("download-models")];
    const observatoryViews = [createObservatoryView("overview"), createObservatoryView("download-models")];
    const replacedPaths = [];
    scriptContext.document = {
        querySelectorAll(selector) {
            if (selector === "[data-observatory-opens]") return [];
            return selector === "[data-observatory-destination]" ? navigationButtons : observatoryViews;
        }
    };
    scriptContext.window = { location: { pathname: "/library" }, addEventListener() {} };
    scriptContext.history = {
        pushState() {},
        replaceState(unusedState, unusedTitle, observatoryPath) {
            replacedPaths.push(observatoryPath);
        }
    };

    vm.runInContext("wireObservatoryNavigation()", scriptContext);

    assert.equal(observatoryViews[1].hidden, false);
    assert.equal(navigationButtons[1].attributes["aria-current"], "page");
    assert.deepEqual(replacedPaths, ["/download-models"]);
});

test("should_open_settings_for_the_retired_configuration_path_and_show_its_address", () => {
    const scriptContext = createConsoleContext();
    const navigationButtons = [createNavigationButton("overview"), createNavigationButton("settings")];
    const observatoryViews = [createObservatoryView("overview"), createObservatoryView("settings")];
    const replacedPaths = [];
    scriptContext.document = {
        querySelectorAll(selector) {
            if (selector === "[data-observatory-opens]") return [];
            return selector === "[data-observatory-destination]" ? navigationButtons : observatoryViews;
        }
    };
    scriptContext.window = { location: { pathname: "/configuration" }, addEventListener() {} };
    scriptContext.history = {
        pushState() {},
        replaceState(unusedState, unusedTitle, observatoryPath) {
            replacedPaths.push(observatoryPath);
        }
    };

    vm.runInContext("wireObservatoryNavigation()", scriptContext);

    assert.equal(observatoryViews[1].hidden, false, "the memory limit lives on Settings");
    assert.equal(navigationButtons[1].attributes["aria-current"], "page");
    assert.deepEqual(replacedPaths, ["/settings"]);
});

test("should_retain_direct_download_models_navigation_and_restore_it_from_browser_history", () => {
    const scriptContext = createConsoleContext();
    const navigationButtons = [createNavigationButton("overview"), createNavigationButton("download-models")];
    const observatoryViews = [createObservatoryView("overview"), createObservatoryView("download-models")];
    let popstateHandler;
    scriptContext.document = {
        querySelectorAll(selector) {
            if (selector === "[data-observatory-opens]") return [];
            return selector === "[data-observatory-destination]" ? navigationButtons : observatoryViews;
        }
    };
    scriptContext.window = {
        location: { pathname: "/download-models" },
        addEventListener(eventName, eventHandler) {
            if (eventName === "popstate") { popstateHandler = eventHandler; }
        }
    };
    scriptContext.history = { pushState() {}, replaceState() {} };

    vm.runInContext("wireObservatoryNavigation()", scriptContext);
    assert.equal(navigationButtons[1].attributes["aria-current"], "page");
    assert.equal(observatoryViews[1].hidden, false);

    scriptContext.window.location.pathname = "/overview";
    popstateHandler();
    scriptContext.window.location.pathname = "/download-models";
    popstateHandler();

    assert.equal(navigationButtons[1].attributes["aria-current"], "page");
    assert.equal(observatoryViews[1].hidden, false);
});

test("selects the ready model metadata instead of the first advertised model", () => {
    const scriptContext = createConsoleContext();
    const selectedModel = vm.runInContext(
        'selectAdvertisedModel([{ id: "first" }, { id: "ready" }], "ready")',
        scriptContext
    );

    assert.equal(selectedModel.id, "ready");
});

test("detects configured and effective generation mismatch", () => {
    const scriptContext = createConsoleContext();

    assert.equal(
        scriptContext.configurationRequiresRestart({
            configured_generation: "configured",
            effective_generation: "effective",
            restart_required: false
        }),
        true
    );
    assert.equal(
        scriptContext.configurationRequiresRestart({
            configured_generation: "same",
            effective_generation: "same",
            restart_required: false
        }),
        false
    );
});

test("renders a path-safe duplicate-model warning with its reveal control", () => {
    const scriptContext = createConsoleContext();
    const warningElement = { hidden: true };
    const messageElement = { textContent: "" };
    scriptContext.document.getElementById = (elementId) => ({
        "model-discovery-warning": warningElement,
        "model-discovery-warning-message": messageElement
    })[elementId];

    scriptContext.renderModelDiscoveryDiagnostic({
        model_discovery_diagnostics: [{
            code: "ambiguous_model_identity",
            model_id: "shared-model",
            configured_root_numbers: [1, 2]
        }]
    });

    assert.equal(warningElement.hidden, false);
    assert.equal(
        messageElement.textContent,
        "Model shared-model appears in model_directories entries 1, 2. Remove one duplicate root."
    );
    assert.equal(messageElement.textContent.includes("private-root-marker"), false);
});

test("should_show_a_reveal_failure_inside_the_discovery_warning_that_holds_the_button", async () => {
    const scriptContext = createConsoleContext();
    const elementsById = attachRecordingElements(scriptContext);
    scriptContext.fetch = async () => ({ ok: false });

    await vm.runInContext("revealConfig()", scriptContext);

    assert.equal(elementsById["model-discovery-reveal-feedback"].textContent, "Could not reveal the configuration file.");
});

test("should_clear_an_earlier_reveal_failure_when_the_reveal_succeeds", async () => {
    const scriptContext = createConsoleContext();
    const elementsById = attachRecordingElements(scriptContext);
    elementsById["model-discovery-reveal-feedback"] = { textContent: "Could not reveal the configuration file." };
    scriptContext.fetch = async () => ({ ok: true });

    await vm.runInContext("revealConfig()", scriptContext);

    assert.equal(elementsById["model-discovery-reveal-feedback"].textContent, "");
});

test("maps every observatory destination to a stable URL path", () => {
    const scriptContext = createConsoleContext();

    const pathMap = vm.runInContext("OBSERVATORY_PATH_MAP", scriptContext);

    assert.equal(pathMap.overview, "/overview");
    assert.equal(pathMap.chat, "/chat");
    assert.equal(pathMap["download-models"], "/download-models");
    assert.equal(pathMap.library, undefined, "the Library page was renamed Download Models");
    assert.equal(pathMap.connect, "/connect");
    assert.equal(pathMap.clients, "/clients");
    assert.equal(pathMap.ngram, undefined, "N-Gram Studio is served as its own standalone console at /ngram");
    assert.equal(pathMap.memory, undefined, "the Memory page was merged into Under the hood");
    assert.equal(pathMap.cache, undefined);
    assert.equal(pathMap.model, undefined, "the Model page was folded into Overview");
    assert.equal(pathMap.models, "/models");
    assert.equal(pathMap.settings, "/settings");
    assert.equal(pathMap.tuning, undefined, "per-model configuration moved onto Models");
    assert.equal(pathMap.configuration, undefined, "the Configuration page was split into Settings and Tuning");
});

test("maps every observatory URL path back to its destination", () => {
    const scriptContext = createConsoleContext();

    const reverseMap = vm.runInContext("OBSERVATORY_PATH_TO_DESTINATION_MAP", scriptContext);

    assert.equal(reverseMap["/overview"], "overview");
    assert.equal(reverseMap["/chat"], "chat");
    assert.equal(reverseMap["/download-models"], "download-models");
    assert.equal(reverseMap["/library"], undefined, "the retired path is resolved separately");
    assert.equal(reverseMap["/connect"], "connect");
    assert.equal(reverseMap["/clients"], "clients");
    assert.equal(reverseMap["/ngram"], undefined, "N-Gram Studio is served as its own standalone console");
    assert.equal(reverseMap["/memory"], undefined, "the retired path is resolved separately");
    assert.equal(reverseMap["/cache"], undefined);
    assert.equal(reverseMap["/model"], undefined, "the retired path is resolved separately");
    assert.equal(reverseMap["/models"], "models");
    assert.equal(reverseMap["/settings"], "settings");
    assert.equal(reverseMap["/tuning"], undefined, "the retired path is resolved separately");
    assert.equal(reverseMap["/configuration"], undefined, "the retired path is resolved separately");
});

test("should_open_under_the_hood_from_the_retired_memory_address", () => {
    const scriptContext = createConsoleContext();

    const retiredDestinations = vm.runInContext("OBSERVATORY_RETIRED_PATH_DESTINATIONS", scriptContext);

    assert.equal(retiredDestinations["/memory"], "experts");
    assert.equal(retiredDestinations["/experts"], undefined, "Under the hood keeps its own address");
});

test("defaults observatory to the overview destination path", () => {
    const scriptContext = createConsoleContext();

    const defaultDestination = vm.runInContext("OBSERVATORY_DEFAULT_DESTINATION", scriptContext);
    const defaultPath = vm.runInContext("OBSERVATORY_DEFAULT_PATH", scriptContext);

    assert.equal(defaultDestination, "overview");
    assert.equal(defaultPath, "/overview");
});

test("should_stop_naming_an_unloaded_model_in_the_status_header", () => {
    const scriptContext = createConsoleContext();
    const elementsById = attachRecordingElements(scriptContext);

    vm.runInContext("renderStatusHeader({ status: 'ready', ready_model_id: 'loaded-model' })", scriptContext);
    assert.equal(elementsById["status-model-id"].textContent, "loaded-model");
    vm.runInContext("renderStatusHeader({ status: 'ready', ready_model_id: null })", scriptContext);

    assert.equal(elementsById["status-model-id"].textContent, "No model loaded");
});

test("should_name_unloading_and_loading_distinctly_in_the_status_header", () => {
    const scriptContext = createConsoleContext();
    const elementsById = attachRecordingElements(scriptContext);

    vm.runInContext(
        "renderStatusHeader({ status: 'unloading', unloading_model_id: 'freed-model', ready_model_id: null })",
        scriptContext
    );
    assert.equal(elementsById["status-word"].textContent, "Unloading…");
    assert.equal(elementsById["status-model-id"].textContent, "freed-model");

    vm.runInContext(
        "renderStatusHeader({ status: 'ready', ready_model_id: 'old-model', " +
            "model_load_in_flight: { model_id: 'new-model' } })",
        scriptContext
    );
    assert.equal(elementsById["status-word"].textContent, "Loading new-model…");

    vm.runInContext("renderStatusHeader({ status: 'loading', ready_model_id: null })", scriptContext);
    assert.equal(elementsById["status-word"].textContent, "Starting…");
});

function thinTalkLinkContext() {
    const scriptContext = createConsoleContext();
    const linkAttributes = new Map();
    scriptContext.document.getElementById = function () {
        return {
            setAttribute(attributeName, attributeValue) { linkAttributes.set(attributeName, attributeValue); },
            removeAttribute(attributeName) { linkAttributes.delete(attributeName); },
        };
    };
    return { scriptContext, linkAttributes };
}

test("should_open_thin_talk_through_the_development_scheme_in_development", () => {
    const { scriptContext, linkAttributes } = thinTalkLinkContext();

    vm.runInContext('renderThinTalkLink("development")', scriptContext);

    assert.equal(linkAttributes.get("href"), "astronomical-dev://chat");
});

test("should_open_thin_talk_through_the_stable_scheme_in_stable", () => {
    const { scriptContext, linkAttributes } = thinTalkLinkContext();

    vm.runInContext('renderThinTalkLink("stable")', scriptContext);

    assert.equal(linkAttributes.get("href"), "astronomical://chat");
});

test("should_offer_no_thin_talk_link_for_an_unknown_channel", () => {
    for (const unknownChannel of ["unknown", "", "constructor"]) {
        const { scriptContext, linkAttributes } = thinTalkLinkContext();
        linkAttributes.set("href", "astronomical://chat");

        vm.runInContext(`renderThinTalkLink("${unknownChannel}")`, scriptContext);

        assert.equal(linkAttributes.has("href"), false, unknownChannel);
    }
});

test("should_keep_every_chat_link_out_of_download_models_and_the_shell", () => {
    const downloadModelsRenderScript = fs.readFileSync(path.join(__dirname, "download-models-render.js"), "utf8");
    const downloadModelsRowScript = fs.readFileSync(path.join(__dirname, "download-models-row.js"), "utf8");
    const downloadModelsInstalledScript = fs.readFileSync(path.join(__dirname, "download-models-installed.js"), "utf8");
    const consoleShell = fs.readFileSync(path.join(__dirname, "index.html"), "utf8");
    const hardcodingSources = [downloadModelsRenderScript, downloadModelsRowScript, downloadModelsInstalledScript, consoleShell];
    for (const hardcodingSource of hardcodingSources) {
        assert.equal(hardcodingSource.includes("astronomical://"), false);
        assert.equal(hardcodingSource.includes("astronomical-dev://"), false);
    }
});

/** A document whose elements are created on first lookup and keep their text. */

function createSectionButton(observatoryDestination, sectionViews) {
    const sectionButton = createNavigationButton(observatoryDestination);
    sectionButton.dataset.observatoryGroup = sectionViews;
    return sectionButton;
}

function createSubnavigationButton(observatoryDestination, observatorySection) {
    const subnavigationButton = createNavigationButton(observatoryDestination);
    subnavigationButton.dataset.observatorySection = observatorySection;
    subnavigationButton.hidden = false;
    return subnavigationButton;
}

function activateWithSections(requestedView) {
    const scriptContext = createConsoleContext();
    const subnavigation = { hidden: false };
    scriptContext.document.getElementById = (elementId) => (elementId === "observatory-subnavigation" ? subnavigation : null);
    const navigationButtons = [
        createNavigationButton("overview"),
        createSectionButton("settings", "settings tuning"),
        createNavigationButton("experts"),
        createSubnavigationButton("settings", "settings"),
        createSubnavigationButton("tuning", "settings")
    ];
    scriptContext.navigationButtons = navigationButtons;
    scriptContext.observatoryViews = ["overview", "settings", "tuning", "experts"].map(createObservatoryView);
    vm.runInContext(`activateObservatoryView(${JSON.stringify(requestedView)}, navigationButtons, observatoryViews)`, scriptContext);
    return { navigationButtons, subnavigation };
}

test("should_keep_a_section_current_on_each_of_its_pages_and_show_only_its_tabs", () => {
    const { navigationButtons, subnavigation } = activateWithSections("tuning");

    assert.equal(subnavigation.hidden, false);
    assert.deepEqual(
        navigationButtons.map((navigationButton) => navigationButton.attributes["aria-current"] || ""),
        ["", "page", "", "", "page"],
        "Settings and its Tuning tab are current"
    );
    assert.deepEqual(
        navigationButtons.slice(3).map((subnavigationButton) => subnavigationButton.hidden),
        [false, false],
        "the Settings and Tuning tabs show"
    );
});

test("should_show_under_the_hood_as_one_page_without_a_second_row_of_tabs", () => {
    const { navigationButtons, subnavigation } = activateWithSections("experts");

    assert.equal(subnavigation.hidden, true);
    assert.equal(navigationButtons[2].attributes["aria-current"], "page");
});

test("should_hide_the_second_row_of_tabs_on_a_page_without_a_section", () => {
    const { navigationButtons, subnavigation } = activateWithSections("overview");

    assert.equal(subnavigation.hidden, true);
    assert.equal(navigationButtons[0].attributes["aria-current"], "page");
});

test("should_open_the_models_tab_from_see_all_models_without_marking_the_shortcut_current", () => {
    const scriptContext = createConsoleContext();
    const clickedTabs = [];
    const modelsTab = createNavigationButton("download-models");
    modelsTab.click = () => clickedTabs.push("download-models");
    const navigationButtons = [createNavigationButton("overview"), modelsTab];
    const shortcutListeners = [];
    const seeAllButton = {
        dataset: { observatoryOpens: "download-models" },
        attributes: {},
        addEventListener(eventName, listener) { shortcutListeners.push(listener); }
    };
    const missingTabShortcut = { dataset: { observatoryOpens: "no-such-view" }, addEventListener(eventName, listener) { shortcutListeners.push(listener); } };
    scriptContext.document = {
        querySelectorAll(selector) {
            return selector === "[data-observatory-opens]" ? [seeAllButton, missingTabShortcut] : [];
        }
    };

    vm.runInContext("wireObservatoryShortcuts", scriptContext)(navigationButtons);
    for (const shortcutListener of shortcutListeners) shortcutListener();

    assert.deepEqual(clickedTabs, ["download-models"], "a shortcut to a missing view does nothing");
    assert.equal(seeAllButton.attributes["aria-current"], undefined);
});

test("should_update_models_ane_vision_telemetry_in_place_without_rebuilding_tuning_page_on_status_polls", async () => {
    const scriptContext = createConsoleContext();
    attachRecordingElements(scriptContext);
    scriptContext.document.body = { dataset: {} };
    scriptContext.document.querySelectorAll = () => [];
    scriptContext.renderOverviewNow = () => {};
    scriptContext.renderOverviewClientLine = () => {};
    scriptContext.renderOverviewNextStep = () => {};
    scriptContext.renderOverviewMemory = () => {};
    scriptContext.renderOverviewModel = () => {};
    scriptContext.renderOverviewSession = () => {};
    scriptContext.rememberMemoryPageStatus = () => {};
    scriptContext.renderMemoryLimitControl = () => {};
    scriptContext.renderConfigurationStatus = () => {};
    scriptContext.renderNeuralEnginePanel = () => {};
    scriptContext.renderUnderTheHoodNeuralEngine = () => {};
    scriptContext.pollSystemTelemetry = async () => {};
    scriptContext.configurationEditorState = { schema: {}, workingDocument: {} };
    let tuningRebuildCount = 0;
    let liveSyncCount = 0;
    scriptContext.renderTuningPage = () => { tuningRebuildCount += 1; };
    scriptContext.syncInstalledModelsLiveTelemetry = () => { liveSyncCount += 1; };

    let currentStatus = {
        status: "ready",
        ready_model_id: "Qwen4-35B-ANE",
        neural_engine_vision: { layer_count: 27, gpu_memory_saved_bytes: 912680550, images_encoded_count: 56 }
    };
    scriptContext.fetch = async () => ({ ok: true, json: async () => currentStatus });

    // Initial load of a model structurally updates /models once.
    await vm.runInContext("pollStatus()", scriptContext);
    assert.equal(tuningRebuildCount, 1);
    assert.equal(liveSyncCount, 0);

    // Identical repeated poll triggers neither full redraw nor live sync.
    await vm.runInContext("pollStatus()", scriptContext);
    assert.equal(tuningRebuildCount, 1);
    assert.equal(liveSyncCount, 0);

    // Live ANE vision image-count increments must update in place, NEVER rebuild /models.
    currentStatus = {
        ...currentStatus,
        neural_engine_vision: { layer_count: 27, gpu_memory_saved_bytes: 912680550, images_encoded_count: 57 }
    };
    await vm.runInContext("pollStatus()", scriptContext);
    currentStatus = {
        ...currentStatus,
        neural_engine_vision: { layer_count: 27, gpu_memory_saved_bytes: 912680550, images_encoded_count: 58 }
    };
    await vm.runInContext("pollStatus()", scriptContext);
    assert.equal(tuningRebuildCount, 1, "encoding images must never tear down #tuning-list or #tuning-detail");
    assert.equal(liveSyncCount, 2, "each telemetry tick updates live notes in place");

    // Boundary: unloading or swapping to another model triggers one structural redraw.
    currentStatus = { status: "ready", ready_model_id: null, neural_engine_vision: null };
    await vm.runInContext("pollStatus()", scriptContext);
    assert.equal(tuningRebuildCount, 2);
});
