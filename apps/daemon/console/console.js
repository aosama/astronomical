// Astronomical Observatory telemetry and controls.
// All model output is rendered via textContent only; never innerHTML.

const STATUS_URL = "/v1/status";
const MODELS_URL = "/v1/models";
const ASTRO_SSD_PROMPT_CACHE_STATS_URL = "/v1/ssd-prompt-cache/stats";
const SYSTEM_TELEMETRY_URL = "/v1/system/telemetry";
const CONFIG_REVEAL_URL = "/v1/config/reveal";
const POLL_INTERVAL_MILLIS = 1000;

const OBSERVATORY_PATH_MAP = {
    overview: "/overview",
    chat: "/chat",
    experts: "/experts",
    models: "/models",
    "download-models": "/download-models",
    connect: "/connect",
    clients: "/clients",
    settings: "/settings"
};

// Retired addresses still open the page that replaced them: the Model page was
// folded into Overview, /library opens Download, /tuning opens Models (which now
// holds downloaded models and per-model settings), /configuration opens Settings,
// and /memory opens Under the hood.
const OBSERVATORY_RETIRED_PATH_DESTINATIONS = {
    "/model": "overview",
    "/library": "download-models",
    "/tuning": "models",
    "/configuration": "settings",
    "/memory": "experts"
};

const OBSERVATORY_PATH_TO_DESTINATION_MAP = Object.fromEntries(
    Object.entries(OBSERVATORY_PATH_MAP).map(([destination, path]) => [path, destination])
);

const OBSERVATORY_DEFAULT_DESTINATION = "overview";
const OBSERVATORY_DEFAULT_PATH = "/overview";

let selectedModelId = null;
// The model the worker reports as loaded (status ready_model_id), or null.
let loadedModelId = null;
// The loaded model's drafter report and its last reply's drafting, from the
// same status poll; the Models page reads both.
let loadedDraftModel = null;
let loadedReplyDrafting = null;
let loadedNeuralEngineVision = null;

document.addEventListener("DOMContentLoaded", () => {
    console.log("observatory boot");
    // Navigation runs first: it shows the view for the address (retired ones
    // included), and the configuration editor loads only when its view is shown.
    wireObservatoryNavigation();
    wireDownloadModelsCatalog();
    if (typeof wireDownloadModelsUpdates === "function") {
        wireDownloadModelsUpdates();
    }
    wireConnectMaterial();
    wireExpertObservatory();
    wireMemoryPage();
    wireOverviewRightNow();
    wireConfigurationEditor();
    if (typeof wireClientsMonitor === "function") {
        wireClientsMonitor();
    }
    pollStatus();
    pollAstroSsdPromptCacheStats();
    pollModels();
    setInterval(pollStatus, POLL_INTERVAL_MILLIS);
    setInterval(pollAstroSsdPromptCacheStats, POLL_INTERVAL_MILLIS);
    setInterval(pollModels, POLL_INTERVAL_MILLIS);
    if (typeof pollClientsActivity === "function") {
        setInterval(pollClientsActivity, POLL_INTERVAL_MILLIS);
    }
    wireConfigRevealControl();
    wireMemoryLimitControl();
});

function wireObservatoryNavigation() {
    const navigationButtons = Array.from(
        document.querySelectorAll("[data-observatory-destination]")
    );
    const observatoryViews = Array.from(document.querySelectorAll("[data-observatory-view]"));
    const activateCurrentObservatoryPath = () => {
        const currentObservatoryPath = window.location.pathname;
        const matchedDestination = OBSERVATORY_PATH_TO_DESTINATION_MAP[currentObservatoryPath]
            || OBSERVATORY_RETIRED_PATH_DESTINATIONS[currentObservatoryPath]
            || OBSERVATORY_DEFAULT_DESTINATION;
        activateObservatoryView(matchedDestination, navigationButtons, observatoryViews, false);
        if (!OBSERVATORY_PATH_TO_DESTINATION_MAP[currentObservatoryPath]) {
            history.replaceState(null, "", OBSERVATORY_PATH_MAP[matchedDestination] || OBSERVATORY_DEFAULT_PATH);
        }
    };
    navigationButtons.forEach((navigationButton) => {
        navigationButton.addEventListener("click", () => {
            activateObservatoryView(
                navigationButton.dataset.observatoryDestination,
                navigationButtons,
                observatoryViews,
                /* updateHistory */ true
            );
        });
    });
    wireObservatoryShortcuts(navigationButtons);
    window.addEventListener("popstate", activateCurrentObservatoryPath);
    activateCurrentObservatoryPath();
}

// A button inside a page that leads to another view (Home's "See all models")
// works through that view's own tab, so it is never itself marked as the
// current page alongside the tab.
function wireObservatoryShortcuts(navigationButtons) {
    document.querySelectorAll("[data-observatory-opens]").forEach((shortcutButton) => {
        shortcutButton.addEventListener("click", () => {
            const destinationTab = navigationButtons.find((navigationButton) =>
                navigationButton.dataset.observatoryDestination === shortcutButton.dataset.observatoryOpens);
            if (destinationTab) destinationTab.click();
        });
    });
}

function activateObservatoryView(requestedViewIdentifier, navigationButtons, observatoryViews, updateHistory) {
    const requestedViewExists = observatoryViews.some(
        (observatoryView) => observatoryView.dataset.observatoryView === requestedViewIdentifier
    );
    const activeViewIdentifier = requestedViewExists ? requestedViewIdentifier : "overview";
    observatoryViews.forEach((observatoryView) => {
        observatoryView.hidden = observatoryView.dataset.observatoryView !== activeViewIdentifier;
    });
    navigationButtons.forEach((navigationButton) => {
        if (isObservatoryNavigationButtonCurrent(navigationButton, activeViewIdentifier)) {
            navigationButton.setAttribute("aria-current", "page");
        } else {
            navigationButton.removeAttribute("aria-current");
        }
    });
    showObservatorySubnavigation(navigationButtons, activeViewIdentifier);
    const targetPath = OBSERVATORY_PATH_MAP[activeViewIdentifier] || OBSERVATORY_DEFAULT_PATH;
    if (updateHistory) {
        history.pushState(null, "", targetPath);
    }
    return activeViewIdentifier;
}

// A section button stays current on every page of its section (Settings on
// Tuning); any other button only on its own page.
function isObservatoryNavigationButtonCurrent(navigationButton, activeViewIdentifier) {
    const sectionViews = (navigationButton.dataset.observatoryGroup || "").split(" ");
    return navigationButton.dataset.observatoryDestination === activeViewIdentifier
        || sectionViews.includes(activeViewIdentifier);
}

// The second row of tabs shows the pages of the active section, and only for
// a section with more than one page.
function showObservatorySubnavigation(navigationButtons, activeViewIdentifier) {
    const subnavigation = typeof document.getElementById === "function"
        ? document.getElementById("observatory-subnavigation")
        : null;
    const sectionButton = navigationButtons.find(
        (navigationButton) => (navigationButton.dataset.observatoryGroup || "").split(" ").includes(activeViewIdentifier)
    );
    const activeSection = sectionButton ? sectionButton.dataset.observatoryDestination : null;
    if (subnavigation) subnavigation.hidden = activeSection === null;
    navigationButtons
        .filter((navigationButton) => navigationButton.dataset.observatorySection)
        .forEach((subnavigationButton) => {
            subnavigationButton.hidden = subnavigationButton.dataset.observatorySection !== activeSection;
        });
}

async function pollStatus() {
    void pollSystemTelemetry();
    try {
        const response = await fetch(STATUS_URL);
        if (!response.ok) { setStatusUnavailable(); return; }
        const data = await response.json();
        renderApplicationIdentity(data.application);
        renderStatusHeader(data);
        const previousLoadedModelId = loadedModelId;
        const previousAneVisionEncodedCount = loadedNeuralEngineVision?.images_encoded_count ?? null;
        loadedModelId = data.ready_model_id || null;
        loadedDraftModel = data.draft_model || null;
        loadedReplyDrafting = (data.drafting && data.drafting.last_reply) || null;
        loadedNeuralEngineVision = data.neural_engine_vision || null;
        const nextAneVisionEncodedCount = loadedNeuralEngineVision?.images_encoded_count ?? null;
        if ((previousLoadedModelId !== loadedModelId || previousAneVisionEncodedCount !== nextAneVisionEncodedCount)
            && typeof configurationEditorState !== "undefined"
            && configurationEditorState.schema !== null
            && configurationEditorState.workingDocument !== null
            && typeof renderTuningPage === "function") {
            renderTuningPage();
        }
        renderOverviewNow(data);
        if (typeof renderOverviewClientLine === "function") {
            renderOverviewClientLine(data);
        }
        renderOverviewNextStep();
        renderOverviewMemory(data);
        renderOverviewModel(data, readExpertPlacement(data));
        renderOverviewSession(data);
        rememberMemoryPageStatus(data);
        renderMemoryLimitControl(data);
        renderConfigurationStatus(data);
        renderNeuralEnginePanel(data);
        if (typeof renderUnderTheHoodNeuralEngine === "function") {
            renderUnderTheHoodNeuralEngine(data);
        }
        renderModelDiscoveryDiagnostic(data.configuration);
    } catch (fetchError) {
        setStatusUnavailable();
    }
}

function applicationIdentityTitle(applicationIdentity) {
    if (!applicationIdentity) { return "Version unavailable"; }
    const dirtySuffix = applicationIdentity.is_dirty ? "-dirty" : "";
    const channelTitle = applicationIdentity.channel_display_name || applicationIdentity.channel || "Unknown";
    return `${applicationIdentity.version || "unknown"} · ${channelTitle} · ${applicationIdentity.commit || "unknown"}${dirtySuffix}`;
}

function configurationRequiresRestart(configurationDocument) {
    if (!configurationDocument) { return false; }
    return configurationDocument.restart_required === true
        || (configurationDocument.configured_generation
            && configurationDocument.configured_generation
                !== configurationDocument.effective_generation);
}

function renderModelDiscoveryDiagnostic(configurationDocument) {
    const warningElement = document.getElementById("model-discovery-warning");
    const messageElement = document.getElementById("model-discovery-warning-message");
    const diagnostic = configurationDocument
        && Array.isArray(configurationDocument.model_discovery_diagnostics)
        ? configurationDocument.model_discovery_diagnostics[0]
        : null;
    if (!diagnostic || diagnostic.code !== "ambiguous_model_identity"
        || typeof diagnostic.model_id !== "string"
        || !Array.isArray(diagnostic.configured_root_numbers)) {
        warningElement.hidden = true;
        messageElement.textContent = "";
        // A reveal failure belongs to the warning it was shown in, not to the next one.
        const revealFeedback = document.getElementById("model-discovery-reveal-feedback");
        if (revealFeedback) { revealFeedback.textContent = ""; }
        return;
    }
    const configuredRootNumbers = diagnostic.configured_root_numbers.join(", ");
    messageElement.textContent = `Model ${diagnostic.model_id} appears in model_directories entries ${configuredRootNumbers}. Remove one duplicate root.`;
    warningElement.hidden = false;
}

// Each channel opens Thin Talk through its own scheme, because macOS hands a shared
// one to whichever installed app it prefers. There is deliberately no default: a
// channel missing here gets no link rather than a link to another instance.
// The daemon reports only these two channels, and an App Store build reports stable.
// Mirrors ApplicationChannel.chatURLScheme and xtask's channel profiles.
const THIN_TALK_CHAT_LINKS = new Map([
    ["development", "astronomical-dev://chat"],
    ["stable", "astronomical://chat"],
]);

function thinTalkChatLink(applicationChannel) {
    return THIN_TALK_CHAT_LINKS.get(applicationChannel) || null;
}

// The header's Open chat button and the Chat page's link both open this
// channel's chat window.
function renderThinTalkLink(applicationChannel) {
    const chatLink = thinTalkChatLink(applicationChannel);
    for (const openChatLinkId of ["open-thin-talk", "header-open-chat"]) {
        const openChatLink = document.getElementById(openChatLinkId);
        if (!openChatLink) continue;
        if (chatLink) {
            openChatLink.setAttribute("href", chatLink);
        } else {
            openChatLink.removeAttribute("href");
        }
    }
}

function renderApplicationIdentity(applicationIdentity) {
    const identityTitle = applicationIdentityTitle(applicationIdentity);
    document.getElementById("application-build-identity").textContent = identityTitle;
    document.getElementById("footer-application-identity").textContent = identityTitle;
    if (!applicationIdentity) { return; }
    document.getElementById("application-channel").textContent =
        applicationIdentity.channel_display_name || applicationIdentity.channel;
    document.body.dataset.applicationChannel = applicationIdentity.channel || "unknown";
    renderThinTalkLink(applicationIdentity.channel);
}

async function pollSystemTelemetry() {
    try {
        const response = await fetch(SYSTEM_TELEMETRY_URL);
        if (!response.ok) {
            renderOverviewMemoryPressure(null);
            return;
        }
        const telemetryDocument = await response.json();
        renderOverviewMemoryPressure(telemetryDocument.memory_pressure);
    } catch (fetchError) {
        renderOverviewMemoryPressure(null);
    }
}

function setStatusUnavailable() {
    const header = document.getElementById("status-header");
    header.className = "status-header unavailable";
    document.getElementById("status-word").textContent = "Unavailable";
    document.getElementById("status-model-id").textContent = "No model loaded";
    // With no answer, nothing on Overview may keep describing the last model.
    renderOverviewNow(null);
    if (typeof renderOverviewClientLine === "function") {
        renderOverviewClientLine(null);
    }
    renderOverviewModel(null, {});
    renderOverviewMemory({});
    if (typeof renderNeuralEnginePanel === "function") {
        renderNeuralEnginePanel({});
    }
    if (typeof renderUnderTheHoodNeuralEngine === "function") {
        renderUnderTheHoodNeuralEngine({});
    }
}

function renderStatusHeader(data) {
    const header = document.getElementById("status-header");
    const statusWord = document.getElementById("status-word");
    const modelIdLabel = document.getElementById("status-model-id");
    const status = data.status || "unavailable";
    const activity = data.activity || "idle";
    const loadInFlight = data.model_load_in_flight || null;
    const isActive = activity === "prompt_processing" || activity === "generating";
    let className = "status-header " + status;
    if (isActive && status === "ready") { className += " active"; }
    header.className = className;
    if (status === "unloading") {
        statusWord.textContent = "Unloading…";
    } else if (loadInFlight) {
        // A load report names the model being loaded, even while the status
        // still reads ready during a swap.
        const loadingModelId = loadInFlight.model_id;
        statusWord.textContent = loadingModelId ? "Loading " + loadingModelId + "…" : "Loading model…";
    } else if (status === "loading") {
        statusWord.textContent = "Starting…";
    } else if (status === "ready") {
        statusWord.textContent = isActive ? describeActivity(activity) : "Ready";
    } else {
        statusWord.textContent = "Unavailable";
    }
    const readyModelId = data.ready_model_id || null;
    if (status === "unloading") {
        const unloadingModelId = data.unloading_model_id || null;
        modelIdLabel.textContent = unloadingModelId || "No model loaded";
    } else if (readyModelId) {
        modelIdLabel.textContent = readyModelId;
        selectedModelId = readyModelId;
    } else {
        // A ready worker with no model is the normal state after an idle
        // unload, so the header must stop naming the model it let go.
        modelIdLabel.textContent = "No model loaded";
    }
}

function describeActivity(activity) {
    if (activity === "prompt_processing") { return "Processing prompt"; }
    if (activity === "generating") { return "Generating"; }
    return "Active";
}

async function pollModels() {
    try {
        const response = await fetch(MODELS_URL);
        if (!response.ok) { return; }
        const modelsResponse = await response.json();
        const models = modelsResponse.data || [];
        const selectedModel = selectAdvertisedModel(models, selectedModelId);
        renderConnectionMaterial({
            consoleOrigin: connectionConsoleOrigin(),
            modelsResponse,
            selectedModelIdentifier: selectedModel ? selectedModel.id : ""
        });
        if (selectedModel) {
            selectedModelId = selectedModel.id;
        }
        rememberOverviewLoadedModelListing(models.find((model) => model.id === loadedModelId) || null);
    } catch (fetchError) {
        // Status polling handles the unavailable display; stay quiet here.
    }
}

function selectAdvertisedModel(advertisedModels, preferredModelId) {
    return advertisedModels.find((model) => model.id === preferredModelId)
        || advertisedModels[0]
        || null;
}

async function pollAstroSsdPromptCacheStats() {
    try {
        const response = await fetch(ASTRO_SSD_PROMPT_CACHE_STATS_URL);
        if (!response.ok) { return; }
        const data = await response.json();
        renderOverviewAstroSsdPromptCache(data);
    } catch (fetchError) {
        // The SSD prompt cache tile stays at last-known values on transient fetch errors.
    }
}

function formatGigabytes(bytes) {
    // The user-facing gigabyte is the one Apple prints on the box: 2³⁰ bytes.
    return (bytes / 1073741824).toFixed(2) + " GB";
}

function readExpertPlacement(statusDocument) {
    if (typeof expertPlacementCopy !== "function") {
        return { stockSentence: "", replySentence: "" };
    }
    return expertPlacementCopy(statusDocument);
}

function wireConfigRevealControl() {
    document.getElementById("model-discovery-reveal-config").addEventListener("click", revealConfig);
}

// The failure is shown inside the discovery warning that holds the button, so
// it appears where the person clicked.
async function revealConfig() {
    const revealFeedback = document.getElementById("model-discovery-reveal-feedback");
    revealFeedback.textContent = "";
    try {
        const response = await fetch(CONFIG_REVEAL_URL, { method: "POST" });
        if (!response.ok) {
            revealFeedback.textContent = "Could not reveal the configuration file.";
        }
    } catch (fetchError) {
        revealFeedback.textContent = "Could not reveal the configuration file.";
    }
}
