// Unit tests for models-drawer.js and configuration-pages.js live telemetry
// patching, atomic DOM swaps, scroll preservation, and CSS scroll containment.

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const bundledSchema = JSON.parse(fs.readFileSync(
    path.join(__dirname, "../../../site/schemas/config/v1/astronomical-config.schema.json"), "utf8"));

const baseDocument = {
    $schema: "./astronomical-config.schema.json",
    schema_version: 1,
    runtime: { model_directories: [] },
};

function matchesSimpleSelector(candidateElement, selector) {
    if (selector.startsWith(".")) {
        return Boolean(candidateElement.classList && candidateElement.classList.contains(selector.slice(1)));
    }
    if (selector.startsWith("[") && selector.endsWith("]")) {
        const attributeName = selector.slice(1, -1);
        return Boolean(candidateElement.attributes && Object.hasOwn(candidateElement.attributes, attributeName));
    }
    return false;
}

function querySubtree(rootElement, selector, matches = []) {
    for (const childElement of rootElement.children || []) {
        if (matchesSimpleSelector(childElement, selector)) { matches.push(childElement); }
        querySubtree(childElement, selector, matches);
    }
    return matches;
}

function createQueryableElement(elementTag) {
    const classSet = new Set();
    const listenersByEvent = new Map();
    const fakeElement = {
        tagName: elementTag.toUpperCase(),
        children: [],
        parentNode: null,
        attributes: {},
        textContent: "",
        hidden: false,
        disabled: false,
        title: "",
        type: "",
        scrollTop: 0,
        scrollLeft: 0,
        get className() { return [...classSet].join(" "); },
        set className(classNameText) {
            classSet.clear();
            String(classNameText || "").split(/\s+/).filter(Boolean).forEach((token) => classSet.add(token));
        },
        classList: {
            add(...classTokens) { classTokens.forEach((token) => classSet.add(token)); },
            toggle(classToken, shouldInclude) {
                const isPresent = shouldInclude === undefined ? !classSet.has(classToken) : Boolean(shouldInclude);
                if (isPresent) { classSet.add(classToken); } else { classSet.delete(classToken); }
            },
            contains(classToken) { return classSet.has(classToken); },
        },
        setAttribute(attributeName, attributeValue) { fakeElement.attributes[attributeName] = String(attributeValue); },
        getAttribute(attributeName) {
            return Object.hasOwn(fakeElement.attributes, attributeName) ? fakeElement.attributes[attributeName] : null;
        },
        append(...childNodes) {
            for (const childNode of childNodes) {
                childNode.parentNode = fakeElement;
                fakeElement.children.push(childNode);
            }
        },
        insertBefore(newChild, referenceChild) {
            newChild.parentNode = fakeElement;
            const referenceIndex = fakeElement.children.indexOf(referenceChild);
            if (referenceIndex === -1) {
                fakeElement.children.push(newChild);
            } else {
                fakeElement.children.splice(referenceIndex, 0, newChild);
            }
            return newChild;
        },
        remove() {
            if (!fakeElement.parentNode) { return; }
            const childIndex = fakeElement.parentNode.children.indexOf(fakeElement);
            if (childIndex !== -1) { fakeElement.parentNode.children.splice(childIndex, 1); }
            fakeElement.parentNode = null;
        },
        replaceChildren(...childNodes) {
            for (const existingChild of fakeElement.children) { existingChild.parentNode = null; }
            fakeElement.children = [];
            fakeElement.append(...childNodes);
        },
        querySelector(selector) { return querySubtree(fakeElement, selector)[0] || null; },
        querySelectorAll(selector) { return querySubtree(fakeElement, selector); },
        addEventListener(eventName, eventHandler) {
            const eventHandlers = listenersByEvent.get(eventName) || [];
            eventHandlers.push(eventHandler);
            listenersByEvent.set(eventName, eventHandlers);
        },
    };
    return fakeElement;
}

function createModelsDrawerContext(savedDocument, discoveredModels) {
    const elementsById = new Map();
    const fakeDocument = {
        createElement: createQueryableElement,
        getElementById(elementId) {
            if (elementId === "configuration-memory-control-holder") { return null; }
            if (!elementsById.has(elementId)) { elementsById.set(elementId, createQueryableElement("div")); }
            return elementsById.get(elementId);
        },
        querySelectorAll() { return []; },
        addEventListener() {},
    };
    const drawerContext = vm.createContext({
        document: fakeDocument,
        setTimeout,
        clearTimeout,
        configurationMemoryControlElement: null,
        configurationMemoryStatusElement: null,
        renderConfigurationGroup: (group) => {
            const groupNode = createQueryableElement("section");
            groupNode.className = "configuration-section";
            groupNode.textContent = group.title;
            return groupNode;
        },
    });
    for (const scriptFile of ["configuration-model.js", "configuration-layout.js", "configuration.js", "models-drawer.js", "configuration-pages.js"]) {
        const scriptPath = path.join(__dirname, scriptFile);
        vm.runInContext(fs.readFileSync(scriptPath, "utf8"), drawerContext, { filename: scriptPath });
    }
    drawerContext.__init = { schema: bundledSchema, savedDocument, discoveredModels };
    vm.runInContext(`
        configurationEditorState.schema = __init.schema;
        configurationEditorState.savedDocument = __init.savedDocument;
        configurationEditorState.workingDocument = cloneConfigurationDocument(__init.savedDocument);
        configurationEditorState.discoveredModels = __init.discoveredModels;
        renderTuningPage();
    `, drawerContext);
    return { drawerContext, elementsById };
}

test("should_update_ane_vision_notes_in_place_without_replacing_tuning_dom", () => {
    const modelId = "Qwen4-35B-ANE";
    const { drawerContext, elementsById } = createModelsDrawerContext(
        baseDocument,
        [
            { id: modelId, servesChat: true },
            { id: "Beta-8bit", servesChat: true },
        ]
    );
    drawerContext.loadedModelId = modelId;
    drawerContext.loadedNeuralEngineVision = {
        layer_count: 27,
        gpu_memory_saved_bytes: 912_680_550,
        images_encoded_count: 56,
    };
    vm.runInContext("renderTuningPage();", drawerContext);

    const tuningList = elementsById.get("tuning-list");
    const tuningDetail = elementsById.get("tuning-detail");
    const originalNoteNode = tuningList.querySelector("[data-models-ane-note-for]");
    assert.ok(originalNoteNode, "initial render should draw the ANE vision note");
    assert.match(originalNoteNode.textContent, /56 images encoded/);

    let listReplaceCalls = 0;
    let detailReplaceCalls = 0;
    const origListReplace = tuningList.replaceChildren;
    const origDetailReplace = tuningDetail.replaceChildren;
    tuningList.replaceChildren = (...nodes) => { listReplaceCalls += 1; return origListReplace(...nodes); };
    tuningDetail.replaceChildren = (...nodes) => { detailReplaceCalls += 1; return origDetailReplace(...nodes); };

    drawerContext.loadedNeuralEngineVision = {
        layer_count: 27,
        gpu_memory_saved_bytes: 912_680_550,
        images_encoded_count: 57,
    };
    vm.runInContext("syncInstalledModelsLiveTelemetry();", drawerContext);

    assert.equal(listReplaceCalls, 0, "live ANE tick must never replace #tuning-list");
    assert.equal(detailReplaceCalls, 0, "live ANE tick must never replace #tuning-detail");
    assert.equal(tuningList.querySelector("[data-models-ane-note-for]"), originalNoteNode, "reuses the existing note node");
    assert.match(originalNoteNode.textContent, /57 images encoded/);

    // Boundary: clearing vision telemetry removes only the note without replacing the table;
    // vision telemetry re-appearing inserts a note right before the Finder button.
    drawerContext.loadedNeuralEngineVision = null;
    vm.runInContext("syncInstalledModelsLiveTelemetry();", drawerContext);
    assert.equal(listReplaceCalls, 0);
    assert.equal(tuningList.querySelector("[data-models-ane-note-for]"), null);

    drawerContext.loadedNeuralEngineVision = {
        layer_count: 27,
        gpu_memory_saved_bytes: 912_680_550,
        images_encoded_count: 1,
    };
    vm.runInContext("syncInstalledModelsLiveTelemetry();", drawerContext);
    assert.equal(listReplaceCalls, 0);
    const reinsertedNote = tuningList.querySelector("[data-models-ane-note-for]");
    assert.ok(reinsertedNote);
    assert.match(reinsertedNote.textContent, /1 image encoded/);
});

test("should_swap_tuning_dom_atomically_and_preserve_viewport_and_drawer_scroll_on_redraw", () => {
    const { drawerContext, elementsById } = createModelsDrawerContext(
        baseDocument,
        [
            { id: "Alpha-4bit", servesChat: true },
            { id: "Beta-8bit", servesChat: true },
        ]
    );
    const fakeWindow = {
        scrollX: 0,
        scrollY: 480,
        scrollCalls: [],
        scrollTo(options) {
            fakeWindow.scrollCalls.push(options);
            fakeWindow.scrollX = options.left;
            fakeWindow.scrollY = options.top;
        },
    };
    drawerContext.window = fakeWindow;

    const tuningList = elementsById.get("tuning-list");
    const tuningDetail = elementsById.get("tuning-detail");
    const kindChips = elementsById.get("models-kind-chips");
    const pageNotice = elementsById.get("models-page-notice");

    vm.runInContext('openModelsConfigurationDrawer("Beta-8bit");', drawerContext);
    const firstDrawerBody = tuningDetail.querySelector(".models-drawer-body");
    firstDrawerBody.scrollTop = 260;
    firstDrawerBody.scrollLeft = 12;

    const listChildCounts = [];
    const detailChildCounts = [];
    let chipsReplaceCalls = 0;
    let noticeReplaceCalls = 0;
    const origListReplace = tuningList.replaceChildren;
    const origDetailReplace = tuningDetail.replaceChildren;
    const origChipsReplace = kindChips.replaceChildren;
    const origNoticeReplace = pageNotice.replaceChildren;
    tuningList.replaceChildren = (...nodes) => {
        listChildCounts.push(nodes.length);
        // Simulate a browser clamping window.scrollY upward during DOM replacement.
        fakeWindow.scrollY = 0;
        return origListReplace(...nodes);
    };
    tuningDetail.replaceChildren = (...nodes) => {
        detailChildCounts.push(nodes.length);
        return origDetailReplace(...nodes);
    };
    kindChips.replaceChildren = (...nodes) => { chipsReplaceCalls += 1; return origChipsReplace(...nodes); };
    pageNotice.replaceChildren = (...nodes) => { noticeReplaceCalls += 1; return origNoticeReplace(...nodes); };

    // Redrawing the same model (e.g. toggling Advanced) must swap atomically and restore both scrolls.
    vm.runInContext("configurationEditorState.isAdvancedOpen = true; renderTuningPage();", drawerContext);
    assert.deepEqual(listChildCounts, [2], "tuning-list must never be emptied to 0 children before repopulating");
    assert.deepEqual(detailChildCounts, [2], "tuning-detail must swap header + body atomically");
    assert.equal(chipsReplaceCalls, 0, "unchanged kind chips must not be rebuilt");
    assert.equal(noticeReplaceCalls, 0, "unchanged page notice must not be rebuilt");
    assert.equal(fakeWindow.scrollY, 480, "viewport scroll must be restored after atomic redraw");
    const rebuiltDrawerBody = tuningDetail.querySelector(".models-drawer-body");
    assert.equal(rebuiltDrawerBody.scrollTop, 260, "drawer scrollTop must be preserved on same-model redraw");
    assert.equal(rebuiltDrawerBody.scrollLeft, 12);

    // Boundary: switching the drawer to a DIFFERENT model resets drawer scroll to 0 while keeping page scroll.
    vm.runInContext('openModelsConfigurationDrawer("Alpha-4bit");', drawerContext);
    assert.equal(fakeWindow.scrollY, 480, "opening another model keeps the left Models list scroll position");
    assert.equal(tuningDetail.querySelector(".models-drawer-body").scrollTop, 0, "new model drawer starts at top");
});

test("should_enforce_css_scroll_anchoring_and_modal_scroll_containment", () => {
    const configurationCss = fs.readFileSync(path.join(__dirname, "configuration.css"), "utf8");
    const downloadModelsCss = fs.readFileSync(path.join(__dirname, "download-models.css"), "utf8");

    assert.match(configurationCss, /\.models-drawer-backdrop\s*\{[^}]*overflow:\s*hidden;[^}]*overscroll-behavior:\s*contain;/);
    assert.match(configurationCss, /\.models-drawer\s*\{[^}]*overscroll-behavior:\s*contain;/);
    assert.match(configurationCss, /\.models-drawer-body\s*\{[^}]*scrollbar-gutter:\s*stable;[^}]*overscroll-behavior:\s*contain;/);
    assert.match(configurationCss, /dialog\.configuration-preview:modal\s*\{[^}]*overscroll-behavior:\s*contain;/);
    assert.match(configurationCss, /dialog\.configuration-preview::backdrop\s*\{[^}]*overflow:\s*hidden;[^}]*overscroll-behavior:\s*contain;/);
    assert.match(configurationCss, /\.models-page-summary\s*\{[^}]*overflow-anchor:\s*none;/);
    assert.match(configurationCss, /\.models-page-notice\s*\{[^}]*overflow-anchor:\s*none;/);
    assert.match(downloadModelsCss, /\.download-models-installed-ane-note\s*\{[^}]*overflow-anchor:\s*none;/);
    assert.match(downloadModelsCss, /\.download-models-banner\s*\{[^}]*overflow-anchor:\s*none;/);
    // Modern Web Guidance: never mutate root html/body overflow to lock modal background scrolling.
    assert.equal(/(?:^|\n)\s*(?:html|body)\b[^{]*\{[^}]*overflow:\s*hidden/.test(configurationCss), false);
});
