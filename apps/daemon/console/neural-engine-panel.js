// Owns DOM rendering for Observatory Home and Under the Hood Apple Neural
// Engine panels, consuming pure presentation builders from
// neural-engine-panel-model.js. Renderers use textContent and createElement only.

function setNeuralEngineText(elementId, nextText) {
    const element = document.getElementById(elementId);
    if (element && element.textContent !== nextText) {
        element.textContent = nextText;
    }
}

function renderNeuralEngineTile(tileName, label, tile) {
    if (label) { setNeuralEngineText(`neural-engine-${tileName}-label`, label); }
    setNeuralEngineText(`neural-engine-${tileName}`, tile.value);
    setNeuralEngineText(`neural-engine-${tileName}-detail`, tile.detail);
}

function renderNeuralEngineTriSilicon(triSilicon) {
    const strip = document.getElementById("neural-engine-tri-silicon");
    if (!strip) { return; }
    if (strip.hidden !== !triSilicon) { strip.hidden = !triSilicon; }
    if (!triSilicon) { return; }
    for (const key of ["ane", "gpu", "ssd"]) {
        setNeuralEngineText(`neural-engine-card-${key}-primary`, triSilicon[key].primary);
        setNeuralEngineText(`neural-engine-card-${key}-detail`, triSilicon[key].detail);
    }
}

const renderedNeuralEngineBucketSignatures = new WeakMap();

function renderNeuralEngineOverviewBuckets(buckets) {
    const row = document.getElementById("neural-engine-overview-buckets");
    const list = document.getElementById("neural-engine-overview-bucket-list");
    if (!row || !list) { return; }
    const hasBuckets = Array.isArray(buckets) && buckets.length > 0;
    if (row.hidden !== !hasBuckets) { row.hidden = !hasBuckets; }
    if (!hasBuckets) { return; }
    const nextSignature = JSON.stringify(buckets);
    if (renderedNeuralEngineBucketSignatures.get(list) === nextSignature) { return; }
    renderedNeuralEngineBucketSignatures.set(list, nextSignature);
    const pills = buckets.map((bucket) => {
        const pill = document.createElement("span");
        pill.className = "neural-engine-bucket-pill";
        pill.dataset.bucketState = bucket.state;
        pill.textContent = `${bucket.patchLabel}p · ${bucket.stateLabel}`;
        return pill;
    });
    list.replaceChildren(...pills);
}

let lastNeuralEngineModelId = null;
let isSavingNeuralEngineThermalMode = false;

function enhanceSwitchInputIfUnsupported(toggleInput) {
    if (!toggleInput || typeof HTMLInputElement === "undefined") { return; }
    if (!("switch" in HTMLInputElement.prototype)) {
        toggleInput.setAttribute("role", "switch");
        toggleInput.classList.add("is-switch-fallback");
    }
}

function setThermalToggleFeedback(message, isError) {
    for (const feedbackId of ["neural-engine-thermal-feedback", "uth-ane-thermal-feedback"]) {
        const element = document.getElementById(feedbackId);
        if (!element) { continue; }
        element.textContent = message;
        if (isError) { element.dataset.tone = "error"; } else { delete element.dataset.tone; }
    }
}

const NEURAL_ENGINE_PREFILL_MODE_VALUES = ["off", "thermal_offload", "concurrent_overlap"];

function setThermalTogglesDisabled(isDisabled) {
    for (const toggleId of ["neural-engine-thermal-toggle", "uth-ane-thermal-toggle"]) {
        const toggleInput = document.getElementById(toggleId);
        if (toggleInput) { toggleInput.disabled = isDisabled; }
    }
    for (const prefix of ["neural-engine", "uth-ane"]) {
        for (const modeValue of NEURAL_ENGINE_PREFILL_MODE_VALUES) {
            const radioInput = document.getElementById(`${prefix}-mode-${modeValue}`);
            if (radioInput) { radioInput.disabled = isDisabled; }
        }
    }
}

async function handleNeuralEnginePrefillModeChange(nextMode) {
    if (isSavingNeuralEngineThermalMode) { return; }
    isSavingNeuralEngineThermalMode = true;
    setThermalTogglesDisabled(true);
    setThermalToggleFeedback("Saving…", false);
    const payload = { neural_engine_prefill_mode: nextMode };
    if (lastNeuralEngineModelId) { payload.model_id = lastNeuralEngineModelId; }
    try {
        const response = await fetch("/v1/config/neural-engine-prefill", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        if (!response.ok) {
            const errorText = (await response.text()).trim();
            setThermalToggleFeedback(errorText || "Could not save setting.", true);
        } else {
            const outcome = await response.json().catch(() => ({}));
            let savedLabel = "ANE prefill off.";
            if (nextMode === "concurrent_overlap") { savedLabel = "Concurrent overlap on."; }
            else if (nextMode === "thermal_offload") { savedLabel = "Thermal offload on."; }
            const note = outcome.reload_http_status === 409
                ? "Saved — applies once the current request finishes."
                : savedLabel;
            setThermalToggleFeedback(note, false);
        }
    } catch {
        setThermalToggleFeedback("Could not reach the local server.", true);
    } finally {
        isSavingNeuralEngineThermalMode = false;
        setThermalTogglesDisabled(false);
        if (typeof pollStatus === "function") { void pollStatus(); }
    }
}

function renderThermalOffloadControl(prefix, control) {
    const container = document.getElementById(`${prefix}-thermal-control`);
    const toggleInput = document.getElementById(`${prefix}-thermal-toggle`);
    const switchLabel = document.getElementById(`${prefix}-switch-label`);
    const modeGroup = document.getElementById(`${prefix}-mode-group`);
    if (!container || !toggleInput) { return; }
    if (container.hidden !== !control) { container.hidden = !control; }
    if (!control) { return; }
    const showThreeWay = Boolean(control.supportsConcurrentOverlap && modeGroup);
    if (switchLabel && switchLabel.hidden !== showThreeWay) { switchLabel.hidden = showThreeWay; }
    if (modeGroup && modeGroup.hidden !== !showThreeWay) { modeGroup.hidden = !showThreeWay; }
    if (!toggleInput.dataset.wiredThermalToggle && typeof toggleInput.addEventListener === "function") {
        toggleInput.dataset.wiredThermalToggle = "true";
        enhanceSwitchInputIfUnsupported(toggleInput);
        toggleInput.addEventListener("change", () => {
            void handleNeuralEnginePrefillModeChange(toggleInput.checked ? "thermal_offload" : "off");
        });
    }
    if (modeGroup) {
        for (const modeValue of NEURAL_ENGINE_PREFILL_MODE_VALUES) {
            const radioInput = document.getElementById(`${prefix}-mode-${modeValue}`);
            if (!radioInput) { continue; }
            if (!radioInput.dataset.wiredModeRadio && typeof radioInput.addEventListener === "function") {
                radioInput.dataset.wiredModeRadio = "true";
                radioInput.addEventListener("change", () => {
                    if (radioInput.checked) { void handleNeuralEnginePrefillModeChange(modeValue); }
                });
            }
            const shouldBeChecked = control.selectedMode === modeValue;
            if (!isSavingNeuralEngineThermalMode && radioInput.checked !== shouldBeChecked) {
                radioInput.checked = shouldBeChecked;
            }
        }
    }
    setNeuralEngineText(`${prefix}-thermal-title`, control.title);
    setNeuralEngineText(`${prefix}-thermal-detail`, control.detail);
    const nextChecked = Boolean(control.isEnabled);
    if (!isSavingNeuralEngineThermalMode && toggleInput.checked !== nextChecked) {
        toggleInput.checked = nextChecked;
    }
}

function renderNeuralEnginePanel(statusDocument) {
    lastNeuralEngineModelId = statusDocument?.ready_model_id || null;
    const panel = document.getElementById("neural-engine-panel");
    if (!panel) { return; }
    const content = neuralEnginePanelContent(statusDocument);
    if (panel.hidden !== !content.isVisible) { panel.hidden = !content.isVisible; }
    if (!content.isVisible) { return; }
    const nextLive = content.isLive ? "true" : "false";
    if (panel.dataset.live !== nextLive) { panel.dataset.live = nextLive; }
    const pill = document.getElementById("neural-engine-status-pill");
    if (pill) {
        if (pill.hidden !== !content.statusBadge) { pill.hidden = !content.statusBadge; }
        if (pill.dataset.live !== nextLive) { pill.dataset.live = nextLive; }
        const nextBadge = content.statusBadge || "";
        if (pill.textContent !== nextBadge) { pill.textContent = nextBadge; }
    }
    if (content.scopeText) { setNeuralEngineText("neural-engine-scope", content.scopeText); }
    renderNeuralEngineTriSilicon(content.triSilicon);
    const tilesElement = document.getElementById("neural-engine-tiles");
    if (tilesElement && tilesElement.hidden !== !content.tiles) { tilesElement.hidden = !content.tiles; }
    setNeuralEngineText("neural-engine-note", content.note);
    if (content.tiles) {
        const labels = content.tileLabels || {};
        renderNeuralEngineTile("speed", labels.speed, content.tiles.speed);
        renderNeuralEngineTile("work", labels.work, content.tiles.work);
        renderNeuralEngineTile("saved", labels.saved, content.tiles.saved);
    }
    renderNeuralEngineOverviewBuckets(content.buckets);
    renderThermalOffloadControl("neural-engine", content.thermalOffloadControl || null);
}

const renderedUthAneLayerSignatures = new WeakMap();

function renderUnderTheHoodAneLayers(content) {
    const section = document.getElementById("uth-ane-layer-section");
    const strip = document.getElementById("uth-ane-layer-strip");
    if (!section || !strip) { return; }
    const layerCount = Math.min(Math.max(content.layerCount || 0, 0), 64);
    if (section.hidden !== (layerCount === 0)) { section.hidden = layerCount === 0; }
    if (layerCount === 0) { return; }
    setNeuralEngineText("uth-ane-layer-heading", content.layerHeading);
    const nextSignature = `${layerCount}:${Boolean(content.showsMergerChip)}`;
    if (renderedUthAneLayerSignatures.get(strip) === nextSignature) {
        return;
    }
    renderedUthAneLayerSignatures.set(strip, nextSignature);
    const children = [];
    for (let layerIndex = 0; layerIndex < layerCount; layerIndex += 1) {
        const bar = document.createElement("span");
        bar.className = "uth-ane-layer-bar";
        bar.style.setProperty("--layer-index", String(layerIndex));
        bar.title = `Neural Engine block ${layerIndex}`;
        children.push(bar);
    }
    if (content.showsMergerChip) {
        const merger = document.createElement("span");
        merger.className = "uth-ane-merger-chip";
        merger.textContent = "2×2 Merger";
        children.push(merger);
    }
    strip.replaceChildren(...children);
}

function renderUnderTheHoodAneBuckets(content) {
    const section = document.getElementById("uth-ane-bucket-section");
    const grid = document.getElementById("uth-ane-bucket-grid");
    if (!section || !grid) { return; }
    const hasBuckets = Array.isArray(content.buckets) && content.buckets.length > 0;
    if (section.hidden !== !hasBuckets) { section.hidden = !hasBuckets; }
    if (!hasBuckets) { return; }
    setNeuralEngineText("uth-ane-bucket-caption", content.bucketCaption);
    const nextSignature = JSON.stringify(content.buckets);
    if (renderedNeuralEngineBucketSignatures.get(grid) === nextSignature) { return; }
    renderedNeuralEngineBucketSignatures.set(grid, nextSignature);
    const cards = content.buckets.map((bucket) => {
        const card = document.createElement("div");
        card.className = "uth-ane-bucket-card";
        card.dataset.bucketState = bucket.state;
        const top = document.createElement("div");
        top.className = "uth-ane-bucket-top";
        const patches = document.createElement("span");
        patches.className = "uth-ane-bucket-patches";
        patches.textContent = `${bucket.patchLabel}p`;
        const stateBadge = document.createElement("span");
        stateBadge.className = "uth-ane-bucket-state";
        stateBadge.textContent = bucket.stateLabel;
        top.replaceChildren(patches, stateBadge);
        const meta = document.createElement("span");
        meta.className = "uth-ane-bucket-meta";
        meta.textContent = `${bucket.visualTokensLabel} · ${bucket.resolutionLabel}`;
        card.replaceChildren(top, meta);
        return card;
    });
    grid.replaceChildren(...cards);
}

function renderUnderTheHoodNeuralEngine(statusDocument) {
    const panel = document.getElementById("under-the-hood-ane-panel");
    if (!panel) { return; }
    const content = underTheHoodNeuralEngineContent(statusDocument);
    if (panel.hidden !== !content.isVisible) { panel.hidden = !content.isVisible; }
    if (!content.isVisible) { return; }
    const nextLive = content.isLive ? "true" : "false";
    const nextEncoded = content.hasEncoded ? "true" : "false";
    if (panel.dataset.live !== nextLive) { panel.dataset.live = nextLive; }
    if (panel.dataset.hasEncoded !== nextEncoded) { panel.dataset.hasEncoded = nextEncoded; }
    const pill = document.getElementById("uth-ane-status-pill");
    if (pill) {
        if (pill.dataset.live !== nextLive) { pill.dataset.live = nextLive; }
        if (pill.textContent !== content.statusBadge) { pill.textContent = content.statusBadge; }
    }
    setNeuralEngineText("uth-ane-summary", content.summary);
    renderUnderTheHoodAneLayers(content);
    renderUnderTheHoodAneBuckets(content);
    (content.facts || []).forEach((fact, factIndex) => {
        setNeuralEngineText(`uth-ane-fact-label-${factIndex}`, fact.label);
        setNeuralEngineText(`uth-ane-fact-value-${factIndex}`, fact.value);
        setNeuralEngineText(`uth-ane-fact-detail-${factIndex}`, fact.detail);
    });
    if (content.flow) {
        for (const key of ["ane", "gpu", "ssd"]) {
            setNeuralEngineText(`uth-ane-flow-${key}-role`, content.flow[key].role);
            setNeuralEngineText(`uth-ane-flow-${key}-detail`, content.flow[key].detail);
        }
    }
    renderThermalOffloadControl("uth-ane", content.thermalOffloadControl || null);
}
