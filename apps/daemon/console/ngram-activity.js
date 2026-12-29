// Live operation progress dock, busy-button coordination, and JSON/NDJSON
// streaming transport for Astronomical N-Gram Studio.

const studioActivity = {
    isRunning: false,
    startedAtMs: 0,
    timerId: null,
    tracker: null,
    logEntries: []
};

function setStudioBusyControls(isBusy) {
    for (const buttonId of [
        "ngram-create-model-button",
        "ngram-insert-button",
        "ngram-run-sql-button",
        "ngram-refine-button",
        "ngram-facts-refine-button",
        "ngram-ask-button",
        "ngram-probe-button",
        "ngram-ablate-button"
    ]) {
        const button = document.getElementById(buttonId);
        if (!button) continue;
        const requiresCustom = ["ngram-insert-button", "ngram-refine-button", "ngram-facts-refine-button"]
            .includes(buttonId);
        button.disabled = isBusy || (requiresCustom && !activeNgramModelIsCustom);
    }
}

function renderActivityLogEntries() {
    const details = document.getElementById("ngram-activity-log-details");
    const summary = document.getElementById("ngram-activity-log-summary");
    const list = document.getElementById("ngram-activity-log");
    if (!details || !summary || !list) return;
    if (studioActivity.logEntries.length === 0) {
        details.hidden = true;
        list.replaceChildren();
        return;
    }
    details.hidden = false;
    summary.textContent = "Live activity log (" + studioActivity.logEntries.length + " update"
        + (studioActivity.logEntries.length === 1 ? "" : "s") + ")";
    const items = studioActivity.logEntries.map((entryText) => {
        const li = document.createElement("li");
        li.textContent = entryText;
        return li;
    });
    list.replaceChildren(...items);
    list.scrollTop = list.scrollHeight;
}

function startStudioActivity(titleText, initialDetail, operationMode) {
    stopStudioActivityTimer();
    studioActivity.isRunning = true;
    studioActivity.startedAtMs = Date.now();
    studioActivity.tracker = createNgramActivityTracker(operationMode || "default");
    studioActivity.logEntries = [formatElapsedSeconds(0) + "  " + initialDetail];
    setStudioBusyControls(true);

    const dock = document.getElementById("ngram-activity-dock");
    const pill = document.getElementById("ngram-activity-pill");
    const title = document.getElementById("ngram-activity-title");
    const detail = document.getElementById("ngram-feedback");
    const progress = document.getElementById("ngram-activity-progress");
    const pctEl = document.getElementById("ngram-activity-percent");
    const etaEl = document.getElementById("ngram-activity-eta");
    const elapsedEl = document.getElementById("ngram-activity-elapsed");
    const dismissBtn = document.getElementById("ngram-banner-dismiss");
    if (!dock) return;

    dock.hidden = false;
    delete dock.dataset.tone;
    if (pill) { pill.textContent = "Running"; pill.dataset.tone = "active"; }
    if (title) title.textContent = titleText;
    if (detail) {
        detail.setAttribute("role", "status");
        detail.textContent = initialDetail;
    }
    if (progress) progress.removeAttribute("value");
    if (pctEl) { pctEl.hidden = true; pctEl.textContent = ""; }
    if (etaEl) { etaEl.hidden = true; etaEl.textContent = ""; }
    if (elapsedEl) elapsedEl.textContent = "0:00";
    if (dismissBtn) dismissBtn.hidden = true;
    renderActivityLogEntries();

    studioActivity.timerId = setInterval(() => {
        const elapsedSecs = (Date.now() - studioActivity.startedAtMs) / 1000;
        if (elapsedEl) elapsedEl.textContent = formatElapsedSeconds(elapsedSecs);
    }, 1000);
}

function updateStudioActivityProgress(rawMessage) {
    const elapsedSecs = (Date.now() - studioActivity.startedAtMs) / 1000;
    const tracker = studioActivity.tracker || createNgramActivityTracker("default");
    const update = advanceNgramActivityTracker(tracker, rawMessage, elapsedSecs);
    const pill = document.getElementById("ngram-activity-pill");
    const detail = document.getElementById("ngram-feedback");
    const progress = document.getElementById("ngram-activity-progress");
    const pctEl = document.getElementById("ngram-activity-percent");
    const etaEl = document.getElementById("ngram-activity-eta");

    if (pill && update.stageBadge) {
        pill.textContent = update.stageBadge;
        pill.dataset.tone = "active";
    }
    if (detail && update.detailText) detail.textContent = update.detailText;
    if (progress && update.percent !== null) {
        progress.value = update.percent;
    }
    if (pctEl && update.percent !== null) {
        pctEl.textContent = update.percent + "%";
        pctEl.hidden = false;
    }
    if (etaEl && update.etaText) {
        etaEl.textContent = update.etaText;
        etaEl.hidden = false;
    }
    if (update.rawLogLine) {
        studioActivity.logEntries.push(formatElapsedSeconds(elapsedSecs) + "  " + update.rawLogLine);
        if (studioActivity.logEntries.length > 80) {
            studioActivity.logEntries.shift();
        }
        renderActivityLogEntries();
    }
}

function finishStudioActivity(titleText, detailText, outcomeToneOrIsError) {
    stopStudioActivityTimer();
    const elapsedSecs = studioActivity.startedAtMs > 0
        ? (Date.now() - studioActivity.startedAtMs) / 1000
        : 0;
    studioActivity.isRunning = false;
    studioActivity.tracker = null;
    setStudioBusyControls(false);

    const tone = outcomeToneOrIsError === true
        ? "danger"
        : (outcomeToneOrIsError === false || !outcomeToneOrIsError ? "ok" : outcomeToneOrIsError);
    const isError = tone === "danger";
    const isWarn = tone === "warn";

    const dock = document.getElementById("ngram-activity-dock");
    const pill = document.getElementById("ngram-activity-pill");
    const title = document.getElementById("ngram-activity-title");
    const detail = document.getElementById("ngram-feedback");
    const progress = document.getElementById("ngram-activity-progress");
    const pctEl = document.getElementById("ngram-activity-percent");
    const etaEl = document.getElementById("ngram-activity-eta");
    const elapsedEl = document.getElementById("ngram-activity-elapsed");
    const dismissBtn = document.getElementById("ngram-banner-dismiss");
    if (!dock) return;

    dock.hidden = false;
    dock.dataset.tone = tone;
    if (pill) {
        pill.textContent = isError ? "Error" : (isWarn ? "Needs Polish" : "Done");
        pill.dataset.tone = tone;
    }
    if (title) title.textContent = titleText;
    if (detail) {
        detail.setAttribute("role", isError ? "alert" : "status");
        detail.textContent = detailText;
    }
    if (progress) progress.value = isWarn ? 90 : 100;
    if (pctEl) {
        pctEl.textContent = isError ? "Failed" : (isWarn ? "Needs polish" : "100%");
        pctEl.hidden = false;
    }
    if (etaEl) etaEl.hidden = true;
    if (elapsedEl) elapsedEl.textContent = formatElapsedSeconds(elapsedSecs);
    if (dismissBtn) dismissBtn.hidden = false;
    if (detailText) {
        studioActivity.logEntries.push(
            formatElapsedSeconds(elapsedSecs) + "  " + (isError ? "ERROR: " : "") + detailText
        );
        renderActivityLogEntries();
    }
}

function dismissStudioActivity() {
    if (studioActivity.isRunning) return;
    const dock = document.getElementById("ngram-activity-dock");
    if (dock) dock.hidden = true;
}

function stopStudioActivityTimer() {
    if (studioActivity.timerId !== null) {
        clearInterval(studioActivity.timerId);
        studioActivity.timerId = null;
    }
}

async function fetchNgramJson(urlPath, requestOptions) {
    const response = await fetch(urlPath, requestOptions);
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
        throw new Error(payload.error || payload.message || ("HTTP " + response.status));
    }
    return payload;
}

async function fetchNgramStream(urlPath, bodyObject, onProgressLine) {
    let response;
    try {
        response = await fetch(urlPath, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...bodyObject, stream: true })
        });
    } catch {
        throw new Error("Could not reach the local Astronomical daemon (connection lost or restarting).");
    }
    const contentType = response.headers.get("content-type") || "";
    if (!response.ok || !contentType.includes("application/x-ndjson") || !response.body) {
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) {
            throw new Error(payload.error || payload.message || ("HTTP " + response.status));
        }
        return payload;
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pendingChunk = "";
    let finalResult = null;
    let streamError = null;
    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        pendingChunk += decoder.decode(value, { stream: true });
        const lines = pendingChunk.split("\n");
        pendingChunk = lines.pop() || "";
        for (const rawLine of lines) {
            const trimmed = rawLine.trim();
            if (!trimmed) continue;
            const frame = JSON.parse(trimmed);
            if (frame.type === "progress") {
                onProgressLine(frame.message || "");
            } else if (frame.type === "error") {
                streamError = frame.error || ("Operation failed (HTTP " + (frame.status || 500) + ")");
            } else if (frame.type === "result") {
                finalResult = frame.data;
            }
        }
    }
    const trailing = pendingChunk.trim();
    if (trailing) {
        const frame = JSON.parse(trailing);
        if (frame.type === "error") {
            streamError = frame.error || "Operation failed.";
        } else if (frame.type === "result") {
            finalResult = frame.data;
        }
    }
    if (streamError) {
        throw new Error(streamError);
    }
    if (finalResult === null) {
        throw new Error("The daemon closed the stream before returning a final result.");
    }
    return finalResult;
}
