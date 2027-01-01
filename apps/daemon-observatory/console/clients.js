// Astronomical Observatory live local client monitor & activity history (#3319).
// Displays OS-verified peer process attribution strictly separate from
// self-reported HTTP User-Agent, one-click active request cancellation,
// temporary external-API pause switch, and a bounded metadata-only history table.
// Text is written through textContent only; never innerHTML.

const CLIENTS_ACTIVITY_URL = "/v1/clients/activity";
const CANCEL_ACTIVE_REQUEST_URL = "/v1/requests/active/cancel";
const EXTERNAL_API_CONTROL_URL = "/v1/control/external-api";

const CLIENT_TRANSPORT_LABELS = new Map([
    ["http_loopback", "HTTP loopback"],
    ["unix_ipc", "Unix socket (ipc.sock)"],
]);

const CLIENT_STATUS_LABELS = new Map([
    ["completed", "Completed"],
    ["cancelled", "Stopped"],
    ["rejected", "Paused"],
    ["failed", "Failed"],
]);

function clientTransportLabel(transport) {
    return CLIENT_TRANSPORT_LABELS.get(transport) || "Local";
}

function clientStatusLabel(status) {
    return CLIENT_STATUS_LABELS.get(status) || "Finished";
}

// Formats the OS-verified caller headline, preferring hosting macOS `.app`
// name beside the binary when they differ (e.g. `Cursor · node (PID 4821)`).
function verifiedClientHeadline(verifiedProcess) {
    if (!verifiedProcess) return "Unverified local process";
    const binaryName = verifiedProcess.executable_name || verifiedProcess.process_name || "process";
    const parentApp = verifiedProcess.parent_app_name;
    const baseName = parentApp && parentApp.toLowerCase() !== binaryName.toLowerCase()
        ? parentApp + " · " + binaryName
        : (parentApp || binaryName);
    return baseName + " (PID " + verifiedProcess.pid + ")";
}

function formatClientDuration(durationMilliseconds) {
    const safeMillis = Math.max(0, Number(durationMilliseconds) || 0);
    if (safeMillis < 1000) return Math.round(safeMillis) + " ms";
    return (safeMillis / 1000).toFixed(1) + " s";
}

function formatClientTimestamp(unixMilliseconds) {
    if (!(unixMilliseconds > 0)) return "—";
    const date = new Date(unixMilliseconds);
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function formatClientTokenSummary(entry) {
    const promptTokens = Number(entry?.prompt_tokens) || 0;
    const outputTokens = Number(entry?.output_tokens) || 0;
    const cacheSaved = Number(entry?.astro_ssd_prompt_cache_tokens_saved) || 0;
    if (promptTokens === 0 && outputTokens === 0 && cacheSaved === 0) return "—";
    const parts = [promptTokens.toLocaleString() + " in", outputTokens.toLocaleString() + " out"];
    if (cacheSaved > 0) parts.push(cacheSaved.toLocaleString() + " from SSD cache");
    return parts.join(" · ");
}

// Pure presentation for the compact caller line inside Observatory Home's
// "Now" band. Hidden when idle and external API is not paused.
function overviewCallerPresentation(statusDocument) {
    if (!statusDocument) return { visible: false, text: "", isPaused: false };
    const activeClient = statusDocument.active_client || null;
    const isPaused = statusDocument.external_api_paused === true;
    if (activeClient) {
        const caller = activeClient.verified_process
            ? verifiedClientHeadline(activeClient.verified_process)
            : "Local client (process exited before lookup)";
        const transport = clientTransportLabel(activeClient.transport);
        const endpoint = activeClient.endpoint ? " · " + activeClient.endpoint : "";
        return {
            visible: true,
            text: "Requested by " + caller + " via " + transport + endpoint,
            isPaused
        };
    }
    if (isPaused) {
        return {
            visible: true,
            text: "External API requests are paused. Astronomical Chat and Observatory stay available.",
            isPaused: true
        };
    }
    return { visible: false, text: "", isPaused: false };
}

// Pure presentation for the Clients page active-request card.
function activeClientCardPresentation(activityDocument) {
    const activeRequest = Array.isArray(activityDocument?.active_requests)
        ? activityDocument.active_requests[0] || null
        : null;
    if (!activeRequest) {
        return { isActive: false };
    }
    const verified = activeRequest.verified_process || null;
    return {
        isActive: true,
        headline: verified
            ? verifiedClientHeadline(verified)
            : "Process exited before OS lookup",
        verificationBadge: verified ? "OS-verified" : "Unverified",
        isVerified: Boolean(verified),
        processDetail: verified
            ? [
                verified.process_name,
                verified.executable_path || verified.executable_name,
                "PID " + verified.pid,
                verified.parent_app_name ? "App: " + verified.parent_app_name : null
            ].filter(Boolean).join(" · ")
            : "Short-lived socket closed before process lookup completed",
        userAgent: activeRequest.user_agent || "(not sent)",
        transportAndEndpoint: clientTransportLabel(activeRequest.transport) + " · " + (activeRequest.endpoint || "—"),
        modelId: activeRequest.model_id || "—",
        elapsedAndProgress: formatClientDuration(activeRequest.elapsed_ms)
            + " · " + formatClientTokenSummary(activeRequest),
        ssdPromptCacheText: (Number(activeRequest.astro_ssd_prompt_cache_tokens_saved) || 0) > 0
            ? Number(activeRequest.astro_ssd_prompt_cache_tokens_saved).toLocaleString() + " tokens reused"
            : "No SSD prompt cache reuse yet"
    };
}

// Pure row models for the bounded metadata-only recent history table.
function recentClientHistoryRows(activityDocument) {
    const records = Array.isArray(activityDocument?.recent_requests)
        ? activityDocument.recent_requests
        : [];
    return records.map((record) => {
        const verified = record.verified_process || null;
        return {
            timeText: formatClientTimestamp(record.completed_at_unix_ms || record.started_at_unix_ms),
            clientText: verified ? verifiedClientHeadline(verified) : "Unverified local process",
            userAgentText: record.user_agent || "—",
            endpointText: clientTransportLabel(record.transport) + " · " + (record.endpoint || "—"),
            modelText: record.model_id || "—",
            tokensText: formatClientTokenSummary(record),
            durationText: formatClientDuration(record.duration_ms),
            statusKey: record.status || "completed",
            statusText: clientStatusLabel(record.status)
        };
    });
}

function renderOverviewClientLine(statusDocument) {
    const row = document.getElementById("overview-now-client-row");
    const textElement = document.getElementById("overview-now-client");
    if (!row || !textElement) return;
    const presentation = overviewCallerPresentation(statusDocument);
    if (row.hidden !== !presentation.visible) {
        row.hidden = !presentation.visible;
    }
    const nextPaused = presentation.isPaused ? "true" : "false";
    if (row.dataset.paused !== nextPaused) {
        row.dataset.paused = nextPaused;
    }
    if (textElement.textContent !== presentation.text) {
        textElement.textContent = presentation.text;
    }
}

const renderedClientHistorySignatures = new WeakMap();

function setClientText(elementId, nextText) {
    const element = document.getElementById(elementId);
    if (element && element.textContent !== nextText) {
        element.textContent = nextText;
    }
}

function renderClientsActivity(activityDocument) {
    const isPaused = activityDocument?.external_api_paused === true;
    const pauseCheckbox = document.getElementById("clients-pause-external-api");
    if (pauseCheckbox && pauseCheckbox.checked !== isPaused) {
        pauseCheckbox.checked = isPaused;
    }
    setClientText(
        "clients-pause-note",
        isPaused
            ? "Paused: external loopback API calls return 503 while Astronomical Chat and Observatory remain available."
            : "External local tools can send requests to this Mac."
    );
    renderActiveClientCard(activityDocument);
    renderRecentClientHistoryTable(activityDocument);
}

function renderActiveClientCard(activityDocument) {
    const emptyNotice = document.getElementById("clients-active-empty");
    const detailPanel = document.getElementById("clients-active-details");
    const stopButton = document.getElementById("clients-stop-active-request");
    if (!emptyNotice || !detailPanel) return;
    const presentation = activeClientCardPresentation(activityDocument);
    if (emptyNotice.hidden !== presentation.isActive) {
        emptyNotice.hidden = presentation.isActive;
    }
    if (detailPanel.hidden !== !presentation.isActive) {
        detailPanel.hidden = !presentation.isActive;
    }
    if (stopButton && stopButton.disabled !== !presentation.isActive) {
        stopButton.disabled = !presentation.isActive;
    }
    if (!presentation.isActive) return;

    setClientText("clients-active-headline", presentation.headline);
    const badge = document.getElementById("clients-active-badge");
    if (badge) {
        if (badge.textContent !== presentation.verificationBadge) {
            badge.textContent = presentation.verificationBadge;
        }
        const nextVerified = presentation.isVerified ? "true" : "false";
        if (badge.dataset.verified !== nextVerified) {
            badge.dataset.verified = nextVerified;
        }
    }
    setClientText("clients-active-process", presentation.processDetail);
    setClientText("clients-active-user-agent", presentation.userAgent);
    setClientText("clients-active-transport", presentation.transportAndEndpoint);
    setClientText("clients-active-model", presentation.modelId);
    setClientText("clients-active-progress", presentation.elapsedAndProgress);
    setClientText("clients-active-ssd-cache", presentation.ssdPromptCacheText);
}

function renderRecentClientHistoryTable(activityDocument) {
    const tbody = document.getElementById("clients-history-body");
    const emptyState = document.getElementById("clients-history-empty");
    const tableWrapper = document.getElementById("clients-history-wrapper");
    if (!tbody || !emptyState || !tableWrapper) return;
    const rows = recentClientHistoryRows(activityDocument);
    const hasRows = rows.length > 0;
    // Skip rebuilding `<tbody>` when the rows did not change so 1-second
    // polling never detaches the browser's scroll anchor or resets inner scroll.
    const nextSignature = JSON.stringify(rows);
    if (renderedClientHistorySignatures.get(tbody) === nextSignature
        && emptyState.hidden === hasRows
        && tableWrapper.hidden === !hasRows) {
        return;
    }
    const previousScrollTop = tableWrapper.scrollTop;
    const previousScrollLeft = tableWrapper.scrollLeft;
    renderedClientHistorySignatures.set(tbody, nextSignature);
    if (emptyState.hidden !== hasRows) { emptyState.hidden = hasRows; }
    if (tableWrapper.hidden !== !hasRows) { tableWrapper.hidden = !hasRows; }
    const rowElements = rows.map(createHistoryRowElement);
    tbody.replaceChildren(...rowElements);
    if (typeof previousScrollTop === "number") { tableWrapper.scrollTop = previousScrollTop; }
    if (typeof previousScrollLeft === "number") { tableWrapper.scrollLeft = previousScrollLeft; }
}

function createHistoryRowElement(rowModel) {
    const tr = document.createElement("tr");
    const clientHeader = document.createElement("th");
    clientHeader.scope = "row";
    clientHeader.textContent = rowModel.clientText;
    tr.appendChild(clientHeader);
    const cells = [
        rowModel.timeText,
        rowModel.userAgentText,
        rowModel.endpointText,
        rowModel.modelText,
        rowModel.tokensText,
        rowModel.durationText,
    ];
    for (const cellText of cells) {
        const td = document.createElement("td");
        td.textContent = cellText;
        tr.appendChild(td);
    }
    const statusCell = document.createElement("td");
    const statusChip = document.createElement("span");
    statusChip.className = "clients-status-chip";
    statusChip.dataset.status = rowModel.statusKey;
    statusChip.textContent = rowModel.statusText;
    statusCell.appendChild(statusChip);
    tr.appendChild(statusCell);
    return tr;
}

async function pollClientsActivity() {
    try {
        const response = await fetch(CLIENTS_ACTIVITY_URL);
        if (!response.ok) return;
        const activityDocument = await response.json();
        renderClientsActivity(activityDocument);
    } catch (_fetchError) {
        // Status polling owns offline presentation; stay quiet here.
    }
}

async function stopActiveClientRequest() {
    const feedback = document.getElementById("clients-control-feedback");
    if (feedback) feedback.textContent = "Stopping current request…";
    try {
        const response = await fetch(CANCEL_ACTIVE_REQUEST_URL, { method: "POST" });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) {
            if (feedback) feedback.textContent = payload.message || "Could not stop the active request.";
            return;
        }
        if (feedback) {
            feedback.textContent = payload.cancelled
                ? "Active request stopped."
                : "No active request was running.";
        }
        void pollClientsActivity();
    } catch (_error) {
        if (feedback) feedback.textContent = "Could not reach the local server to stop the request.";
    }
}

async function toggleExternalApiPause(shouldPause) {
    const feedback = document.getElementById("clients-control-feedback");
    try {
        const response = await fetch(EXTERNAL_API_CONTROL_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ paused: Boolean(shouldPause) })
        });
        if (!response.ok) {
            if (feedback) feedback.textContent = "Could not update external API pause setting.";
            return;
        }
        const payload = await response.json();
        if (feedback) {
            feedback.textContent = payload.external_api_paused
                ? "External API requests paused."
                : "External API requests resumed.";
        }
        void pollClientsActivity();
        if (typeof pollStatus === "function") void pollStatus();
    } catch (_error) {
        if (feedback) feedback.textContent = "Could not reach the local server.";
    }
}

function wireClientsMonitor() {
    const stopButton = document.getElementById("clients-stop-active-request");
    if (stopButton) {
        stopButton.addEventListener("click", () => { void stopActiveClientRequest(); });
    }
    const pauseCheckbox = document.getElementById("clients-pause-external-api");
    if (pauseCheckbox) {
        pauseCheckbox.addEventListener("change", (event) => {
            void toggleExternalApiPause(event.target.checked);
        });
    }
    void pollClientsActivity();
}
