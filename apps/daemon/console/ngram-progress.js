// Pure stage-weighted progress tracker, overall ETA smoother, and verification
// reply formatter for N-Gram Studio's long-running compile, refine, and inspect flows.
// Keeps the progress bar monotonic across sub-stages and translates raw compiler
// telemetry into plain-language stage titles while preserving raw lines for the log.

const ETA_SMOOTHING_ALPHA = 0.35;
const COMPILE_STAGE_ANCHOR_PERCENT = 18;
const MAX_IN_FLIGHT_PERCENT = 99;

function formatElapsedSeconds(totalSeconds) {
    const safeSeconds = Math.max(0, Math.floor(Number(totalSeconds) || 0));
    const minutes = Math.floor(safeSeconds / 60);
    const seconds = safeSeconds % 60;
    return minutes + ":" + String(seconds).padStart(2, "0");
}

function formatEtaDuration(remainingSeconds, prefixLabel) {
    const numeric = Number(remainingSeconds);
    if (!Number.isFinite(numeric) || numeric <= 0) {
        return "";
    }
    const rounded = Math.max(1, Math.round(numeric));
    const minutes = Math.floor(rounded / 60);
    const seconds = rounded % 60;
    const durationText = minutes > 0
        ? (minutes + "m " + String(seconds).padStart(2, "0") + "s")
        : (seconds + "s");
    return prefixLabel ? (prefixLabel + " ~" + durationText) : ("~" + durationText + " left");
}

function parseRawProgressMetrics(rawLine) {
    const text = String(rawLine ?? "").trim();
    if (!text) {
        return {
            text: "",
            rawPercent: null,
            stepCurrent: null,
            stepTotal: null,
            rawEtaSeconds: null,
            meanProbPct: null,
            worstTokPct: null
        };
    }
    let rawPercent = null;
    const pctMatch = text.match(/\[[^\]]*?(\d{1,3})%[^\]]*\]/);
    if (pctMatch) {
        rawPercent = Math.max(0, Math.min(100, Number(pctMatch[1])));
    }
    let stepCurrent = null;
    let stepTotal = null;
    const fractionMatch = text.match(/\b(?:Step|verify)\s+(\d+)\s*\/\s*(\d+)/i);
    if (fractionMatch) {
        stepCurrent = Number(fractionMatch[1]);
        stepTotal = Number(fractionMatch[2]);
        if (rawPercent === null && stepTotal > 0) {
            rawPercent = Math.max(0, Math.min(100, Math.round((stepCurrent / stepTotal) * 100)));
        }
    }
    const etaMatch = text.match(/\bETA\s+([0-9]+(?:\.[0-9]+)?)s/i);
    const rawEtaSeconds = etaMatch ? Number(etaMatch[1]) : null;
    const meanMatch = text.match(/\bmean_prob=([0-9]+(?:\.[0-9]+)?)%/i);
    const worstMatch = text.match(/\bworst_tok=([0-9]+(?:\.[0-9]+)?)%/i);
    return {
        text,
        rawPercent,
        stepCurrent,
        stepTotal,
        rawEtaSeconds,
        meanProbPct: meanMatch ? meanMatch[1] : null,
        worstTokPct: worstMatch ? worstMatch[1] : null
    };
}

function parseNgramProgressMessage(rawLine) {
    const parsed = parseRawProgressMetrics(rawLine);
    const etaMatch = parsed.text.match(/\bETA\s+([0-9]+(?:\.[0-9]+)?s)/i);
    return {
        percent: parsed.rawPercent,
        etaText: etaMatch ? ("ETA " + etaMatch[1]) : "",
        detailText: parsed.text
    };
}

function formatQualityMetricsSuffix(metrics) {
    const parts = [];
    if (metrics.stepCurrent !== null && metrics.stepTotal !== null) {
        parts.push("step " + metrics.stepCurrent + "/" + metrics.stepTotal);
    }
    if (metrics.meanProbPct !== null) {
        parts.push("confidence " + metrics.meanProbPct + "%");
    }
    if (metrics.worstTokPct !== null) {
        parts.push("weakest word " + metrics.worstTokPct + "%");
    }
    return parts.length > 0 ? (" (" + parts.join(" · ") + ")") : "";
}

function interpolateStagePercent(startPct, endPct, localPct) {
    const ratio = Math.max(0, Math.min(100, Number(localPct) || 0)) / 100;
    return Math.round(startPct + (endPct - startPct) * ratio);
}

function classifyLoadingOrExpressionStage(text, metrics) {
    if (/^Preparing Qwen 4/i.test(text)) {
        return { percent: 2, stageBadge: "Step 1/5", summary: "Loading model onto GPU…", inCompileCore: false };
    }
    if (text.startsWith("[shards")) {
        const shardMatch = text.match(/Mapped shard (\d+\/\d+)/i);
        const note = shardMatch ? ("reading file " + shardMatch[1]) : "reading model files";
        return {
            percent: interpolateStagePercent(2, 8, metrics.rawPercent),
            stageBadge: "Step 1/5",
            summary: "Loading model — " + note,
            inCompileCore: false
        };
    }
    if (text.startsWith("[bind")) {
        const layerMatch = text.match(/Bound (\d+\/\d+)/i);
        const note = layerMatch ? ("preparing layer " + layerMatch[1]) : "preparing layers";
        return {
            percent: interpolateStagePercent(8, 12, metrics.rawPercent),
            stageBadge: "Step 1/5",
            summary: "Loading model — " + note,
            inCompileCore: false
        };
    }
    if (text.startsWith("[expressions]")) {
        const isGenerating = /Generating natural question paraphrases/i.test(text);
        const detail = text.replace(/^\[expressions\]\s*/i, "");
        return {
            percent: isGenerating ? 14 : 18,
            stageBadge: "Step 2/5",
            summary: isGenerating
                ? "Writing practice questions to test recall…"
                : ("Practice questions ready — " + detail),
            inCompileCore: !isGenerating
        };
    }
    return null;
}

function classifyOptimizationStage(text, metrics, sawPolish) {
    const suffix = formatQualityMetricsSuffix(metrics);
    if (text.startsWith("[stage-1a warmup")) {
        return {
            percent: interpolateStagePercent(18, 34, metrics.rawPercent),
            stageBadge: "Step 3/5",
            summary: "Teaching model — initial pass" + suffix,
            inCompileCore: true
        };
    }
    if (text.startsWith("[stage-1a joint")) {
        return {
            percent: interpolateStagePercent(34, 58, metrics.rawPercent),
            stageBadge: "Step 3/5",
            summary: "Teaching across different phrasings" + suffix,
            inCompileCore: true
        };
    }
    if (text.startsWith("[stage-1a delta")) {
        return {
            percent: interpolateStagePercent(18, 58, metrics.rawPercent),
            stageBadge: "Step 3/5",
            summary: "Teaching model" + suffix,
            inCompileCore: true
        };
    }
    if (text.startsWith("[stage-1a done]")) {
        return { percent: 58, stageBadge: "Step 3/5", summary: "Memory update ready; placing into storage rows…", inCompileCore: true };
    }
    if (text.startsWith("[stage-1b allocate]")) {
        return { percent: 60, stageBadge: "Step 3/5", summary: "Placed fact into memory rows", inCompileCore: true };
    }
    if (text.startsWith("[stage-1c")) {
        return {
            percent: interpolateStagePercent(60, 72, metrics.rawPercent),
            stageBadge: "Step 3/5",
            summary: "Packing into compact memory rows" + suffix,
            inCompileCore: true
        };
    }
    if (text.startsWith("[compile ")) {
        const range = sawPolish ? [84, 92] : [18, 72];
        const stageBadge = sawPolish ? "Step 4/5" : "Step 3/5";
        const label = sawPolish ? "Polishing missed phrasings" : "Teaching model";
        return {
            percent: interpolateStagePercent(range[0], range[1], metrics.rawPercent),
            stageBadge,
            summary: label + suffix,
            inCompileCore: true
        };
    }
    return null;
}

function classifyVerifyAndFinalizeStage(text, metrics, sawPolish) {
    if (text.startsWith("[verify ")) {
        const verdictMatch = text.match(/\[verify\s+\d+\/\d+\s+(PASS|FAIL)\]/i);
        const verdict = verdictMatch ? (" · " + (verdictMatch[1].toUpperCase() === "PASS" ? "Pass" : "Needs polish")) : "";
        const countLabel = metrics.stepCurrent !== null && metrics.stepTotal !== null
            ? (" (" + metrics.stepCurrent + "/" + metrics.stepTotal + verdict + ")")
            : "";
        const range = sawPolish ? [88, 95] : [72, 82];
        return {
            percent: interpolateStagePercent(range[0], range[1], metrics.rawPercent),
            stageBadge: "Step 4/5",
            summary: "Testing recall" + countLabel,
            inCompileCore: true
        };
    }
    if (text.startsWith("[polish") || text.startsWith("[refine]")) {
        return {
            percent: text.startsWith("[polish stage-2]") ? 83 : 84,
            stageBadge: "Step 4/5",
            summary: "Polishing phrasings that missed on the first test…",
            inCompileCore: true,
            entersPolish: true
        };
    }
    if (text.startsWith("[locality]")) {
        return {
            percent: 96,
            stageBadge: "Step 5/5",
            summary: "Checking that previously saved facts still work",
            inCompileCore: true
        };
    }
    if (text.startsWith("[sync") || /refreshing serving/i.test(text)) {
        return {
            percent: 98,
            stageBadge: "Step 5/5",
            summary: "Refreshing model and prompt cache for Chat…",
            inCompileCore: true
        };
    }
    return null;
}

function createNgramActivityTracker(operationMode) {
    return {
        mode: operationMode || "default",
        maxPercent: 0,
        sawPolish: false,
        anchorPercent: null,
        anchorElapsedSeconds: null,
        smoothedRemainingSeconds: null,
        lastStageBadge: ""
    };
}

function estimateOverallCompileEtaText(tracker, currentPercent, elapsedSeconds, rawEtaSeconds, inCompileCore) {
    if (!inCompileCore || currentPercent < COMPILE_STAGE_ANCHOR_PERCENT) {
        return rawEtaSeconds !== null ? formatEtaDuration(rawEtaSeconds, "Step") : "";
    }
    if (tracker.anchorPercent === null) {
        tracker.anchorPercent = currentPercent;
        tracker.anchorElapsedSeconds = Math.max(0, Number(elapsedSeconds) || 0);
        return rawEtaSeconds !== null ? formatEtaDuration(rawEtaSeconds, "Step") : "";
    }
    const progressedPct = currentPercent - tracker.anchorPercent;
    const elapsedInCompile = (Number(elapsedSeconds) || 0) - tracker.anchorElapsedSeconds;
    if (progressedPct < 4 || elapsedInCompile < 2) {
        return rawEtaSeconds !== null ? formatEtaDuration(rawEtaSeconds, "Step") : "";
    }
    const remainingPct = Math.max(1, 100 - currentPercent);
    const instantRemaining = (elapsedInCompile / progressedPct) * remainingPct;
    const boundedRemaining = Math.min(instantRemaining, 600);
    if (tracker.smoothedRemainingSeconds === null) {
        tracker.smoothedRemainingSeconds = boundedRemaining;
    } else {
        tracker.smoothedRemainingSeconds = ETA_SMOOTHING_ALPHA * boundedRemaining
            + (1 - ETA_SMOOTHING_ALPHA) * tracker.smoothedRemainingSeconds;
    }
    return formatEtaDuration(tracker.smoothedRemainingSeconds, "");
}

function advanceNgramActivityTracker(tracker, rawLine, elapsedSeconds) {
    const metrics = parseRawProgressMetrics(rawLine);
    if (!metrics.text) {
        return {
            percent: tracker.maxPercent > 0 ? tracker.maxPercent : null,
            etaText: "",
            stageBadge: tracker.lastStageBadge,
            detailText: "",
            rawLogLine: ""
        };
    }
    if (tracker.mode !== "compile" && tracker.mode !== "refine") {
        const directEta = metrics.rawEtaSeconds !== null
            ? formatEtaDuration(metrics.rawEtaSeconds, "")
            : "";
        return {
            percent: metrics.rawPercent,
            etaText: directEta,
            stageBadge: "",
            detailText: metrics.text.replace(/^\[sync\s+\d+%\]\s*/i, ""),
            rawLogLine: metrics.text
        };
    }
    const classified = classifyLoadingOrExpressionStage(metrics.text, metrics)
        || classifyOptimizationStage(metrics.text, metrics, tracker.sawPolish)
        || classifyVerifyAndFinalizeStage(metrics.text, metrics, tracker.sawPolish);
    if (!classified) {
        return {
            percent: tracker.maxPercent > 0 ? tracker.maxPercent : null,
            etaText: metrics.rawEtaSeconds !== null ? formatEtaDuration(metrics.rawEtaSeconds, "Step") : "",
            stageBadge: tracker.lastStageBadge,
            detailText: metrics.text,
            rawLogLine: metrics.text
        };
    }
    if (classified.entersPolish) {
        tracker.sawPolish = true;
    }
    const monotonicPercent = Math.min(MAX_IN_FLIGHT_PERCENT, Math.max(tracker.maxPercent, classified.percent));
    tracker.maxPercent = monotonicPercent;
    tracker.lastStageBadge = classified.stageBadge;
    const etaText = estimateOverallCompileEtaText(
        tracker,
        monotonicPercent,
        elapsedSeconds,
        metrics.rawEtaSeconds,
        classified.inCompileCore
    );
    return {
        percent: monotonicPercent,
        etaText,
        stageBadge: classified.stageBadge,
        detailText: classified.stageBadge + " · " + classified.summary,
        rawLogLine: metrics.text
    };
}

function formatVerificationReplyForDisplay(rawReplyText) {
    const raw = String(rawReplyText ?? "").trim();
    if (!raw) {
        return { replyText: "(empty reply)", confidenceNote: "" };
    }
    const dualMatch = raw.match(/^off\(ok=(true|false),\s*p1=(\d+)%\):\s*'([\s\S]*?)'\s*\|\s*high\(/i);
    if (dualMatch) {
        const cleaned = dualMatch[3].trim() || "(empty reply)";
        return {
            replyText: cleaned,
            confidenceNote: "1st-token " + dualMatch[2] + "%"
        };
    }
    return { replyText: raw, confidenceNote: "" };
}
