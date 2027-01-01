// Clients & Activity Observatory view tests (#3319): OS-verified vs
// self-reported attribution separation, Home caller line, pause toggle state,
// and metadata-only history rows.

const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");

const { createConsoleContext } = require("./console-test-support.js");

function evaluate(scriptContext, expressionText, inputs = {}) {
    Object.assign(scriptContext, inputs);
    return JSON.parse(JSON.stringify(vm.runInContext(expressionText, scriptContext)));
}

test("should_format_os_verified_parent_app_and_binary_separately_from_user_agent", () => {
    const context = createConsoleContext();
    const card = evaluate(context, "activeClientCardPresentation(activityForTest)", {
        activityForTest: {
            external_api_paused: false,
            active_requests: [{
                activity_id: 7,
                verified_process: {
                    pid: 4821,
                    process_name: "node",
                    executable_name: "node",
                    executable_path: "/Applications/Cursor.app/Contents/MacOS/node",
                    parent_app_name: "Cursor"
                },
                user_agent: "Astronomical-Fake/9.9",
                transport: "http_loopback",
                endpoint: "/v1/chat/completions",
                model_id: "Qwen4-35B-A3B",
                elapsed_ms: 1450,
                prompt_tokens: 512,
                output_tokens: 48,
                astro_ssd_prompt_cache_tokens_saved: 256
            }]
        }
    });

    assert.equal(card.isActive, true);
    assert.equal(card.isVerified, true);
    assert.equal(card.verificationBadge, "OS-verified");
    assert.equal(card.headline, "Cursor · node (PID 4821)");
    assert.equal(card.userAgent, "Astronomical-Fake/9.9");
    assert.equal(card.transportAndEndpoint, "HTTP loopback · /v1/chat/completions");
    assert.equal(card.ssdPromptCacheText, "256 tokens reused");
});

test("should_present_unverified_fallback_when_short_lived_socket_closed_before_lookup", () => {
    const context = createConsoleContext();
    const card = evaluate(context, "activeClientCardPresentation(activityForTest)", {
        activityForTest: {
            active_requests: [{
                activity_id: 8,
                verified_process: null,
                user_agent: null,
                transport: "unix_ipc",
                endpoint: "ipc:chat",
                model_id: "chat-model",
                elapsed_ms: 210,
                prompt_tokens: 0,
                output_tokens: 0,
                astro_ssd_prompt_cache_tokens_saved: 0
            }]
        }
    });

    assert.equal(card.isActive, true);
    assert.equal(card.isVerified, false);
    assert.equal(card.verificationBadge, "Unverified");
    assert.equal(card.userAgent, "(not sent)");
    assert.equal(card.transportAndEndpoint, "Unix socket (ipc.sock) · ipc:chat");
});

test("should_show_home_caller_line_when_active_or_paused_and_hide_when_idle", () => {
    const context = createConsoleContext();
    assert.equal(
        evaluate(context, "overviewCallerPresentation(doc)", {
            doc: { active_client: null, external_api_paused: false }
        }).visible,
        false
    );
    const paused = evaluate(context, "overviewCallerPresentation(doc)", {
        doc: { active_client: null, external_api_paused: true }
    });
    assert.equal(paused.visible, true);
    assert.equal(paused.isPaused, true);
    assert.match(paused.text, /External API requests are paused/);

    const active = evaluate(context, "overviewCallerPresentation(doc)", {
        doc: {
            external_api_paused: false,
            active_client: {
                verified_process: { pid: 9012, process_name: "curl", executable_name: "curl", parent_app_name: null },
                transport: "http_loopback",
                endpoint: "/v1/messages"
            }
        }
    });
    assert.equal(active.visible, true);
    assert.equal(active.text, "Requested by curl (PID 9012) via HTTP loopback · /v1/messages");
});

test("should_map_metadata_only_history_records_into_table_rows", () => {
    const context = createConsoleContext();
    const rows = evaluate(context, "recentClientHistoryRows(activityForTest)", {
        activityForTest: {
            recent_requests: [
                {
                    activity_id: 2,
                    verified_process: { pid: 100, process_name: "python3", executable_name: "python3", parent_app_name: null },
                    user_agent: "httpx/0.27",
                    transport: "http_loopback",
                    endpoint: "/v1/responses",
                    model_id: "test-model",
                    started_at_unix_ms: 1_700_000_000_000,
                    completed_at_unix_ms: 1_700_000_001_500,
                    duration_ms: 1500,
                    prompt_tokens: 120,
                    output_tokens: 30,
                    astro_ssd_prompt_cache_tokens_saved: 0,
                    status: "cancelled"
                }
            ]
        }
    });

    assert.equal(rows.length, 1);
    assert.equal(rows[0].clientText, "python3 (PID 100)");
    assert.equal(rows[0].userAgentText, "httpx/0.27");
    assert.equal(rows[0].statusKey, "cancelled");
    assert.equal(rows[0].statusText, "Stopped");
    assert.equal(rows[0].durationText, "1.5 s");
});

test("should_skip_rebuilding_history_table_on_unchanged_polls_and_preserve_scroll_when_rows_update", () => {
    const context = createConsoleContext();
    let replaceChildrenCallCount = 0;
    const tbody = {
        children: [],
        replaceChildren(...nodes) {
            replaceChildrenCallCount += 1;
            this.children = nodes;
        }
    };
    const emptyState = { hidden: false };
    const tableWrapper = { hidden: true, scrollTop: 0, scrollLeft: 0 };
    const elementsById = {
        "clients-history-body": tbody,
        "clients-history-empty": emptyState,
        "clients-history-wrapper": tableWrapper
    };
    context.document = {
        getElementById(elementId) { return elementsById[elementId] || null; },
        createElement(tagName) {
            return {
                tagName,
                className: "",
                dataset: {},
                textContent: "",
                children: [],
                appendChild(child) { this.children.push(child); return child; }
            };
        }
    };

    const firstRecord = {
        activity_id: 1,
        verified_process: { pid: 101, process_name: "curl", executable_name: "curl", parent_app_name: null },
        user_agent: "curl/8.7",
        transport: "http_loopback",
        endpoint: "/v1/chat/completions",
        model_id: "test-model",
        started_at_unix_ms: 1_700_000_000_000,
        completed_at_unix_ms: 1_700_000_001_000,
        duration_ms: 1000,
        prompt_tokens: 100,
        output_tokens: 20,
        status: "completed"
    };
    context.activityPoll = { recent_requests: [firstRecord] };
    vm.runInContext("renderRecentClientHistoryTable(activityPoll)", context);
    assert.equal(replaceChildrenCallCount, 1);
    assert.equal(emptyState.hidden, true);
    assert.equal(tableWrapper.hidden, false);

    // Identical repeated poll must not detach or replace table rows.
    vm.runInContext("renderRecentClientHistoryTable(activityPoll)", context);
    assert.equal(replaceChildrenCallCount, 1);

    // Genuine update preserves scroll offsets inside the scrollable wrapper.
    tableWrapper.scrollTop = 240;
    tableWrapper.scrollLeft = 48;
    context.activityPoll = { recent_requests: [{ ...firstRecord, activity_id: 2, duration_ms: 2500 }, firstRecord] };
    vm.runInContext("renderRecentClientHistoryTable(activityPoll)", context);
    assert.equal(replaceChildrenCallCount, 2);
    assert.equal(tableWrapper.scrollTop, 240);
    assert.equal(tableWrapper.scrollLeft, 48);

    // Boundary: empty history hides table once and stays idempotent on repeat.
    context.activityPoll = { recent_requests: [] };
    vm.runInContext("renderRecentClientHistoryTable(activityPoll)", context);
    assert.equal(replaceChildrenCallCount, 3);
    assert.equal(emptyState.hidden, false);
    assert.equal(tableWrapper.hidden, true);
    vm.runInContext("renderRecentClientHistoryTable(activityPoll)", context);
    assert.equal(replaceChildrenCallCount, 3);
});
