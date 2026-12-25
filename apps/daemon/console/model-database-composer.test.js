const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const baseScriptPath = path.join(__dirname, "model-database.js");
const composerScriptPath = path.join(__dirname, "model-database-composer.js");
const baseScript = fs.readFileSync(baseScriptPath, "utf8");
const composerScript = fs.readFileSync(composerScriptPath, "utf8");

function makeNode(tag) {
    return {
        tagName: String(tag || "div").toUpperCase(),
        id: "",
        className: "",
        textContent: "",
        placeholder: "",
        value: "",
        returnValue: "",
        checked: false,
        disabled: false,
        hidden: false,
        dataset: {},
        attributes: {},
        children: [],
        listeners: {},
        modalOpened: false,
        setAttribute(k, v) { this.attributes[k] = String(v); },
        removeAttribute(k) { delete this.attributes[k]; },
        addEventListener(name, fn) { this.listeners[name] = fn; },
        appendChild(child) { this.children.push(child); return child; },
        append(...nodes) { nodes.forEach((n) => this.children.push(n)); },
        replaceChildren(...nodes) { this.children = [...nodes]; },
        showModal() { this.modalOpened = true; },
        focus() { this.focused = true; }
    };
}

function createComposerVm(fetchHandler) {
    const byId = new Map();
    const getOrCreate = (id) => {
        if (!byId.has(id)) {
            const el = makeNode("div");
            el.id = id;
            byId.set(id, el);
        }
        return byId.get(id);
    };
    const context = vm.createContext({
        console: { log() {} },
        fetch: fetchHandler || (async () => ({ ok: true, status: 200, json: async () => ({}) })),
        document: {
            getElementById: (id) => getOrCreate(id),
            createElement: (tag) => makeNode(tag),
            querySelectorAll: () => []
        }
    });
    vm.runInContext(baseScript, context, { filename: baseScriptPath });
    vm.runInContext(composerScript, context, { filename: composerScriptPath });
    return { context, getOrCreate };
}

test("should_parse_paste_to_extract_lines_and_ignore_comments_or_malformed_rows", () => {
    const { context } = createComposerVm();
    const raw = [
        "# Family tree records",
        "COLLECTION: Alden | is the father of | Bram",
        "RULE: Two children sharing a father -> are -> siblings",
        "RETRACT: Project Falcon | launch code is | 8841",
        "incomplete line without separators",
        "The king of Zotopia | is | Rakoon"
    ].join("\n");

    const parsed = context.parseBulkKnowledgeLines(raw, "single_fact");
    assert.equal(parsed.length, 4);
    assert.deepEqual({ ...parsed[0] }, {
        entry_kind: "fact_collection",
        subject: "Alden",
        relation: "is the father of",
        value: "Bram"
    });
    assert.equal(parsed[1].entry_kind, "rule");
    assert.equal(parsed[2].entry_kind, "retraction");
    assert.equal(parsed[3].entry_kind, "single_fact");
});

test("should_open_conflict_modal_on_409_and_retry_with_update_only_when_confirmed", async () => {
    const requests = [];
    const { context, getOrCreate } = createComposerVm(async (_url, opts) => {
        const body = JSON.parse(opts.body);
        requests.push(body);
        if (body.on_conflict === "abort") {
            return {
                ok: false,
                status: 409,
                json: async () => ({ error: { message: "Entry #1 already exists." } })
            };
        }
        return {
            ok: true,
            status: 200,
            json: async () => ({
                model_id: "Qwen4-Test",
                attached: true,
                compiled_overlay_preview: "[KNOWLEDGE OVERLAY]",
                store: { records: [{ record_id: 2, entry_kind: "single_fact", subject: body.subject, relation: body.relation, object_text: body.value }] }
            })
        };
    });

    vm.runInContext("mdbState.selectedModelId = 'Qwen4-Test'; wireConflictConfirmationDialog();", context);
    getOrCreate("mdb-entry-subject").value = "The king of Zotopia";
    getOrCreate("mdb-entry-relation").value = "is";
    getOrCreate("mdb-entry-value").value = "Fox";

    await context.submitComposerEntry("abort");
    const dialog = getOrCreate("mdb-conflict-dialog");
    assert.equal(dialog.modalOpened, true);
    assert.equal(requests.length, 1);

    // Confirming "replace" retries with on_conflict = "update" and resets returnValue.
    dialog.returnValue = "replace";
    await dialog.listeners.close();
    assert.equal(dialog.returnValue, "");
    assert.equal(requests.length, 2);
    assert.equal(requests[1].on_conflict, "update");
    assert.equal(getOrCreate("mdb-attach-toggle").checked, true);
});

test("should_render_four_check_verification_scorecard_with_before_and_after_cards", () => {
    const { context, getOrCreate } = createComposerVm();

    context.renderVerificationScorecard({
        all_passed: true,
        passed_checks: 4,
        total_checks: 4,
        checks: [
            {
                passed: true,
                baseline_answer: "Unknown",
                patched_answer: "Rakoon",
                detail: "PASS — verified",
                case: { title: "Direct fact recall (#1)", prompt: "Who is the king of Zotopia?" }
            },
            {
                passed: true,
                baseline_answer: null,
                patched_answer: "56",
                detail: "PASS — canary intact",
                case: { title: "Off-topic zero-ripple canary", prompt: "7 * 8?" }
            }
        ]
    });

    assert.equal(getOrCreate("mdb-scorecard-summary-pill").textContent, "VERIFIED (4/4 checks passed)");
    assert.equal(getOrCreate("mdb-scorecard-results").children.length, 2);
    assert.equal(getOrCreate("mdb-scorecard-results").children[0].dataset.passed, "true");
});
