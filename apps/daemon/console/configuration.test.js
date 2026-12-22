const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const modelScriptPath = path.join(__dirname, "configuration-model.js");
const modelContext = vm.createContext({});
vm.runInContext(fs.readFileSync(modelScriptPath, "utf8"), modelContext, { filename: modelScriptPath });

const bundledSchema = JSON.parse(fs.readFileSync(
    path.join(__dirname, "../../../site/schemas/config/v1/astronomical-config.schema.json"), "utf8"));

function call(functionName, ...functionArguments) {
    // Crossing the vm boundary and back through JSON keeps deep equality honest.
    modelContext.__arguments = functionArguments;
    const returned = vm.runInContext(`${functionName}(...__arguments)`, modelContext);
    return returned === undefined ? undefined : JSON.parse(JSON.stringify(returned));
}

const baseDocument = {
    $schema: "./astronomical-config.schema.json",
    schema_version: 1,
    runtime: { model_directories: [] },
};

function descriptorAt(settingPath) {
    let descriptors = call("configurationSettingDescriptors", bundledSchema, bundledSchema, []);
    let found;
    for (const pathKey of settingPath) {
        found = descriptors.find((descriptor) => descriptor.key === pathKey);
        descriptors = found.children;
    }
    return found;
}

test("should_offer_every_section_of_the_schema_except_the_format_constants", () => {
    const descriptors = call("configurationSettingDescriptors", bundledSchema, bundledSchema, []);
    assert.deepEqual(descriptors.map((descriptor) => descriptor.key),
        ["runtime", "ssd_prompt_cache", "chunking", "models", "diagnostics", "menu_bar", "skill"]);
});

test("should_describe_every_leaf_setting_with_a_supported_control", () => {
    const supportedKinds = new Set(["boolean", "integer", "number", "string", "enum",
        "string_list", "nullable_integer", "group", "keyed_objects"]);
    function visit(descriptors) {
        for (const descriptor of descriptors) {
            assert.ok(supportedKinds.has(descriptor.kind), `${descriptor.key}: ${descriptor.kind}`);
            if (descriptor.children) { visit(descriptor.children); }
        }
    }
    visit(call("configurationSettingDescriptors", bundledSchema, bundledSchema, []));
    const modelEntry = call("configurationSettingDescriptors", bundledSchema,
        bundledSchema.properties.models.additionalProperties, ["models", "some-model"]);
    assert.deepEqual(modelEntry.map((descriptor) => descriptor.key),
        ["limits", "generation_defaults", "chunking"]);
    visit(modelEntry);
});

test("should_expose_the_neural_engine_opt_in_as_a_boolean_that_defaults_off", () => {
    const descriptor = descriptorAt(["chunking", "experimental_neural_engine_prefill_enabled"]);
    assert.equal(descriptor.kind, "boolean");
    assert.equal(descriptor.defaultValue, false);
    assert.equal(descriptor.applyMode, "model-reload");
});

test("should_expose_metal_residency_refresh_as_a_switch_that_restarts_the_worker", () => {
    const descriptor = descriptorAt(["runtime", "metal_residency_refresh_enabled"]);
    assert.equal(descriptor.kind, "boolean");
    assert.equal(descriptor.defaultValue, false);
    assert.equal(descriptor.isRequired, false);
    assert.equal(call("configurationApplyModeDescription", descriptor.applyMode),
        "Restarts the inference worker");
});

test("should_keep_model_directories_required_so_it_cannot_be_removed", () => {
    assert.equal(descriptorAt(["runtime", "model_directories"]).isRequired, true);
    assert.equal(descriptorAt(["runtime", "default_model"]).isRequired, false);
});

test("should_read_bounds_from_the_integer_choice_of_a_nullable_setting", () => {
    const descriptor = descriptorAt(["chunking", "speculative_decoding_block_length_tokens"]);
    assert.equal(descriptor.kind, "nullable_integer");
    assert.equal(descriptor.minimum, 1);
    assert.equal(descriptor.maximum, 64);
});

test("should_set_a_nested_value_without_changing_the_original_document", () => {
    const updated = call("withConfigurationValue", baseDocument, ["diagnostics", "log_level"], "info");
    assert.equal(updated.diagnostics.log_level, "info");
    assert.equal(baseDocument.diagnostics, undefined);
});

test("should_remove_a_value_and_prune_parents_it_left_empty", () => {
    const withValue = call("withConfigurationValue", baseDocument, ["diagnostics", "log_level"], "info");
    assert.deepEqual(call("withoutConfigurationValue", withValue, ["diagnostics", "log_level"]), baseDocument);
});

test("should_keep_a_parent_that_still_has_other_settings", () => {
    const document = { ...baseDocument, diagnostics: { log_level: "info", retained_log_files: 3 } };
    assert.deepEqual(call("withoutConfigurationValue", document, ["diagnostics", "log_level"]).diagnostics,
        { retained_log_files: 3 });
});

test("should_never_prune_the_required_runtime_object", () => {
    const document = { ...baseDocument, runtime: { default_model: "some-model" } };
    assert.deepEqual(call("withoutConfigurationValue", document, ["runtime", "default_model"]).runtime, {});
});

test("should_ignore_removing_a_value_that_is_not_set", () => {
    assert.deepEqual(call("withoutConfigurationValue", baseDocument, ["diagnostics", "log_level"]), baseDocument);
});

test("should_treat_member_order_as_no_edit_and_a_changed_value_as_one", () => {
    assert.equal(call("configurationDocumentsAreEqual", { a: 1, b: { c: 2, d: 3 } }, { b: { d: 3, c: 2 }, a: 1 }), true);
    assert.equal(call("configurationDocumentsAreEqual", { a: 1 }, { a: 2 }), false);
    assert.equal(call("configurationDocumentsAreEqual", { a: [1, 2] }, { a: [2, 1] }), false);
});

test("should_parse_a_whole_number_inside_its_bounds", () => {
    const descriptor = { kind: "integer", minimum: 1, maximum: 10 };
    assert.deepEqual(call("parseConfigurationInput", descriptor, " 7 "), { isValid: true, value: 7 });
    assert.deepEqual(call("parseConfigurationInput", descriptor, "1"), { isValid: true, value: 1 });
    assert.deepEqual(call("parseConfigurationInput", descriptor, "10"), { isValid: true, value: 10 });
});

test("should_refuse_numbers_outside_their_bounds_with_a_message", () => {
    const descriptor = { kind: "integer", minimum: 1, maximum: 10 };
    assert.equal(call("parseConfigurationInput", descriptor, "0").message, "Must be at least 1");
    assert.equal(call("parseConfigurationInput", descriptor, "11").message, "Must be at most 10");
});

test("should_refuse_a_fraction_for_a_whole_number_and_accept_it_for_a_decimal", () => {
    assert.equal(call("parseConfigurationInput", { kind: "integer" }, "1.5").isValid, false);
    assert.deepEqual(call("parseConfigurationInput", { kind: "number" }, "1.5"), { isValid: true, value: 1.5 });
});

test("should_refuse_text_where_a_number_belongs", () => {
    assert.equal(call("parseConfigurationInput", { kind: "integer" }, "many").isValid, false);
    assert.equal(call("parseConfigurationInput", { kind: "integer" }, "").isValid, false);
});

test("should_accept_null_only_for_a_nullable_setting", () => {
    assert.deepEqual(call("parseConfigurationInput", { kind: "nullable_integer" }, "null"), { isValid: true, value: null });
    assert.equal(call("parseConfigurationInput", { kind: "integer" }, "null").isValid, false);
});

test("should_refuse_a_folder_that_is_not_a_full_path", () => {
    const descriptor = { kind: "string", pattern: "^/" };
    assert.equal(call("parseConfigurationInput", descriptor, "~/models").message, "Enter a full path that starts with /");
    assert.deepEqual(call("parseConfigurationInput", descriptor, "/models"), { isValid: true, value: "/models" });
});

test("should_refuse_a_blank_string", () => {
    assert.equal(call("parseConfigurationInput", { kind: "string" }, "   ").isValid, false);
    assert.deepEqual(call("parseConfigurationInput", { kind: "string" }, " /models "), { isValid: true, value: "/models" });
});

test("should_label_settings_with_their_acronyms_uppercased", () => {
    assert.equal(call("configurationSettingLabel", "maximum_mlx_memory_gb"), "Maximum MLX memory GB");
    assert.equal(call("configurationSettingLabel", "experimental_neural_engine_prefill_enabled"),
        "Experimental neural engine prefill enabled");
});

test("should_report_a_save_that_applied", () => {
    assert.deepEqual(call("configurationSaveOutcomeMessage", { reload_http_status: 200, reload: { status: "reloaded" } }),
        { tone: "success", text: "Saved and applied." });
});

test("should_report_a_save_waiting_on_an_active_request_as_saved", () => {
    const outcome = call("configurationSaveOutcomeMessage", { reload_http_status: 409, reload: { status: "busy" } });
    assert.equal(outcome.tone, "progress");
    assert.match(outcome.text, /^Saved\./);
});

test("should_name_the_fields_a_restart_must_apply", () => {
    const outcome = call("configurationSaveOutcomeMessage", { reload_http_status: 200,
        reload: { rest_api_restart_required: true, restart_required_fields: ["model_directories"] } });
    assert.match(outcome.text, /Restart the app to apply: model_directories/);
});

test("should_report_a_saved_file_that_could_not_be_applied_as_an_error", () => {
    const outcome = call("configurationSaveOutcomeMessage", { reload_http_status: 500, reload: { message: "worker failed" } });
    assert.equal(outcome.tone, "error");
    assert.match(outcome.text, /worker failed/);
});

test("should_describe_each_neural_engine_state_in_words", () => {
    assert.match(call("neuralEnginePrefillStatusMessage", null), /^Off/);
    assert.match(call("neuralEnginePrefillStatusMessage", { state: "active",
        neural_engine_tokens_per_chunk: 960, chunk_token_count: 2048, layer_program_count: 32,
        measured_memory_bytes: 14814576640 }), /960 of every 2048.*32 layers.*14 GB.*Comparing/);
    assert.match(call("neuralEnginePrefillStatusMessage", { state: "active",
        neural_engine_tokens_per_chunk: 960, chunk_token_count: 2048, layer_program_count: 32,
        measured_memory_bytes: 14814576640, measured_speed_percent: 118 }), /Measured 1\.18 times/);
    assert.match(call("neuralEnginePrefillStatusMessage", { state: "preparing",
        completed_program_count: 56, total_program_count: 56, elapsed_ms: 1000,
        estimated_remaining_ms: 33000, is_waiting_to_measure: true }), /56 programs built.*next pause/);
    assert.match(call("neuralEnginePrefillStatusMessage", { state: "preparing",
        completed_program_count: 12, total_program_count: 56, elapsed_ms: 1000,
        estimated_remaining_ms: null }), /Preparing: 12 of 56 programs ready.*GPU/);
    assert.match(call("neuralEnginePrefillStatusMessage", { state: "unavailable", reason: "only dense models are supported" }),
        /Enabled but not running: only dense models are supported/);
});

test("should_say_which_prompt_chunk_is_in_use_and_why", () => {
    assert.equal(call("promptProcessingChunkStatusMessage", null), "");
    assert.equal(call("promptProcessingChunkStatusMessage",
        { chunk_tokens: 4096, reason: "expert_model_on_m5_or_newer" }),
        "In use now: 4,096 tokens, Automatic picked it because this model has experts and this Mac has an M5 chip or newer.");
    assert.match(call("promptProcessingChunkStatusMessage", { chunk_tokens: 1024, reason: "configured" }),
        /^In use now: 1,024 tokens, the size set here\.$/);
    assert.match(call("promptProcessingChunkStatusMessage", { chunk_tokens: 2048, reason: "model_without_experts" }),
        /2,048 tokens.*models without experts/);
    assert.match(call("promptProcessingChunkStatusMessage", { chunk_tokens: 2048, reason: "gpu_older_than_m5" }),
        /2,048 tokens.*M5 chip or newer/);
    assert.match(call("promptProcessingChunkStatusMessage", { chunk_tokens: 4096, reason: "ssd_streaming" }),
        /^Not in use now: .*SSD.*4,096 tokens/);
});

test("should_fall_back_to_plain_words_for_a_prompt_chunk_reason_it_does_not_know", () => {
    assert.equal(call("promptProcessingChunkStatusMessage", { chunk_tokens: 512, reason: "something_new" }),
        "In use now: 512 tokens, the engine picked it.");
});

test("should_offer_the_prompt_chunk_as_automatic_or_a_number_with_the_m5_advice", () => {
    const chunkDescriptor = descriptorAt(["chunking", "prompt_processing_chunk_size_tokens"]);
    assert.equal(chunkDescriptor.kind, "nullable_integer");
    assert.equal(chunkDescriptor.defaultValue, null);
    assert.equal(chunkDescriptor.minimum, 1);
    assert.match(chunkDescriptor.advice, /M5 chip or newer, keep this at 4,096/);
});

test("should_never_write_markup_from_configuration_values", () => {
    for (const scriptName of ["configuration.js", "configuration-controls.js", "configuration-pages.js", "configuration-layout.js"]) {
        const pageScript = fs.readFileSync(path.join(__dirname, scriptName), "utf8");
        assert.equal(pageScript.includes("innerHTML"), false, scriptName);
        assert.equal(pageScript.includes("insertAdjacentHTML"), false, scriptName);
    }
});

test("should_load_the_page_scripts_before_the_console_script_that_wires_them", () => {
    const shell = fs.readFileSync(path.join(__dirname, "index.html"), "utf8");
    for (const scriptName of ["configuration-model", "configuration-layout", "configuration",
        "configuration-controls", "models-drawer", "configuration-pages"]) {
        assert.ok(shell.indexOf(`/${scriptName}.js`) !== -1, scriptName);
        assert.ok(shell.indexOf(`/${scriptName}.js`) < shell.indexOf("/console.js"), scriptName);
    }
    assert.ok(shell.indexOf("/configuration-model.js") < shell.indexOf("/configuration-layout.js"));
});

test("should_open_settings_and_models_from_the_top_bar_and_keep_retired_addresses_working", () => {
    const shell = fs.readFileSync(path.join(__dirname, "index.html"), "utf8");
    const consoleScript = fs.readFileSync(path.join(__dirname, "console.js"), "utf8");
    assert.ok(shell.includes('data-observatory-destination="settings"'));
    assert.ok(shell.includes('data-observatory-destination="models"'));
    assert.ok(shell.includes('data-observatory-destination="download-models"'));
    assert.equal(shell.includes('data-observatory-destination="configuration"'), false);
    assert.equal(shell.includes('data-observatory-destination="tuning"'), false);
    assert.match(consoleScript, /"\/configuration": "settings"/);
    assert.match(consoleScript, /"\/tuning": "models"/);
});

test("should_leave_the_memory_limit_row_to_its_dedicated_live_control", () => {
    assert.equal(call("hasDedicatedConfigurationControl", descriptorAt(["runtime", "maximum_mlx_memory_gb"])), true);
});

test("should_keep_a_generic_row_for_settings_without_a_dedicated_control", () => {
    assert.equal(call("hasDedicatedConfigurationControl", descriptorAt(["runtime", "idle_model_unload_seconds"])), false);
    assert.equal(call("hasDedicatedConfigurationControl", descriptorAt(["runtime", "model_directories"])), false);
});

test("should_match_only_the_exact_path_not_a_setting_with_the_same_key_elsewhere", () => {
    assert.equal(call("hasDedicatedConfigurationControl", { path: ["models", "example", "maximum_mlx_memory_gb"] }), false);
});

function createEditorContext() {
    const editorContext = vm.createContext({});
    vm.runInContext(fs.readFileSync(modelScriptPath, "utf8"), editorContext, { filename: modelScriptPath });
    const editorScriptPath = path.join(__dirname, "configuration.js");
    vm.runInContext(fs.readFileSync(editorScriptPath, "utf8"), editorContext, { filename: editorScriptPath });
    editorContext.editorLoadCount = 0;
    vm.runInContext("loadConfigurationDocument = () => { editorLoadCount += 1; };", editorContext);
    return editorContext;
}

test("should_reload_an_unedited_editor_after_another_control_wrote_the_file", () => {
    const editorContext = createEditorContext();
    vm.runInContext(`configurationEditorState.savedDocument = { schema_version: 1 };
        configurationEditorState.workingDocument = { schema_version: 1 };`, editorContext);

    vm.runInContext("refreshConfigurationDocumentIfUnedited()", editorContext);

    assert.equal(editorContext.editorLoadCount, 1);
});

test("should_keep_unsaved_edits_when_another_control_wrote_the_file", () => {
    const editorContext = createEditorContext();
    vm.runInContext(`configurationEditorState.savedDocument = { schema_version: 1 };
        configurationEditorState.workingDocument = { schema_version: 1, runtime: { default_model: "edited" } };`, editorContext);

    vm.runInContext("refreshConfigurationDocumentIfUnedited()", editorContext);

    assert.equal(editorContext.editorLoadCount, 0, "the Save conflict check reports the newer file instead");
});

test("should_load_an_editor_that_was_never_opened_when_another_control_wrote_the_file", () => {
    const editorContext = createEditorContext();

    vm.runInContext("refreshConfigurationDocumentIfUnedited()", editorContext);

    assert.equal(editorContext.editorLoadCount, 1);
});

function createFakeElement(elementTag) {
    const classSet = new Set();
    const listenersByEvent = new Map();
    const fakeElement = {
        tagName: elementTag.toUpperCase(),
        children: [],
        attributes: {},
        textContent: "",
        hidden: false,
        disabled: false,
        title: "",
        type: "",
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
        append(...childNodes) { fakeElement.children.push(...childNodes); },
        replaceChildren(...childNodes) { fakeElement.children = [...childNodes]; },
        addEventListener(eventName, eventHandler) {
            const eventHandlers = listenersByEvent.get(eventName) || [];
            eventHandlers.push(eventHandler);
            listenersByEvent.set(eventName, eventHandlers);
        },
        click() {
            for (const eventHandler of listenersByEvent.get("click") || []) { eventHandler({ target: fakeElement }); }
        },
        dispatch(eventName) {
            for (const eventHandler of listenersByEvent.get(eventName) || []) { eventHandler({ target: fakeElement }); }
        },
    };
    return fakeElement;
}

function findElementsByClass(rootElement, targetClassName, matches = []) {
    if (rootElement.classList && rootElement.classList.contains(targetClassName)) {
        matches.push(rootElement);
    }
    for (const child of rootElement.children || []) {
        findElementsByClass(child, targetClassName, matches);
    }
    return matches;
}

function createTuningPageContext(savedDocument, discoveredModels) {
    const elementsById = new Map();
    const fakeDocument = {
        createElement: createFakeElement,
        getElementById(elementId) {
            if (elementId === "configuration-memory-control-holder") { return null; }
            if (!elementsById.has(elementId)) { elementsById.set(elementId, createFakeElement("div")); }
            return elementsById.get(elementId);
        },
        querySelectorAll() { return []; },
        addEventListener() {},
    };
    const tuningContext = vm.createContext({
        document: fakeDocument,
        setTimeout,
        clearTimeout,
        configurationMemoryControlElement: null,
        configurationMemoryStatusElement: null,
        renderConfigurationGroup: (group) => {
            const groupNode = createFakeElement("section");
            groupNode.className = "configuration-section";
            groupNode.textContent = group.title;
            return groupNode;
        },
    });
    for (const scriptFile of ["configuration-model.js", "configuration-layout.js", "configuration.js", "models-drawer.js", "configuration-pages.js"]) {
        const scriptPath = path.join(__dirname, scriptFile);
        vm.runInContext(fs.readFileSync(scriptPath, "utf8"), tuningContext, { filename: scriptPath });
    }
    tuningContext.__init = {
        schema: bundledSchema,
        savedDocument,
        discoveredModels,
    };
    vm.runInContext(`
        configurationEditorState.schema = __init.schema;
        configurationEditorState.savedDocument = __init.savedDocument;
        configurationEditorState.workingDocument = cloneConfigurationDocument(__init.savedDocument);
        configurationEditorState.discoveredModels = __init.discoveredModels;
        renderTuningPage();
    `, tuningContext);
    return { tuningContext, elementsById };
}

test("should_render_not_on_this_mac_section_notice_and_remove_all_when_multiple_stale_entries_exist", () => {
    const savedDocument = {
        ...baseDocument,
        models: {
            "installed-chat": { generation_defaults: { temperature: 0.6 } },
            "stale-one": { generation_defaults: { temperature: 0.7 } },
            "stale-two": { generation_defaults: { temperature: 0.8 } },
        },
    };
    const { tuningContext, elementsById } = createTuningPageContext(
        savedDocument, [{ id: "installed-chat", servesChat: true }]);

    const tuningList = elementsById.get("tuning-list");
    const sectionLabels = findElementsByClass(tuningList, "tuning-list-section-label");
    assert.deepEqual(sectionLabels.map((node) => node.textContent), ["Not on this Mac"]);
    const removeAllButtons = findElementsByClass(tuningList, "tuning-list-section-action");
    assert.equal(removeAllButtons.length, 1);
    assert.equal(removeAllButtons[0].textContent, "Remove all");

    // Selecting an uninstalled entry shows the Not on this Mac notice and updates the ⋯ menu label.
    vm.runInContext('selectConfigurationModel("stale-one")', tuningContext);
    const tuningDetail = elementsById.get("tuning-detail");
    const noticeMessages = findElementsByClass(tuningDetail, "tuning-uninstalled-message");
    assert.equal(noticeMessages.length, 1);
    assert.match(noticeMessages[0].textContent, /Not on this Mac/);
    const noticeActions = findElementsByClass(tuningDetail, "tuning-uninstalled-action");
    assert.equal(noticeActions[0].textContent, "Remove saved settings");
    assert.equal(elementsById.get("tuning-reset-model").hidden, false);
    assert.equal(elementsById.get("tuning-reset-model").textContent, "Remove saved settings");

    // Clicking Remove all removes both stale entries from the working copy while keeping installed-chat.
    removeAllButtons[0].click();
    const workingModelKeys = JSON.parse(vm.runInContext(
        "JSON.stringify(Object.keys(configurationEditorState.workingDocument.models || {}))", tuningContext));
    assert.deepEqual(workingModelKeys, ["installed-chat"]);
    assert.equal(findElementsByClass(elementsById.get("tuning-list"), "tuning-list-section-label").length, 0);
});

test("should_omit_not_on_this_mac_section_when_all_models_are_installed_and_omit_remove_all_for_one_entry", () => {
    const { elementsById: cleanElements } = createTuningPageContext(
        baseDocument, [{ id: "installed-chat", servesChat: true }]);
    assert.equal(findElementsByClass(cleanElements.get("tuning-list"), "tuning-list-section-label").length, 0);
    assert.equal(findElementsByClass(cleanElements.get("tuning-detail"), "tuning-uninstalled-notice").length, 0);

    const singleStaleDocument = {
        ...baseDocument,
        models: { "only-stale": { generation_defaults: { temperature: 0.7 } } },
    };
    const { tuningContext, elementsById: singleStaleElements } = createTuningPageContext(
        singleStaleDocument, [{ id: "installed-chat", servesChat: true }]);
    assert.equal(findElementsByClass(singleStaleElements.get("tuning-list"), "tuning-list-section-label").length, 1);
    assert.equal(findElementsByClass(singleStaleElements.get("tuning-list"), "tuning-list-section-action").length, 0);

    // Removing the single stale entry via its detail action clears it from the working document.
    vm.runInContext('selectConfigurationModel("only-stale")', tuningContext);
    const removeButton = findElementsByClass(singleStaleElements.get("tuning-detail"), "tuning-uninstalled-action")[0];
    removeButton.click();
    assert.equal(vm.runInContext("configurationEditorState.workingDocument.models", tuningContext), undefined);
});

test("should_dismiss_a_newly_added_unsaved_model_id_without_dirtying_the_document", () => {
    const { tuningContext, elementsById } = createTuningPageContext(
        baseDocument, [{ id: "installed-chat", servesChat: true }]);
    vm.runInContext(`
        configurationEditorState.addedModelIdentifiers.push("future-model");
        selectConfigurationModel("future-model");
    `, tuningContext);

    const dismissButton = findElementsByClass(elementsById.get("tuning-detail"), "tuning-uninstalled-action")[0];
    assert.equal(dismissButton.textContent, "Dismiss");
    assert.equal(elementsById.get("tuning-reset-model").hidden, true);

    dismissButton.click();
    assert.deepEqual(
        JSON.parse(vm.runInContext("JSON.stringify(configurationEditorState.addedModelIdentifiers)", tuningContext)), []);
    assert.equal(vm.runInContext("configurationHasUnsavedEdits()", tuningContext), false);
});

test("should_keep_reset_this_model_for_installed_models_and_restore_removed_entries_on_discard", () => {
    const savedDocument = {
        ...baseDocument,
        models: {
            "installed-chat": { generation_defaults: { temperature: 0.6 } },
            "stale-one": { generation_defaults: { temperature: 0.7 } },
            "stale-two": { generation_defaults: { temperature: 0.8 } },
        },
    };
    const { tuningContext, elementsById } = createTuningPageContext(
        savedDocument, [{ id: "installed-chat", servesChat: true }]);

    // Installed chat model is auto-selected, has no uninstalled notice, and keeps "Reset this model".
    assert.equal(findElementsByClass(elementsById.get("tuning-detail"), "tuning-uninstalled-notice").length, 0);
    assert.equal(elementsById.get("tuning-reset-model").hidden, false);
    assert.equal(elementsById.get("tuning-reset-model").textContent, "Reset this model");

    // Add a freshly-typed unsaved model ID, then click Remove all: only saved stale entries are removed.
    vm.runInContext(`
        configurationEditorState.addedModelIdentifiers.push("unsaved-future-model");
        renderTuningPage();
    `, tuningContext);
    findElementsByClass(elementsById.get("tuning-list"), "tuning-list-section-action")[0].click();
    assert.deepEqual(
        JSON.parse(vm.runInContext("JSON.stringify(Object.keys(configurationEditorState.workingDocument.models || {}))", tuningContext)),
        ["installed-chat"]);
    assert.deepEqual(
        JSON.parse(vm.runInContext("JSON.stringify(configurationEditorState.addedModelIdentifiers)", tuningContext)),
        ["unsaved-future-model"]);

    // Discarding restores both removed uninstalled entries under Not on this Mac.
    vm.runInContext("discardConfigurationEdits()", tuningContext);
    assert.deepEqual(
        JSON.parse(vm.runInContext("JSON.stringify(Object.keys(configurationEditorState.workingDocument.models || {}).sort())", tuningContext)),
        ["installed-chat", "stale-one", "stale-two"]);
    assert.equal(findElementsByClass(elementsById.get("tuning-list"), "tuning-list-section-label").length, 1);
});

test("should_keep_the_models_drawer_closed_until_a_model_or_default_settings_is_opened", () => {
    const { tuningContext, elementsById } = createTuningPageContext(
        baseDocument,
        [
            { id: "Alpha-4bit", servesChat: true },
            { id: "Beta-8bit", servesChat: true },
        ]
    );
    const drawer = { hidden: true };
    const backdrop = { hidden: true };
    elementsById.set("models-drawer", drawer);
    elementsById.set("models-drawer-backdrop", backdrop);
    vm.runInContext("renderTuningPage()", tuningContext);

    assert.equal(drawer.hidden, true, "drawer stays closed on initial visit to /models");
    assert.equal(backdrop.hidden, true);
    assert.deepEqual(
        findElementsByClass(elementsById.get("tuning-list"), "download-models-table-name")
            .map((nameElement) => nameElement.textContent),
        ["Alpha-4bit", "Beta-8bit"]
    );

    vm.runInContext('openModelsConfigurationDrawer("Beta-8bit")', tuningContext);
    assert.equal(drawer.hidden, false);
    assert.equal(backdrop.hidden, false);
    assert.equal(
        findElementsByClass(elementsById.get("tuning-detail"), "models-detail-title")[0].textContent,
        "Beta-8bit"
    );

    vm.runInContext("openModelsConfigurationDrawer(CONFIGURATION_ALL_MODELS_SCOPE)", tuningContext);
    assert.equal(drawer.hidden, false);
    assert.equal(
        findElementsByClass(elementsById.get("tuning-detail"), "models-drawer-eyebrow")[0].textContent,
        "DEFAULT SETTINGS"
    );
    assert.equal(
        findElementsByClass(elementsById.get("tuning-detail"), "models-detail-title")[0].textContent,
        "All models"
    );

    vm.runInContext('openModelsConfigurationDrawer("Beta-8bit"); configurationEditorState.discoveredModels = [{ id: "Alpha-4bit", servesChat: true }]; renderTuningPage();', tuningContext);
    assert.equal(drawer.hidden, true, "drawer closes if its open model is removed from disk");

    vm.runInContext("closeModelsConfigurationDrawer()", tuningContext);
    assert.equal(drawer.hidden, true);
    assert.equal(backdrop.hidden, true);
});

test("should_filter_and_sort_installed_models_in_the_full_width_table", () => {
    const savedDocument = {
        ...baseDocument,
        models: { "Beta-8bit": { generation_defaults: { temperature: 0.4 } } },
    };
    const { tuningContext, elementsById } = createTuningPageContext(
        savedDocument,
        [
            { id: "Alpha-4bit", servesChat: true },
            { id: "Beta-8bit", servesChat: true },
        ]
    );
    const renderedNames = () => findElementsByClass(elementsById.get("tuning-list"), "download-models-table-name")
        .map((nameElement) => nameElement.textContent);

    vm.runInContext('configurationEditorState.installedCustomizedOnly = true; renderTuningPage();', tuningContext);
    assert.deepEqual(renderedNames(), ["Beta-8bit"], "customized-only hides uncustomized models");

    vm.runInContext('configurationEditorState.installedCustomizedOnly = false; configurationEditorState.installedSearchQuery = "nomatch"; renderTuningPage();', tuningContext);
    assert.deepEqual(renderedNames(), []);
    assert.equal(findElementsByClass(elementsById.get("tuning-list"), "download-models-no-matches").length, 1);

    vm.runInContext('configurationEditorState.installedSearchQuery = ""; toggleInstalledModelsSort("name"); toggleInstalledModelsSort("name");', tuningContext);
    assert.deepEqual(renderedNames(), ["Beta-8bit", "Alpha-4bit"], "second click reverses alphabetical sort");
});

test("should_show_a_finder_button_on_every_installed_model_row_and_no_folder_path", () => {
    const { tuningContext, elementsById } = createTuningPageContext(
        baseDocument,
        [
            { id: "Alpha-4bit", servesChat: true },
            { id: "Hand-placed", servesChat: false },
        ]
    );
    vm.runInContext("renderTuningPage();", tuningContext);
    const tuningList = elementsById.get("tuning-list");
    const finderButtons = findElementsByClass(tuningList, "models-row-btn")
        .filter((button) => button.textContent === "Show in Finder");
    const folderPathElements = findElementsByClass(tuningList, "models-folder-path");

    assert.equal(finderButtons.length, 2, "every installed model offers Show in Finder");
    assert.equal(folderPathElements.length, 0, "the table never shows the folder path itself");
});

test("should_restore_show_in_finder_once_a_later_reveal_succeeds", async () => {
    const { tuningContext, elementsById } = createTuningPageContext(
        baseDocument,
        [{ id: "Alpha-4bit", servesChat: true }]
    );
    const revealOutcomes = [false, true];
    tuningContext.revealDownloadModelsModelInFinder = async () => revealOutcomes.shift();
    vm.runInContext("renderTuningPage();", tuningContext);
    const finderButton = findElementsByClass(elementsById.get("tuning-list"), "models-row-btn")
        .find((button) => button.textContent === "Show in Finder");
    const settleClickHandler = () => new Promise((resolve) => setImmediate(resolve));

    finderButton.click();
    await settleClickHandler();
    assert.equal(finderButton.textContent, "Could not open Finder", "a refused reveal says so");

    finderButton.click();
    await settleClickHandler();
    assert.equal(finderButton.textContent, "Show in Finder", "a later success restores the label");
});

test("should_offer_show_in_finder_in_the_drawer_for_a_model_the_catalog_does_not_list", () => {
    const { tuningContext, elementsById } = createTuningPageContext(
        baseDocument,
        [{ id: "Hand-placed", servesChat: true }]
    );
    let revealedIdentity = null;
    // The drawer gates its finder button on the reveal helper being present; the
    // tuning context does not load download-models.js, so stand in for it.
    tuningContext.revealDownloadModelsModelInFinder = async (modelIdentity) => {
        revealedIdentity = modelIdentity;
        return true;
    };
    vm.runInContext('openModelsConfigurationDrawer("Hand-placed")', tuningContext);
    const finderButton = findElementsByClass(elementsById.get("tuning-detail"), "models-detail-actions")
        .flatMap((actionsRow) => actionsRow.children)
        .find((button) => button.textContent === "Show in Finder");

    assert.ok(finderButton, "a model the catalog does not list still offers Show in Finder");
    finderButton.click();
    // The identity object is built inside the vm, so round-trip it through JSON
    // to compare it against a value from this realm.
    assert.deepEqual(JSON.parse(JSON.stringify(revealedIdentity)), { huggingfaceId: "", modelId: "Hand-placed" },
        "the drawer reveals by model ID when there is no catalog row");
});

test("should_leave_qwen4_temperature_unset_in_observatory_and_let_user_override_or_reset_it", () => {
    const modelId = "Qwen4-35B-A3B-oQ4e-vision-DFLASH2";
    const { tuningContext, elementsById } = createTuningPageContext(baseDocument, [{ id: modelId, servesChat: true }]);
    const controlsScriptPath = path.join(__dirname, "configuration-controls.js");
    vm.runInContext(fs.readFileSync(controlsScriptPath, "utf8"), tuningContext, { filename: controlsScriptPath });
    vm.runInContext(`selectConfigurationModel(${JSON.stringify(modelId)});`, tuningContext);
    const findTemperatureInput = () => findElementsByClass(elementsById.get("tuning-detail"), "configuration-input")
        .find((input) => input.attributes && input.attributes["aria-label"] === "Temperature");

    const initialInput = findTemperatureInput();
    assert.ok(initialInput, "Temperature control should render in the model drawer");
    assert.equal(initialInput.value, "", "Qwen4 Temperature starts unset so the artifact default applies");

    initialInput.value = "0.8";
    initialInput.dispatch("input");
    const workingAfterOverride = JSON.parse(vm.runInContext("JSON.stringify(configurationEditorState.workingDocument)", tuningContext));
    assert.equal(workingAfterOverride.models[modelId].generation_defaults.temperature, 0.8);

    vm.runInContext("resetSelectedConfigurationModel();", tuningContext);
    const workingAfterReset = JSON.parse(vm.runInContext("JSON.stringify(configurationEditorState.workingDocument)", tuningContext));
    assert.equal(workingAfterReset.models, undefined, "reset removes the override cleanly");
    assert.equal(findTemperatureInput().value, "", "reset returns Observatory field to unset");
});
