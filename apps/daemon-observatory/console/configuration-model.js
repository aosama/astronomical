// Astronomical Observatory configuration model: the pure rules behind the
// Settings and Tuning pages. The pages are generated from the bundled JSON Schema, so a
// setting added to the schema appears here without a page change. Nothing in this
// file touches the document or the network, which is what keeps it testable.

const CONFIGURATION_LABEL_ACRONYMS = new Set(["mlx", "ssd", "kv", "moe", "mlp", "gb", "id"]);
const CONFIGURATION_APPLY_MODE_DESCRIPTIONS = {
    "live": "Applies immediately",
    "next-request": "Applies to the next request",
    "model-reload": "Applies when the model next loads",
    "worker-replacement": "Restarts the inference worker",
    "application-restart": "Needs an app restart",
};

function configurationSettingLabel(settingKey) {
    const words = settingKey.split("_").filter((word) => word.length > 0);
    return words
        .map((word, wordIndex) => {
            if (CONFIGURATION_LABEL_ACRONYMS.has(word)) { return word.toUpperCase(); }
            if (wordIndex === 0) { return word.charAt(0).toUpperCase() + word.slice(1); }
            return word;
        })
        .join(" ");
}

function resolveConfigurationSchemaNode(schema, schemaNode) {
    if (schemaNode && typeof schemaNode.$ref === "string") {
        const definitionName = schemaNode.$ref.replace("#/$defs/", "");
        return schema.$defs[definitionName];
    }
    return schemaNode;
}

function configurationSettingKind(schemaNode) {
    if (Array.isArray(schemaNode.enum)) { return "enum"; }
    if (Array.isArray(schemaNode.anyOf)) {
        const hasNull = schemaNode.anyOf.some((choice) => choice.type === "null");
        const integerChoice = schemaNode.anyOf.find((choice) => choice.type === "integer");
        return hasNull && integerChoice ? "nullable_integer" : "unsupported";
    }
    if (schemaNode.type === "array") { return "string_list"; }
    return schemaNode.type || "unsupported";
}

// Bounds for a nullable integer live on its integer choice, not the node itself.
function configurationNumericBounds(schemaNode) {
    const boundedNode = Array.isArray(schemaNode.anyOf)
        ? schemaNode.anyOf.find((choice) => choice.type === "integer") || schemaNode
        : schemaNode;
    return { minimum: boundedNode.minimum, maximum: boundedNode.maximum };
}

// One editable leaf, or a nested group of them. Constants such as `$schema` are
// not settings: changing one could only make the document invalid.
function configurationSettingDescriptors(schema, objectNode, parentPath) {
    const resolvedObject = resolveConfigurationSchemaNode(schema, objectNode);
    const requiredKeys = resolvedObject.required || [];
    const descriptors = [];
    for (const [settingKey, rawNode] of Object.entries(resolvedObject.properties || {})) {
        const schemaNode = resolveConfigurationSchemaNode(schema, rawNode);
        if (Object.prototype.hasOwnProperty.call(schemaNode, "const")) { continue; }
        const path = parentPath.concat(settingKey);
        const shared = {
            key: settingKey,
            path,
            // The schema's own title is the friendly label; the key is only the fallback
            // for a setting added without one.
            label: schemaNode.title || configurationSettingLabel(settingKey),
            description: schemaNode.description || "",
            isRequired: requiredKeys.includes(settingKey),
        };
        if (schemaNode.type === "object" && schemaNode.additionalProperties
            && typeof schemaNode.additionalProperties === "object") {
            descriptors.push({ ...shared, kind: "keyed_objects",
                entryNode: schemaNode.additionalProperties });
        } else if (schemaNode.type === "object") {
            descriptors.push({ ...shared, kind: "group",
                children: configurationSettingDescriptors(schema, schemaNode, path) });
        } else {
            descriptors.push({ ...shared,
                kind: configurationSettingKind(schemaNode),
                defaultValue: schemaNode.default,
                enumValues: schemaNode.enum,
                enumLabels: schemaNode["x-astronomical-enum-labels"],
                applyMode: schemaNode["x-astronomical-apply-mode"],
                unit: schemaNode["x-astronomical-unit"],
                pattern: schemaNode.pattern,
                choices: schemaNode["x-astronomical-choices"],
                builtinDefault: schemaNode["x-astronomical-builtin-default"],
                instanceFolderDefault: schemaNode["x-astronomical-instance-folder-default"],
                unsetText: schemaNode["x-astronomical-unset-text"],
                // Written for someone new to the app; the description stays exact for
                // the schema's other readers.
                explanation: schemaNode["x-astronomical-explanation"],
                // Advice short enough to show under the setting itself, without opening it.
                advice: schemaNode["x-astronomical-advice"],
                ...configurationNumericBounds(schemaNode) });
        }
    }
    return descriptors;
}

function configurationApplyModeDescription(applyMode) {
    return CONFIGURATION_APPLY_MODE_DESCRIPTIONS[applyMode] || "";
}

function configurationEnumOptionLabel(descriptor, enumValue) {
    if (descriptor && descriptor.enumLabels && Object.prototype.hasOwnProperty.call(descriptor.enumLabels, enumValue)) {
        return descriptor.enumLabels[enumValue];
    }
    return enumValue;
}

function cloneConfigurationDocument(configurationDocument) {
    return JSON.parse(JSON.stringify(configurationDocument));
}

function configurationValueAtPath(configurationDocument, path) {
    let currentValue = configurationDocument;
    for (const pathKey of path) {
        if (currentValue === null || typeof currentValue !== "object") { return undefined; }
        currentValue = currentValue[pathKey];
    }
    return currentValue;
}

function configurationHasValueAtPath(configurationDocument, path) {
    return configurationValueAtPath(configurationDocument, path) !== undefined;
}

function withConfigurationValue(configurationDocument, path, value) {
    const updatedDocument = cloneConfigurationDocument(configurationDocument);
    let currentObject = updatedDocument;
    for (const pathKey of path.slice(0, -1)) {
        if (currentObject[pathKey] === null || typeof currentObject[pathKey] !== "object") {
            currentObject[pathKey] = {};
        }
        currentObject = currentObject[pathKey];
    }
    currentObject[path[path.length - 1]] = value;
    return updatedDocument;
}

// Removing a setting returns it to its default. Parents left empty go too, because
// `"chunking": {}` says nothing, except the one object the format requires.
function withoutConfigurationValue(configurationDocument, path) {
    const updatedDocument = cloneConfigurationDocument(configurationDocument);
    const parentPath = path.slice(0, -1);
    const parentObject = configurationValueAtPath(updatedDocument, parentPath);
    if (parentObject === null || typeof parentObject !== "object") { return updatedDocument; }
    delete parentObject[path[path.length - 1]];
    const isRequiredObject = parentPath.length === 1 && parentPath[0] === "runtime";
    if (parentPath.length > 0 && !isRequiredObject && Object.keys(parentObject).length === 0) {
        return withoutConfigurationValue(updatedDocument, parentPath);
    }
    return updatedDocument;
}

function configurationDocumentsAreEqual(firstDocument, secondDocument) {
    return canonicalConfigurationJson(firstDocument) === canonicalConfigurationJson(secondDocument);
}

// Member order means nothing in this format, so it must not read as an edit.
function canonicalConfigurationJson(configurationValue) {
    if (Array.isArray(configurationValue)) {
        return `[${configurationValue.map(canonicalConfigurationJson).join(",")}]`;
    }
    if (configurationValue !== null && typeof configurationValue === "object") {
        const members = Object.keys(configurationValue).sort().map((memberKey) =>
            `${JSON.stringify(memberKey)}:${canonicalConfigurationJson(configurationValue[memberKey])}`);
        return `{${members.join(",")}}`;
    }
    return JSON.stringify(configurationValue);
}

function configurationBoundsMessage(descriptor, parsedNumber) {
    if (descriptor.minimum !== undefined && parsedNumber < descriptor.minimum) {
        return `Must be at least ${descriptor.minimum}`;
    }
    if (descriptor.maximum !== undefined && parsedNumber > descriptor.maximum) {
        return `Must be at most ${descriptor.maximum}`;
    }
    return "";
}

// A quick answer while typing. The daemon's validation on save stays the authority,
// because some rules cross settings or depend on the models it discovered.
function parseConfigurationInput(descriptor, rawText) {
    const trimmedText = String(rawText).trim();
    if (descriptor.kind === "string" || descriptor.kind === "enum") {
        if (trimmedText.length === 0) { return { isValid: false, message: "Enter a value" }; }
        // The only pattern the format uses is "starts with /", so the message can say so.
        if (descriptor.pattern && !new RegExp(descriptor.pattern).test(trimmedText)) {
            return { isValid: false, message: "Enter a full path that starts with /" };
        }
        return { isValid: true, value: trimmedText };
    }
    if (descriptor.kind === "nullable_integer" && trimmedText.toLowerCase() === "null") {
        return { isValid: true, value: null };
    }
    if (trimmedText.length === 0) { return { isValid: false, message: "Enter a number" }; }
    const parsedNumber = Number(trimmedText);
    if (!Number.isFinite(parsedNumber)) { return { isValid: false, message: "Enter a number" }; }
    const needsWholeNumber = descriptor.kind === "integer" || descriptor.kind === "nullable_integer";
    if (needsWholeNumber && !Number.isInteger(parsedNumber)) {
        return { isValid: false, message: "Enter a whole number" };
    }
    const boundsMessage = configurationBoundsMessage(descriptor, parsedNumber);
    if (boundsMessage) { return { isValid: false, message: boundsMessage }; }
    return { isValid: true, value: parsedNumber };
}

// The save itself and applying it are separate outcomes: a valid file stays saved
// even when a running generation or a restart delays when it takes effect.
function configurationSaveOutcomeMessage(saveOutcome) {
    const reload = saveOutcome.reload || {};
    if (saveOutcome.reload_http_status === 409) {
        return { tone: "progress",
            text: "Saved. It applies once the current request finishes; press Apply then." };
    }
    if (reload.rest_api_restart_required) {
        const restartFields = (reload.restart_required_fields || []).join(", ");
        return { tone: "progress",
            text: `Saved. Restart the app to apply: ${restartFields}.` };
    }
    if (saveOutcome.reload_http_status >= 400) {
        return { tone: "error",
            text: `Saved, but it could not be applied: ${reload.message || "see local diagnostics"}.` };
    }
    return { tone: "success", text: "Saved and applied." };
}

function neuralEngineSliceDisplayName(sliceName) {
    if (sliceName === "attn_in+shared_expert") { return "Attention-IN + Shared Expert"; }
    if (sliceName === "attn_in") { return "Attention-IN"; }
    if (sliceName === "shared_expert+in_proj_z") { return "Shared Expert + Gate"; }
    if (sliceName === "shared_expert") { return "Shared Expert"; }
    return "Mixer OUT";
}

function neuralEnginePrefillStatusMessage(neuralEnginePrefill) {
    if (!neuralEnginePrefill) { return "Off for the loaded model, or no model is loaded."; }
    if (neuralEnginePrefill.state === "active") {
        const memoryGigabytes = neuralEnginePrefill.measured_memory_bytes / 1073741824;
        return `Active: ${neuralEnginePrefill.neural_engine_tokens_per_chunk} of every `
            + `${neuralEnginePrefill.chunk_token_count} prompt tokens run on the Neural Engine, across `
            + `${neuralEnginePrefill.layer_program_count} layers, using about `
            + `${Math.ceil(memoryGigabytes)} GB. `
            + (neuralEnginePrefill.measured_speed_percent
                ? `Measured ${(neuralEnginePrefill.measured_speed_percent / 100).toFixed(2)} times the speed of the GPU alone.`
                : "Comparing with the GPU alone during long prompts.");
    }
    if (neuralEnginePrefill.state === "preparing" && neuralEnginePrefill.is_waiting_to_measure) {
        return `${neuralEnginePrefill.total_program_count} programs built. Their memory is measured at the next pause in requests, `
            + "and the model serves on the GPU until then.";
    }
    if (neuralEnginePrefill.state === "preparing") {
        return `Preparing: ${neuralEnginePrefill.completed_program_count} of `
            + `${neuralEnginePrefill.total_program_count} programs ready. The model serves on the GPU until then.`;
    }
    if (neuralEnginePrefill.state === "thermal_offload" || neuralEnginePrefill.state === "concurrent_overlap") {
        const isOverlap = neuralEnginePrefill.state === "concurrent_overlap";
        const sizeGb = ((neuralEnginePrefill.weight_payload_bytes || 0) / 1073741824).toFixed(2);
        const tokens = neuralEnginePrefill.offloaded_tokens_count || 0;
        const predictMs = neuralEnginePrefill.total_ane_predict_ms || 0;
        const sliceName = neuralEngineSliceDisplayName(neuralEnginePrefill.slice_name);
        const progress = tokens > 0
            ? `${tokens.toLocaleString("en-US")} prompt tokens ${isOverlap ? "processed" : "offloaded"} (${predictMs.toLocaleString("en-US")} ms on the Neural Engine).`
            : `Ready for prompts of ${neuralEnginePrefill.tile_token_count || 512}+ tokens.`;
        if (isOverlap) {
            return `Concurrent overlap active: ${neuralEnginePrefill.layer_count || 0} ${sliceName} layers `
                + `(${neuralEnginePrefill.prefill_flops_share_percent || 0}% of prompt math, ${sizeGb} GB at `
                + `${neuralEnginePrefill.tile_token_count || 512}-token tiles) run on the Apple Neural Engine in parallel with the GPU. `
                + progress;
        }
        return `Thermal offload active: ${neuralEnginePrefill.layer_count || 0} ${sliceName} layers `
            + `(${neuralEnginePrefill.prefill_flops_share_percent || 0}% of prompt math, ${sizeGb} GB at `
            + `${neuralEnginePrefill.tile_token_count || 512}-token tiles) run on the Apple Neural Engine while the GPU rests. `
            + progress;
    }
    if (neuralEnginePrefill.state === "unavailable") {
        return `Enabled but not running: ${neuralEnginePrefill.reason}.`;
    }
    return "Off for the loaded model.";
}

// The words for what the loaded model's prompt chunk is and what decided it. A model
// that sent no report (none loaded, or an engine that settles no chunk) gets nothing.
const PROMPT_CHUNK_REASON_WORDS = {
    configured: "the size set here",
    expert_model_on_m5_or_newer: "Automatic picked it because this model has experts and this Mac has an M5 chip or newer",
    model_without_experts: "Automatic picked it because a larger size does not speed up models without experts",
    gpu_older_than_m5: "Automatic picked it because a larger size has only been measured faster on an M5 chip or newer",
    cpu_build: "Automatic picked it because this build runs models on the CPU",
};

function promptProcessingChunkStatusMessage(promptProcessingChunk) {
    if (!promptProcessingChunk) { return ""; }
    const chunkTokens = promptProcessingChunk.chunk_tokens.toLocaleString("en-US");
    if (promptProcessingChunk.reason === "ssd_streaming") {
        return `Not in use now: part of this model is read from the SSD, so prompts are read `
            + `${chunkTokens} tokens at a time, the SSD streaming size.`;
    }
    const reasonWords = PROMPT_CHUNK_REASON_WORDS[promptProcessingChunk.reason] || "the engine picked it";
    return `In use now: ${chunkTokens} tokens, ${reasonWords}.`;
}

// Settings edited by their own live control on the Settings page. Their generic
// control is left out so the page offers one place to change each of them.
const CONFIGURATION_PATHS_WITH_DEDICATED_CONTROLS = ["runtime.maximum_mlx_memory_gb"];

function hasDedicatedConfigurationControl(descriptor) {
    return CONFIGURATION_PATHS_WITH_DEDICATED_CONTROLS.includes(descriptor.path.join("."));
}
