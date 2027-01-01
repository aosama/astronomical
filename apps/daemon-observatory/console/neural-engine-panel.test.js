const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const panelModelScriptPath = path.join(__dirname, "neural-engine-panel-model.js");
const panelScriptPath = path.join(__dirname, "neural-engine-panel.js");
const configurationModelScriptPath = path.join(__dirname, "configuration-model.js");
const panelContext = vm.createContext({});
vm.runInContext(fs.readFileSync(panelModelScriptPath, "utf8"), panelContext, { filename: panelModelScriptPath });
vm.runInContext(fs.readFileSync(panelScriptPath, "utf8"), panelContext, { filename: panelScriptPath });
vm.runInContext(fs.readFileSync(configurationModelScriptPath, "utf8"), panelContext, { filename: configurationModelScriptPath });

function call(functionName, ...functionArguments) {
    panelContext.__arguments = functionArguments;
    const returned = vm.runInContext(`${functionName}(...__arguments)`, panelContext);
    return returned === undefined ? undefined : JSON.parse(JSON.stringify(returned));
}

const GIGABYTE = 1073741824;

function statusDocument(prefillFields, totals) {
    return {
        mlx_memory_ceiling_bytes: 32 * GIGABYTE,
        neural_engine_prefill: prefillFields,
        serving_session: { neural_engine: totals || {} },
    };
}

function activePrefill(measuredSpeedPercent) {
    return {
        state: "active",
        layer_program_count: 28,
        neural_engine_tokens_per_chunk: 960,
        chunk_token_count: 2048,
        measured_memory_bytes: 15.04 * GIGABYTE,
        measured_speed_percent: measuredSpeedPercent,
    };
}

test("should_hide_the_panel_from_someone_who_left_the_neural_engine_off", () => {
    assert.equal(call("neuralEnginePanelContent", statusDocument(undefined)).isVisible, false);
    assert.equal(call("neuralEnginePanelContent", statusDocument({ state: "off" })).isVisible, false);
    assert.equal(call("neuralEnginePanelContent", {}).isVisible, false);
});

test("should_show_speed_work_and_saved_time_when_measured", () => {
    const content = call("neuralEnginePanelContent", statusDocument(activePrefill(128), {
        prompt_token_count: 98304,
        neural_engine_token_count: 45120,
        estimated_saved_ms: 42000,
    }));

    assert.equal(content.tiles.speed.value, "1.28×");
    assert.equal(content.tiles.work.value, "46%");
    assert.match(content.tiles.work.detail, /45,120 of 98,304 prompt tokens/);
    assert.equal(content.tiles.saved.value, "about 42 s");
    assert.match(content.tiles.saved.detail, /estimated, warm prompts only/);
    assert.match(content.note, /about 16 GB.*up to 47%/);
});

test("should_not_guess_at_saved_time_while_measuring", () => {
    const content = call("neuralEnginePanelContent", statusDocument(activePrefill(undefined), {
        prompt_token_count: 20480,
        neural_engine_token_count: 4800,
    }));

    assert.equal(content.tiles.speed.value, "Measuring");
    assert.equal(content.tiles.saved.value, "—");
    assert.match(content.note, /take turns/);
});

test("should_keep_time_already_saved_while_a_new_model_is_measured", () => {
    const content = call("neuralEnginePanelContent", statusDocument(activePrefill(undefined), {
        prompt_token_count: 20480,
        neural_engine_token_count: 4800,
        estimated_saved_ms: 90000,
    }));

    assert.equal(content.tiles.saved.value, "about 1 min 30 s");
});

test("should_say_none_yet_when_nothing_has_been_saved", () => {
    const content = call("neuralEnginePanelContent", statusDocument(activePrefill(128), {
        prompt_token_count: 2048,
        neural_engine_token_count: 0,
        estimated_saved_ms: 0,
    }));

    assert.equal(content.tiles.work.value, "0%");
    assert.equal(content.tiles.saved.value, "None yet");
});

test("should_explain_an_empty_work_tile_when_no_long_prompt_has_run", () => {
    const content = call("neuralEnginePanelContent", statusDocument(activePrefill(128), {}));

    assert.equal(content.tiles.work.value, "—");
    assert.match(content.tiles.work.detail, /only long prompts/);
});

test("should_name_the_ceiling_when_memory_moves_a_prompt_to_the_gpu", () => {
    const document = statusDocument(activePrefill(128), { last_chunk_placement: "gpu_memory_tight" });
    document.progress = { phase: "target" };

    assert.match(call("neuralEnginePanelContent", document).note, /16 GB wouldn't fit under your 32 GB memory ceiling/);
});

test("should_not_describe_memory_when_no_request_is_running", () => {
    const content = call("neuralEnginePanelContent", statusDocument(activePrefill(128), {
        last_chunk_placement: "gpu_memory_tight",
    }));

    assert.match(content.note, /Using about 16 GB/);
});

test("should_count_programs_while_preparing_and_show_no_tiles", () => {
    const content = call("neuralEnginePanelContent", statusDocument({
        state: "preparing", completed_program_count: 17, total_program_count: 56,
    }));

    assert.equal(content.tiles, null);
    assert.match(content.note, /Preparing programs, 17 of 56.*already serving on the GPU/);
});

test("should_say_when_built_programs_wait_for_a_pause", () => {
    const content = call("neuralEnginePanelContent", statusDocument({
        state: "preparing", completed_program_count: 56, total_program_count: 56, is_waiting_to_measure: true,
    }));

    assert.match(content.note, /56 programs built.*next pause/);
});

test("should_give_the_reason_when_the_programs_are_not_in_use", () => {
    const content = call("neuralEnginePanelContent", statusDocument({
        state: "unavailable",
        reason: "the Neural Engine ran this model at 0.90 times the speed of the GPU alone",
    }));

    assert.equal(content.tiles, null);
    assert.match(content.note, /^Not in use: the Neural Engine ran this model at 0\.90 times/);
});

test("should_round_saved_time_for_reading", () => {
    assert.equal(call("formatEstimatedSavedTime", 1), "under 1 s");
    assert.equal(call("formatEstimatedSavedTime", 999), "under 1 s");
    assert.equal(call("formatEstimatedSavedTime", 1000), "about 1 s");
    assert.equal(call("formatEstimatedSavedTime", 59000), "about 59 s");
    assert.equal(call("formatEstimatedSavedTime", 60000), "about 1 min 0 s");
    assert.equal(call("formatEstimatedSavedTime", 3600000), "about 1 h 0 min");
    assert.equal(call("formatEstimatedSavedTime", 5460000), "about 1 h 31 min");
});

test("should_label_the_current_request_with_its_engines", () => {
    const measured = activePrefill(128);
    assert.equal(call("neuralEnginePhaseSuffix", statusDocument(measured, { last_chunk_placement: "both_engines" })), " · both engines");
    assert.equal(call("neuralEnginePhaseSuffix", statusDocument(measured, { last_chunk_placement: "gpu_waking_programs" })), " · GPU");
    assert.equal(call("neuralEnginePhaseSuffix", statusDocument(measured, { last_chunk_placement: "gpu_memory_tight" })), " · GPU, memory is tight");
    assert.equal(call("neuralEnginePhaseSuffix", statusDocument(measured, {})), "");
});

test("should_hold_one_label_while_the_engines_are_compared", () => {
    const measuring = activePrefill(undefined);
    assert.equal(call("neuralEnginePhaseSuffix", statusDocument(measuring, { last_chunk_placement: "both_engines" })), " · comparing engines");
    assert.equal(call("neuralEnginePhaseSuffix", statusDocument(measuring, { last_chunk_placement: "gpu_while_comparing" })), " · comparing engines");
});

test("should_add_no_label_when_the_neural_engine_is_off", () => {
    assert.equal(call("neuralEnginePhaseSuffix", statusDocument(undefined)), "");
    assert.equal(call("neuralEnginePhaseSuffix", statusDocument({ state: "off" })), "");
    assert.equal(call("neuralEnginePhaseSuffix", statusDocument({ state: "unavailable", reason: "x" })), " · GPU");
});

test("should_never_write_markup_from_status_values", () => {
    const panelScript = fs.readFileSync(panelScriptPath, "utf8");
    assert.equal(panelScript.includes("innerHTML"), false);
    assert.equal(panelScript.includes("insertAdjacentHTML"), false);
});

function pureAnePrefill() {
    return {
        state: "active",
        layer_program_count: 24,
        neural_engine_tokens_per_chunk: 128,
        chunk_token_count: 128,
        measured_memory_bytes: 2.62 * GIGABYTE,
        measured_speed_percent: null,
    };
}

test("should_present_pure_ane_models_without_hybrid_gpu_comparison_copy", () => {
    const content = call("neuralEnginePanelContent", statusDocument(pureAnePrefill(), {
        prompt_token_count: 8192,
        neural_engine_token_count: 8192,
    }));

    assert.equal(content.isVisible, true);
    assert.equal(content.tiles.speed.value, "Pure ANE");
    assert.match(content.tiles.speed.detail, /100% Neural Engine, 0% GPU/);
    assert.equal(content.tiles.work.value, "100%");
    assert.equal(content.tiles.saved.value, "0% GPU");
    assert.match(content.note, /about 3 GB of memory on the Apple Neural Engine.*GPU stays completely free/);
    assert.equal(call("neuralEnginePhaseSuffix", statusDocument(pureAnePrefill(), {})), " · Neural Engine");
});

test("should_explain_empty_work_tile_for_pure_ane_before_first_prompt", () => {
    const content = call("neuralEnginePanelContent", statusDocument(pureAnePrefill(), {}));

    assert.equal(content.tiles.work.value, "—");
    assert.match(content.tiles.work.detail, /every prompt runs on Neural Engine/);
});

test("should_not_treat_zero_chunk_token_count_as_pure_ane", () => {
    const degeneratePrefill = { ...pureAnePrefill(), neural_engine_tokens_per_chunk: 0, chunk_token_count: 0 };
    const content = call("neuralEnginePanelContent", statusDocument(degeneratePrefill, {}));

    assert.equal(content.tiles.speed.value, "Measuring");
    assert.equal(call("neuralEnginePhaseSuffix", statusDocument(degeneratePrefill, {})), " · comparing engines");
});

function hybridAneVision(overrides = {}) {
    return {
        layer_count: 27,
        weight_encoding: "fp16",
        patch_buckets: [256, 576, 1024, 2304, 4096],
        gpu_memory_saved_bytes: 893142496,
        state: "ready",
        loaded_bucket_count: 0,
        images_encoded_count: 0,
        visual_tokens_encoded_count: 0,
        total_encode_ms: 0,
        ...overrides,
    };
}

test("should_showcase_hybrid_ane_vision_on_overview_even_when_ane_prefill_is_off", () => {
    const content = call("neuralEnginePanelContent", {
        mlx_memory_ceiling_bytes: 36 * GIGABYTE,
        last_reply_generation_tok_per_second: 92.4,
        expert_residency: { total_layer_count: 40 },
        draft_model: { state: "drafting" },
        astro_ssd_prompt_cache: { active: true, hits: 5 },
        neural_engine_prefill: { state: "off" },
        neural_engine_vision: hybridAneVision({
            images_encoded_count: 3,
            visual_tokens_encoded_count: 3072,
            total_encode_ms: 93,
            last_encode_ms: 29,
            last_bucket_patches: 1024,
            last_visual_token_count: 256,
        }),
    });

    assert.equal(content.isVisible, true);
    assert.equal(content.mode, "vision");
    assert.equal(content.isLive, false);
    assert.equal(content.statusBadge, "Vision · 0 MB idle");
    assert.equal(content.triSilicon.ane.primary, "Vision (FP16)");
    assert.equal(content.triSilicon.gpu.primary, "92 tok/s");
    assert.equal(content.triSilicon.ssd.primary, "5 cache hits");
    assert.equal(content.tiles.speed.value, "29 ms");
    assert.equal(content.tiles.work.value, "3 images");
    assert.equal(content.tiles.saved.value, "0.83 GB");
    assert.equal(content.buckets.find((bucket) => bucket.patchCount === 1024).state, "last-used");
});

test("should_mark_active_bucket_and_live_state_in_under_the_hood_ane_panel", () => {
    const active = call("underTheHoodNeuralEngineContent", {
        activity: "prompt_processing",
        progress: { phase: "encoding_images" },
        neural_engine_vision: hybridAneVision({
            state: "encoding",
            active_bucket_patches: 4096,
            loaded_bucket_count: 1,
        }),
    });

    assert.equal(active.isVisible, true);
    assert.equal(active.isLive, true);
    assert.equal(active.layerCount, 27);
    assert.equal(active.showsMergerChip, true);
    assert.equal(active.buckets.find((bucket) => bucket.patchCount === 4096).state, "active");
    assert.equal(active.facts[0].value, "0.83 GB");
    assert.equal(active.facts[3].value, "1 loaded");

    const compilingOverview = call("neuralEnginePanelContent", {
        activity: "prompt_processing",
        progress: { phase: "encoding_images" },
        neural_engine_vision: hybridAneVision({
            state: "compiling",
            active_bucket_patches: 4096,
            loaded_bucket_count: 0,
        }),
    });
    assert.equal(compilingOverview.statusBadge, "Compiling · 4,096p");
    assert.equal(compilingOverview.triSilicon.ane.detail, "First-time ANE bucket compile (cached after)");
    assert.match(compilingOverview.note, /4,096-patch/);

    assert.equal(call("underTheHoodNeuralEngineContent", { neural_engine_prefill: { state: "off" } }).isVisible, false);
});

function mixerOutThermalOffload(overrides = {}) {
    return {
        state: "thermal_offload",
        slice_name: "mixer_out",
        layer_count: 40,
        loaded_layer_count: 40,
        tile_token_count: 512,
        weight_encoding: "pre_scaled_w8a8",
        prefill_flops_share_percent: 12,
        weight_payload_bytes: 335544320,
        offloaded_tokens_count: 4608,
        total_ane_predict_ms: 158,
        ...overrides,
    };
}

test("should_showcase_combined_vision_and_thermal_offload_and_standalone_thermal_offload", () => {
    const combined = call("neuralEnginePanelContent", {
        mlx_memory_ceiling_bytes: 36 * GIGABYTE,
        last_reply_generation_tok_per_second: 91.2,
        expert_residency: { total_layer_count: 40 },
        draft_model: { state: "drafting" },
        astro_ssd_prompt_cache: { active: true, hits: 2 },
        neural_engine_vision: hybridAneVision(),
        neural_engine_prefill: mixerOutThermalOffload(),
    });
    assert.equal(combined.isVisible, true);
    assert.equal(combined.mode, "vision_and_thermal_offload");
    assert.equal(combined.statusBadge, "Vision + Prompt offload");
    assert.equal(combined.triSilicon.ane.primary, "Vision + Prompt offload");
    assert.equal(combined.tiles.speed.value, "4,608 tok");
    assert.equal(combined.buckets.length, 5);

    const standalone = call("neuralEnginePanelContent", {
        activity: "prompt_processing",
        neural_engine_prefill: mixerOutThermalOffload({ offloaded_tokens_count: 0, total_ane_predict_ms: 0 }),
    });
    assert.equal(standalone.isVisible, true);
    assert.equal(standalone.mode, "thermal_offload");
    assert.equal(standalone.isLive, true);
    assert.equal(standalone.statusBadge, "Thermal offload · live");
    assert.equal(standalone.triSilicon.ane.primary, "Thermal offload (Pre-Scaled W8A8)");
    assert.equal(standalone.tiles.speed.value, "12% math");
    assert.equal(standalone.tiles.work.value, "Ready");

    const uthStandalone = call("underTheHoodNeuralEngineContent", {
        neural_engine_prefill: mixerOutThermalOffload(),
    });
    assert.equal(uthStandalone.isVisible, true);
    assert.equal(uthStandalone.layerCount, 40);
    assert.equal(uthStandalone.showsMergerChip, false);
    assert.equal(uthStandalone.facts[0].value, "0.31 GB");
    assert.equal(uthStandalone.facts[2].value, "4,608");

    assert.equal(
        call("neuralEnginePhaseSuffix", { neural_engine_prefill: mixerOutThermalOffload() }),
        " · GPU + Neural Engine (thermal offload)",
    );

    assert.equal(combined.thermalOffloadControl.isEnabled, true);
    assert.equal(combined.thermalOffloadControl.title, "Apple Neural Engine");
    assert.equal(standalone.thermalOffloadControl.isEnabled, true);
    assert.equal(uthStandalone.thermalOffloadControl.isEnabled, true);

    const disabledHybrid = call("neuralEnginePanelContent", {
        loaded_model_supports_neural_engine_thermal_offload: true,
        neural_engine_prefill_mode: "off",
        neural_engine_prefill: { state: "off" },
    });
    assert.equal(disabledHybrid.isVisible, true);
    assert.equal(disabledHybrid.mode, "thermal_offload_off");
    assert.equal(disabledHybrid.thermalOffloadControl.isEnabled, false);

    const uthDisabledHybrid = call("underTheHoodNeuralEngineContent", {
        loaded_model_supports_neural_engine_thermal_offload: true,
        neural_engine_prefill_mode: "off",
        neural_engine_prefill: { state: "off" },
    });
    assert.equal(uthDisabledHybrid.isVisible, true);
    assert.equal(uthDisabledHybrid.thermalOffloadControl.isEnabled, false);

    // Phase 3 concurrent overlap with vision + single binary ON/OFF control (#3684).
    const concurrentOverlap = {
        state: "concurrent_overlap",
        slice_name: "shared_expert+in_proj_z",
        layer_count: 70,
        loaded_layer_count: 70,
        tile_token_count: 512,
        weight_encoding: "fp16+pre_scaled_w8a8",
        prefill_flops_share_percent: 14,
        weight_payload_bytes: 471859200,
        offloaded_tokens_count: 4096,
        total_ane_predict_ms: 165,
    };
    const combinedOverlap = call("neuralEnginePanelContent", {
        mlx_memory_ceiling_bytes: 36 * GIGABYTE,
        neural_engine_prefill_mode: "on",
        loaded_model_supports_neural_engine_thermal_offload: true,
        neural_engine_vision: hybridAneVision(),
        neural_engine_prefill: concurrentOverlap,
    });
    assert.equal(combinedOverlap.mode, "vision_and_concurrent_overlap");
    assert.equal(combinedOverlap.statusBadge, "Vision + Prompt overlap");
    assert.equal(combinedOverlap.thermalOffloadControl.isEnabled, true);
    assert.equal(combinedOverlap.thermalOffloadControl.title, "Apple Neural Engine");
    assert.equal(combinedOverlap.tiles.speed.value, "4,096 tok");
    assert.equal(
        call("neuralEnginePhaseSuffix", { neural_engine_prefill: concurrentOverlap }),
        " · GPU + Neural Engine (concurrent overlap)",
    );

    const standaloneOverlapUth = call("underTheHoodNeuralEngineContent", {
        neural_engine_prefill_mode: "on",
        loaded_model_supports_neural_engine_thermal_offload: true,
        neural_engine_prefill: concurrentOverlap,
    });
    assert.equal(standaloneOverlapUth.isVisible, true);
    assert.equal(standaloneOverlapUth.statusBadge, "Shared + Gate · Concurrent Overlap");
    assert.equal(standaloneOverlapUth.thermalOffloadControl.isEnabled, true);

    // Hybrid vision with unavailable prefill keeps vision intact and surfaces the reason (#3684).
    const visionUnavailable = call("neuralEnginePanelContent", {
        mlx_memory_ceiling_bytes: 36 * GIGABYTE,
        neural_engine_prefill_mode: "on",
        loaded_model_supports_neural_engine_thermal_offload: true,
        neural_engine_vision: hybridAneVision(),
        neural_engine_prefill: { state: "unavailable", reason: "insufficient memory headroom" },
    });
    assert.equal(visionUnavailable.isVisible, true);
    assert.equal(visionUnavailable.statusBadge, "Vision only · prefill unavailable");
    assert.equal(visionUnavailable.buckets.length, 5);
    assert.match(visionUnavailable.note, /insufficient memory headroom/);
    assert.match(visionUnavailable.thermalOffloadControl.detail, /insufficient memory headroom/);

    const uthVisionUnavailable = call("underTheHoodNeuralEngineContent", {
        neural_engine_prefill_mode: "on",
        loaded_model_supports_neural_engine_thermal_offload: true,
        neural_engine_vision: hybridAneVision(),
        neural_engine_prefill: { state: "unavailable", reason: "insufficient memory headroom" },
    });
    assert.equal(uthVisionUnavailable.statusBadge, "Vision only · prefill unavailable");
    assert.match(uthVisionUnavailable.summary, /insufficient memory headroom/);

    assert.match(call("neuralEnginePrefillStatusMessage", concurrentOverlap),
        /Concurrent overlap active: 70 Shared Expert \+ Gate layers.*14% of prompt math.*0\.44 GB.*4,096 prompt tokens processed/);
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
    assert.match(call("neuralEnginePrefillStatusMessage", {
        state: "thermal_offload",
        layer_count: 40,
        tile_token_count: 512,
        prefill_flops_share_percent: 12,
        weight_payload_bytes: 335544320,
        offloaded_tokens_count: 4608,
        total_ane_predict_ms: 158,
    }), /Thermal offload active: 40 Mixer OUT layers.*12% of prompt math.*0\.31 GB.*4,608 prompt tokens offloaded/);
});

test("should_skip_rebuilding_bucket_and_layer_dom_when_repeated_status_polls_are_unchanged", () => {
    const elementsById = {};
    const replaceCounts = {};
    const makeElement = (tagName, id = "") => ({
        tagName,
        id,
        className: "",
        dataset: {},
        hidden: false,
        textContent: "",
        title: "",
        style: { setProperty() {} },
        children: [],
        replaceChildren(...nodes) {
            if (this.id) { replaceCounts[this.id] = (replaceCounts[this.id] || 0) + 1; }
            this.children = nodes;
        }
    });
    panelContext.document = {
        getElementById(elementId) {
            if (!elementsById[elementId]) { elementsById[elementId] = makeElement("div", elementId); }
            return elementsById[elementId];
        },
        createElement(tagName) { return makeElement(tagName); }
    };
    const makeVisionStatus = (visionState, activeBucketPatches) => ({
        ready_model_id: "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
        neural_engine_vision: {
            layer_count: 27,
            gpu_memory_saved_bytes: 893_142_496,
            state: visionState,
            images_encoded_count: 1,
            last_encode_ms: 42,
            patch_buckets: [256, 576],
            active_bucket_patches: activeBucketPatches,
            last_bucket_patches: 256
        }
    });

    call("renderNeuralEnginePanel", makeVisionStatus("ready", null));
    call("renderUnderTheHoodNeuralEngine", makeVisionStatus("ready", null));
    assert.equal(replaceCounts["neural-engine-overview-bucket-list"], 1);
    assert.equal(replaceCounts["uth-ane-layer-strip"], 1);
    assert.equal(replaceCounts["uth-ane-bucket-grid"], 1);

    // Repeated unchanged status poll must not replace bucket or layer nodes.
    call("renderNeuralEnginePanel", makeVisionStatus("ready", null));
    call("renderUnderTheHoodNeuralEngine", makeVisionStatus("ready", null));
    assert.equal(replaceCounts["neural-engine-overview-bucket-list"], 1);
    assert.equal(replaceCounts["uth-ane-layer-strip"], 1);
    assert.equal(replaceCounts["uth-ane-bucket-grid"], 1);

    // Genuine bucket state change rebuilds buckets only, leaving layers intact.
    call("renderNeuralEnginePanel", makeVisionStatus("encoding", 576));
    call("renderUnderTheHoodNeuralEngine", makeVisionStatus("encoding", 576));
    assert.equal(replaceCounts["neural-engine-overview-bucket-list"], 2);
    assert.equal(replaceCounts["uth-ane-layer-strip"], 1);
    assert.equal(replaceCounts["uth-ane-bucket-grid"], 2);

    // Boundary: empty status hides panels without rebuilding buckets.
    call("renderNeuralEnginePanel", {});
    call("renderUnderTheHoodNeuralEngine", {});
    assert.equal(elementsById["neural-engine-panel"].hidden, true);
    assert.equal(elementsById["under-the-hood-ane-panel"].hidden, true);
    assert.equal(replaceCounts["neural-engine-overview-bucket-list"], 2);
});

test("should_not_show_stale_decode_speed_on_gpu_card_during_prompt_processing_or_vision_encode", () => {
    const overlapPrefill = call("neuralEnginePanelContent", {
        activity: "prompt_processing",
        last_reply_generation_tok_per_second: 56,
        serving_session: { average_generation_tok_per_second: 56 },
        expert_residency: { total_layer_count: 40 },
        draft_model: { state: "drafting" },
        neural_engine_vision: hybridAneVision({ state: "ready" }),
        neural_engine_prefill: {
            state: "concurrent_overlap",
            slice_name: "shared_expert+in_proj_z",
            layer_count: 80,
            loaded_layer_count: 80,
            tile_token_count: 512,
            weight_encoding: "fp16+pre_scaled_w8a8",
            prefill_flops_share_percent: 17,
            weight_payload_bytes: 587_984_475,
        },
    });
    assert.equal(overlapPrefill.triSilicon.gpu.primary, "Parallel with ANE");
    assert.ok(!overlapPrefill.triSilicon.gpu.primary.includes("56"));

    const compilingVision = call("neuralEnginePanelContent", {
        activity: "prompt_processing",
        progress: { phase: "encoding_images" },
        last_reply_generation_tok_per_second: 56,
        neural_engine_vision: hybridAneVision({ state: "compiling", active_bucket_patches: 4096 }),
    });
    assert.equal(compilingVision.triSilicon.gpu.primary, "Free during compile");

    const pipelinedVision = call("neuralEnginePanelContent", {
        activity: "prompt_processing",
        progress: { phase: "target", processed_tokens: 68_205, total_tokens: 269_656, elapsed_ms: 64_600 },
        last_reply_generation_tok_per_second: 56,
        expert_residency: { total_layer_count: 40 },
        draft_model: { state: "drafting" },
        neural_engine_vision: hybridAneVision({
            state: "encoding",
            active_bucket_patches: 2304,
            images_encoded_count: 14,
            patch_buckets: [1024, 2304, 4096],
        }),
    });
    assert.equal(pipelinedVision.triSilicon.gpu.primary, "Parallel with ANE vision");
    assert.match(pipelinedVision.triSilicon.ane.detail, /Pipelined with GPU prefill · 14 encoded/);
});
