// Overview tests: the status band in the work's own units, the memory split,
// only the model facts that apply, the session tiles, and that nothing keeps
// describing a model after it unloads.

const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");

const { createConsoleContext, attachRecordingElements } = require("./console-test-support.js");

function evaluate(scriptContext, expressionText, inputs = {}) {
    Object.assign(scriptContext, inputs);
    return JSON.parse(JSON.stringify(vm.runInContext(expressionText, scriptContext)));
}

test("should_show_the_output_ceiling_as_a_limit_while_generating", () => {
    const nowPresentation = evaluate(createConsoleContext(), "overviewNowPresentation(statusForTest)", {
        statusForTest: { ready_model_id: "chat-model", progress: { phase: "generation", processed_tokens: 312, total_tokens: 65535, elapsed_ms: 7600 } }
    });

    assert.equal(nowPresentation.state, "working");
    assert.equal(nowPresentation.stateLabel, "Generating");
    assert.equal(nowPresentation.detail, "312 tokens written · up to 65,535 · 41 tok/s · 7.6 s");
    assert.equal(nowPresentation.fillPercent, 0, "a ceiling is not a target, so no bar");
});

test("should_omit_the_output_ceiling_when_generation_is_unbounded", () => {
    const nowPresentation = evaluate(createConsoleContext(), "overviewNowPresentation(statusForTest)", {
        statusForTest: { ready_model_id: "chat-model", progress: { phase: "generation", processed_tokens: 312, total_tokens: 0, elapsed_ms: 7600 } }
    });

    assert.equal(nowPresentation.state, "working");
    assert.equal(nowPresentation.stateLabel, "Generating");
    assert.equal(nowPresentation.detail, "312 tokens written · 41 tok/s · 7.6 s");
    assert.equal(nowPresentation.fillPercent, 0);
});

test("should_count_prompt_tokens_read_and_clamp_the_bar_while_reading_the_prompt", () => {
    const scriptContext = createConsoleContext();
    scriptContext.neuralEnginePhaseSuffix = () => " · GPU";
    const nowPresentation = evaluate(scriptContext, "overviewNowPresentation(statusForTest)", {
        statusForTest: { ready_model_id: "chat-model", progress: { phase: "target", processed_tokens: 12000, total_tokens: 10000, elapsed_ms: 2000 } }
    });

    assert.equal(nowPresentation.stateLabel, "Reading prompt · GPU");
    assert.equal(nowPresentation.detail, "12,000 of 10,000 prompt tokens read · 6000 tok/s · 2.0 s");
    assert.equal(nowPresentation.fillPercent, 100);
});

test("should_follow_layers_and_show_the_prompt_length_while_it_is_read_layer_by_layer", () => {
    const scriptContext = createConsoleContext();
    scriptContext.neuralEnginePhaseSuffix = () => "";
    const nowPresentation = evaluate(scriptContext, "overviewNowPresentation(statusForTest)", {
        statusForTest: { ready_model_id: "chat-model", progress: { phase: "target", processed_tokens: 0, total_tokens: 98765, elapsed_ms: 2000, completed_layers: 22, total_layers: 40 } }
    });

    assert.equal(nowPresentation.detail, "55% · 98,765 prompt tokens · 2.0 s");
    assert.equal(nowPresentation.fillPercent, 55);
});

test("should_count_prompt_tokens_again_once_the_last_layer_has_read_them", () => {
    const scriptContext = createConsoleContext();
    scriptContext.neuralEnginePhaseSuffix = () => "";
    const nowPresentation = evaluate(scriptContext, "overviewNowPresentation(statusForTest)", {
        statusForTest: { ready_model_id: "chat-model", progress: { phase: "target", processed_tokens: 10000, total_tokens: 10000, elapsed_ms: 2000, completed_layers: 40, total_layers: 40 } }
    });

    assert.equal(nowPresentation.detail, "10,000 of 10,000 prompt tokens read · 5000 tok/s · 2.0 s");
    assert.equal(nowPresentation.fillPercent, 100);
});

test("should_prefer_monotonic_tokens_when_processed_tokens_is_nonzero_beside_layers", () => {
    const scriptContext = createConsoleContext();
    scriptContext.neuralEnginePhaseSuffix = () => "";
    const nowPresentation = evaluate(scriptContext, "overviewNowPresentation(statusForTest)", {
        statusForTest: { ready_model_id: "chat-model", progress: { phase: "target", processed_tokens: 50000, total_tokens: 100000, elapsed_ms: 25000, completed_layers: 5, total_layers: 40 } }
    });

    assert.equal(nowPresentation.detail, "50,000 of 100,000 prompt tokens read · 2000 tok/s · 25.0 s");
    assert.equal(nowPresentation.fillPercent, 50);
});

test("should_ignore_a_layer_count_of_zero_while_reading_the_prompt", () => {
    const scriptContext = createConsoleContext();
    scriptContext.neuralEnginePhaseSuffix = () => "";
    const nowPresentation = evaluate(scriptContext, "overviewNowPresentation(statusForTest)", {
        statusForTest: { ready_model_id: "chat-model", progress: { phase: "target", processed_tokens: 500, total_tokens: 1000, elapsed_ms: 1000, completed_layers: 0, total_layers: 0 } }
    });

    assert.equal(nowPresentation.detail, "500 of 1,000 prompt tokens read · 500 tok/s · 1.0 s");
    assert.equal(nowPresentation.fillPercent, 50);
});

test("should_not_show_placeholder_tokens_while_preparing_to_write", () => {
    const nowPresentation = evaluate(createConsoleContext(), "overviewNowPresentation(statusForTest)", {
        statusForTest: { ready_model_id: "chat-model", progress: { phase: "generation_preparation", processed_tokens: 0, total_tokens: 1, elapsed_ms: 1200 } }
    });

    assert.equal(nowPresentation.stateLabel, "Preparing");
    assert.equal(nowPresentation.detail, "Getting ready to write · 1.2 s");
});

test("should_treat_a_swap_as_loading_even_while_the_old_model_is_ready", () => {
    const nowPresentation = evaluate(createConsoleContext(), "overviewNowPresentation(statusForTest)", {
        statusForTest: { status: "ready", ready_model_id: "old-model", model_load_in_flight: { model_id: "new-model" },
            idle_model_unload: { after_seconds: 60, remaining_seconds: 30 } }
    });

    assert.deepEqual([nowPresentation.stateLabel, nowPresentation.modelTitle, nowPresentation.unloadText], ["Loading", "new-model", ""]);
});

test("should_show_compiling_and_progress_for_neural_engine_compilation_stage", () => {
    const nowPresentation = evaluate(createConsoleContext(), "overviewNowPresentation(statusForTest)", {
        statusForTest: {
            status: "ready",
            ready_model_id: "Ternary-Bonsai-2-2B-ANE",
            model_load_in_flight: {
                model_id: "Ternary-Bonsai-2-2B-ANE",
                stage: "compiling_neural_engine",
                completed_units: 3,
                total_units: 4,
                elapsed_millis: 14200
            }
        }
    });

    assert.equal(nowPresentation.stateLabel, "Compiling");
    assert.equal(nowPresentation.fillPercent, 75);
    assert.equal(nowPresentation.detail, "Compiling for Neural Engine · 75% (3 / 4) · 14.2 s");
});

test("should_say_the_worker_is_restarting_rather_than_idle_when_unavailable", () => {
    const nowPresentation = evaluate(createConsoleContext(), "overviewNowPresentation(statusForTest)", {
        statusForTest: { status: "unavailable", ready_model_id: null }
    });

    assert.equal(nowPresentation.state, "unavailable");
    assert.match(nowPresentation.detail, /restarts it/);
});

test("should_say_starting_not_loading_when_no_model_is_on_its_way", () => {
    const nowPresentation = evaluate(createConsoleContext(), "overviewNowPresentation(statusForTest)", {
        statusForTest: { status: "loading", ready_model_id: null }
    });

    assert.equal(nowPresentation.detail, "Starting the model worker.");
});

test("should_label_the_final_image_encode_as_saving", () => {
    const nowPresentation = evaluate(createConsoleContext(), "overviewNowPresentation(statusForTest)", {
        statusForTest: { ready_model_id: "image-model", progress: { phase: "encoding_image", elapsed_ms: 100 } }
    });

    assert.equal(nowPresentation.stateLabel, "Saving image");
});

test("should_count_down_in_seconds_then_minutes_and_say_when_the_unload_is_due", () => {
    const scriptContext = createConsoleContext();
    const unloadTexts = evaluate(scriptContext, "[0, 119, 120, 3600, null].map((remaining) => overviewUnloadText({ after_seconds: 3600, remaining_seconds: remaining }))");

    assert.deepEqual(unloadTexts, ["Unloading now", "Unloads in 119 s", "Unloads in 2 min", "Unloads in 60 min", ""]);
});

test("should_count_steps_not_tokens_while_drawing_an_image", () => {
    const nowPresentation = evaluate(createConsoleContext(), "overviewNowPresentation(statusForTest)", {
        statusForTest: { ready_model_id: "image-model", progress: { phase: "denoising", completed_steps: 7, total_steps: 28, elapsed_ms: 86051 } }
    });

    assert.equal(nowPresentation.stateLabel, "Drawing");
    assert.equal(nowPresentation.detail, "Step 7 of 28 · 86.1 s");
    assert.equal(nowPresentation.fillPercent, 25);
});

test("should_show_only_seconds_for_an_image_phase_without_steps", () => {
    const nowPresentation = evaluate(createConsoleContext(), "overviewNowPresentation(statusForTest)", {
        statusForTest: { ready_model_id: "image-model", progress: { phase: "encoding_prompt", elapsed_ms: 1200 } }
    });

    assert.equal(nowPresentation.detail, "1.2 s");
    assert.equal(nowPresentation.fillPercent, 0);
});

test("should_never_show_an_internal_phase_name", () => {
    for (const unknownPhase of ["speculative_draft", "constructor"]) {
        const nowPresentation = evaluate(createConsoleContext(), "overviewNowPresentation(statusForTest)", {
            statusForTest: { ready_model_id: "chat-model", progress: { phase: unknownPhase, processed_tokens: 0, total_tokens: 1, elapsed_ms: 1 } }
        });

        assert.equal(nowPresentation.stateLabel, "Working", unknownPhase);
    }
});

test("should_say_when_an_idle_model_unloads_or_that_it_stays_loaded", () => {
    const scriptContext = createConsoleContext();
    const counting = evaluate(scriptContext, "overviewNowPresentation(statusForTest)", {
        statusForTest: { status: "ready", ready_model_id: "chat-model", idle_model_unload: { after_seconds: 60, remaining_seconds: 42 } }
    });
    const staying = evaluate(scriptContext, "overviewNowPresentation(statusForTest)", {
        statusForTest: { status: "ready", ready_model_id: "chat-model", idle_model_unload: { after_seconds: 0, remaining_seconds: null } }
    });

    assert.equal(counting.stateLabel, "Idle");
    assert.equal(counting.unloadText, "Unloads in 42 s");
    assert.equal(staying.unloadText, "Stays loaded");
});

test("should_show_loading_unavailable_and_no_model_without_an_unload_line", () => {
    const scriptContext = createConsoleContext();
    const loading = evaluate(scriptContext, "overviewNowPresentation(statusForTest)", {
        statusForTest: { status: "loading", ready_model_id: null, model_load_in_flight: { model_id: "next-model" } }
    });
    const unavailable = evaluate(scriptContext, "overviewNowPresentation(null)");
    const empty = evaluate(scriptContext, "overviewNowPresentation(statusForTest)", { statusForTest: { status: "ready", ready_model_id: null } });

    assert.deepEqual([loading.stateLabel, loading.modelTitle, loading.unloadText], ["Loading", "next-model", ""]);
    assert.equal(unavailable.state, "unavailable");
    assert.deepEqual([empty.modelTitle, empty.unloadText], ["No model loaded", ""]);
});

test("should_show_unloading_with_the_model_being_freed", () => {
    const scriptContext = createConsoleContext();
    const unloading = evaluate(scriptContext, "overviewNowPresentation(statusForTest)", {
        statusForTest: { status: "unloading", unloading_model_id: "freed-model", ready_model_id: null }
    });

    assert.equal(unloading.state, "unloading");
    assert.equal(unloading.stateLabel, "Unloading");
    assert.equal(unloading.modelTitle, "freed-model");
    assert.equal(unloading.unloadText, "");
});

test("should_clamp_memory_segments_so_they_never_exceed_active_memory", () => {
    const segmentBytes = evaluate(createConsoleContext(), "reconciledMlxMemorySegmentBytes(snapshotForTest, 200)", {
        snapshotForTest: { active_memory_bytes: 100, expert_payload_bytes: 80, model_core_payload_bytes: 40, context_state_payload_bytes: 10 }
    });

    assert.deepEqual(segmentBytes, { activeMemoryBytes: 100, expertBytes: 80, modelCoreBytes: 20, contextStateBytes: 0, runtimeWorkBytes: 0, availableBytes: 100 });
});

test("should_attribute_unowned_active_memory_to_runtime_work", () => {
    const segmentBytes = evaluate(createConsoleContext(), "reconciledMlxMemorySegmentBytes(snapshotForTest, 200)", {
        snapshotForTest: { active_memory_bytes: 100, expert_payload_bytes: 20, model_core_payload_bytes: 30, context_state_payload_bytes: 10 }
    });

    assert.deepEqual(segmentBytes, { activeMemoryBytes: 100, expertBytes: 20, modelCoreBytes: 30, contextStateBytes: 10, runtimeWorkBytes: 40, availableBytes: 100 });
});

test("should_treat_a_missing_memory_snapshot_as_all_free", () => {
    const segmentBytes = evaluate(createConsoleContext(), "reconciledMlxMemorySegmentBytes(null, 200)");

    assert.deepEqual(segmentBytes, { activeMemoryBytes: 0, expertBytes: 0, modelCoreBytes: 0, contextStateBytes: 0, runtimeWorkBytes: 0, availableBytes: 200 });
});

test("should_map_every_macos_memory_pressure_state_and_unknown_input_safely", () => {
    const pressurePresentations = evaluate(createConsoleContext(),
        `["normal", "warning", "critical", null, "unexpected"].map(memoryPressurePresentationForState)`);

    assert.deepEqual(pressurePresentations.map((presentation) => presentation.state),
        ["normal", "warning", "critical", "unavailable", "unavailable"]);
});

test("should_list_chat_model_facts_without_any_dash_rows", () => {
    const modelFacts = evaluate(createConsoleContext(), "overviewModelFacts(statusForTest, listingForTest, placementForTest)", {
        statusForTest: { ready_model_id: "chat-model", ready_model_size_bytes: 23514046464 },
        listingForTest: { id: "chat-model", supported_endpoints: ["/v1/chat/completions"], context_window: 262144, input_modalities: ["text", "image"] },
        placementForTest: { stockSentence: "All in RAM", replySentence: "Experts are being served from RAM." }
    });

    assert.deepEqual(modelFacts, [
        { label: "Kind", value: "Chat" },
        { label: "Context", value: "262K tokens" },
        { label: "Reads", value: "Text and images" },
        { label: "On disk", value: "21.9 GB" },
        { label: "Where it is", value: "All in RAM" },
        { label: "Experts", value: "Experts are being served from RAM." }
    ]);
});

test("should_leave_out_chat_only_facts_for_an_image_model", () => {
    const modelFacts = evaluate(createConsoleContext(), "overviewModelFacts(statusForTest, listingForTest, {})", {
        statusForTest: { ready_model_id: "image-model", ready_model_size_bytes: 10479720448 },
        listingForTest: { id: "image-model", supported_endpoints: ["/v1/images/generations"] }
    });

    assert.deepEqual(modelFacts.map((modelFact) => modelFact.label), ["Kind", "On disk"]);
    assert.equal(modelFacts[0].value, "Image generation");
});

test("should_list_no_facts_and_show_the_empty_note_once_nothing_is_loaded", () => {
    const scriptContext = createConsoleContext();
    const elementsById = attachRecordingElements(scriptContext);
    elementsById["overview-model-facts"] = { hidden: false, replaceChildren(...factRows) { this.factRows = factRows; } };

    vm.runInContext("renderOverviewModel({ status: 'ready', ready_model_id: null }, {})", scriptContext);

    assert.deepEqual(elementsById["overview-model-facts"].factRows, []);
    assert.equal(elementsById["overview-model-facts"].hidden, true);
    assert.equal(elementsById["overview-model-empty"].hidden, false);
});

test("should_name_which_cache_kind_each_reuse_figure_measures", () => {
    const scriptContext = createConsoleContext();
    const sessionPresentation = evaluate(scriptContext, "overviewSessionPresentation(sessionForTest)", {
        sessionForTest: { completed_request_count: 12, average_generation_tok_per_second: 67.4, total_prompt_token_count: 2490, total_reused_prompt_token_count: 2284 }
    });
    const astroSsdPromptCachePresentation = evaluate(scriptContext, "overviewAstroSsdPromptCachePresentation(settingForTest, astroSsdPromptCacheStatsForTest)", {
        settingForTest: { enabled: { effective: true }, capacity_bytes: { effective: 53687091200 } },
        astroSsdPromptCacheStatsForTest: { astro_ssd_prompt_cache_hit_rate: 0.34, astro_ssd_prompt_cache_hits: 34, astro_ssd_prompt_cache_misses: 66, astro_ssd_prompt_cache_total_size_bytes: 1288490188, astro_ssd_prompt_cache_maximum_size_bytes: 0 }
    });

    assert.deepEqual(sessionPresentation, { requests: "12", speed: "67 tok/s", memoryReuse: "92%", memoryReuseHint: "2,284 of 2,490 prompt tokens" });
    assert.deepEqual(astroSsdPromptCachePresentation, { usage: "1.2 GB of 50.0 GB", hint: "34% of prompts found there" });
});

test("should_fall_back_to_the_configured_astro_ssd_prompt_cache_setting_until_the_worker_acknowledges_it", () => {
    const scriptContext = createConsoleContext();
    const beforeAcknowledgement = evaluate(scriptContext,
        "overviewAstroSsdPromptCachePresentation({ enabled: { effective: null, configured: false, default: true } }, null)");
    const capacityFromDefault = evaluate(scriptContext,
        "overviewAstroSsdPromptCachePresentation({ enabled: { effective: null, default: true }, capacity_bytes: { effective: null, default: 53687091200 } }, null)");
    const beforeStatus = evaluate(scriptContext, "overviewAstroSsdPromptCachePresentation(null, { astro_ssd_prompt_cache_total_size_bytes: 1 })");

    assert.equal(beforeAcknowledgement.usage, "Off");
    assert.equal(capacityFromDefault.usage, "0.0 GB of 50.0 GB");
    assert.equal(beforeStatus.usage, "—", "astro SSD prompt cache stats alone cannot say whether the astro SSD prompt cache is on");
});

test("should_switch_context_units_by_the_rounded_value", () => {
    const contextLabels = evaluate(createConsoleContext(), "[999, 1000, 999500, 1048576].map(formatOverviewContextTokens)");

    assert.deepEqual(contextLabels, ["999 tokens", "1K tokens", "1M tokens", "1M tokens"]);
});

test("should_draw_no_memory_segment_wider_than_the_bar_and_none_without_a_ceiling", () => {
    const scriptContext = createConsoleContext();
    const elementsById = attachRecordingElements(scriptContext);

    vm.runInContext("renderOverviewMemory({ mlx_memory_ceiling_bytes: 0, mlx_memory_snapshot: { active_memory_bytes: 50, expert_payload_bytes: 50 } })", scriptContext);

    assert.equal(elementsById["overview-memory-seg-experts"].style.width, "0.0%");
    assert.equal(elementsById["overview-memory-free"].textContent, "0.0 GB");
});

test("should_render_one_term_and_value_per_model_fact", () => {
    const scriptContext = createConsoleContext();
    const elementsById = attachRecordingElements(scriptContext);
    elementsById["overview-model-facts"] = { hidden: true, replaceChildren(...factRows) { this.factRows = factRows; } };
    scriptContext.document.createElement = (tagName) => ({ tagName, textContent: "" });
    vm.runInContext(`rememberOverviewLoadedModelListing({ id: "image-model", supported_endpoints: ["/v1/images/generations"] });
        renderOverviewModel({ ready_model_id: "image-model", ready_model_size_bytes: 1073741824 }, {});`, scriptContext);

    assert.deepEqual(elementsById["overview-model-facts"].factRows.map((factRow) => [factRow.tagName, factRow.textContent]),
        [["dt", "Kind"], ["dd", "Image generation"], ["dt", "On disk"], ["dd", "1.0 GB"]]);
    assert.equal(elementsById["overview-model-empty"].hidden, true);
});

test("should_keep_only_the_size_when_the_model_list_has_not_arrived", () => {
    const modelFacts = evaluate(createConsoleContext(), "overviewModelFacts({ ready_model_id: 'chat-model', ready_model_size_bytes: 1073741824 }, null, {})");

    assert.deepEqual(modelFacts, [{ label: "On disk", value: "1.0 GB" }]);
});

test("should_clamp_reused_prompt_tokens_to_the_total", () => {
    const sessionPresentation = evaluate(createConsoleContext(), "overviewSessionPresentation({ total_prompt_token_count: 100, total_reused_prompt_token_count: 150 })");

    assert.equal(sessionPresentation.memoryReuse, "100%");
});

test("should_show_dashes_before_any_request_and_off_only_when_the_setting_is_off", () => {
    const scriptContext = createConsoleContext();
    const sessionPresentation = evaluate(scriptContext, "overviewSessionPresentation(undefined)");
    const switchedOff = evaluate(scriptContext, "overviewAstroSsdPromptCachePresentation({ enabled: { effective: false } }, null)");
    const onButUnused = evaluate(scriptContext,
        "overviewAstroSsdPromptCachePresentation({ enabled: { effective: true }, capacity_bytes: { effective: 53687091200 } }, { astro_ssd_prompt_cache_maximum_size_bytes: 0 })");

    assert.deepEqual(sessionPresentation, { requests: "0", speed: "—", memoryReuse: "—", memoryReuseHint: "No prompts yet" });
    assert.equal(switchedOff.usage, "Off");
    assert.deepEqual(onButUnused, { usage: "0.0 GB of 50.0 GB", hint: "No prompts looked up yet" },
        "a zero maximum from the worker with no model loaded is not Off");
});

const GIBIBYTE = 1073741824;

function ledgerForTest(overrides = {}) {
    return {
        limit_bytes: 16 * GIBIBYTE,
        core_weight_bytes: 3 * GIBIBYTE,
        context_bytes: 1 * GIBIBYTE,
        mlx_working_buffer_bytes: 2 * GIBIBYTE,
        lease_bytes: 0,
        stream_slot_bytes: 1 * GIBIBYTE,
        margin_bytes: 0.32 * GIBIBYTE,
        kept_weight_capacity_bytes: 8.68 * GIBIBYTE,
        unassigned_bytes: 0,
        shortfall_bytes: 0,
        mlx_working_buffers_are_measured: true,
        held_kept_weight_bytes: 8.5 * GIBIBYTE,
        observed_step_count: 40,
        largest_unaccounted_bytes: 64 * 1048576,
        ...overrides
    };
}

function limitPresentationFor(memoryLedger, isWorking = true) {
    return evaluate(createConsoleContext(), "overviewMemoryLimitPresentation(snapshotForTest, isWorkingForTest)", {
        snapshotForTest: { memory_ledger: memoryLedger },
        isWorkingForTest: isWorking
    });
}

test("should_say_the_figures_are_from_the_last_step_when_nothing_is_running", () => {
    assert.equal(limitPresentationFor(ledgerForTest(), true).title, "How your limit is divided");
    assert.equal(limitPresentationFor(ledgerForTest(), false).title, "How your limit was divided at the last step");
    assert.equal(limitPresentationFor(ledgerForTest(), undefined).title, "How your limit is divided");
});

test("should_divide_the_limit_into_parts_that_add_up_to_it", () => {
    const limitPresentation = limitPresentationFor(ledgerForTest());

    assert.equal(limitPresentation.isAvailable, true);
    assert.deepEqual(limitPresentation.parts.map((part) => part.key),
        ["fixed", "conversation", "working", "reading", "margin", "system", "rest", "spare"]);
    const totalWidthPercent = limitPresentation.parts.reduce((total, part) => total + part.widthPercent, 0);
    assert.ok(Math.abs(totalWidthPercent - 100) < 0.01, "the parts must fill the bar: " + totalWidthPercent);
    assert.equal(limitPresentation.parts[0].text, "3.0 GB");
    assert.equal(limitPresentation.parts[5].text, "0.0 GB");
    assert.equal(limitPresentation.parts[6].text, "8.7 GB · 8.5 GB in use");
    assert.equal(limitPresentation.note, "Checked against the graphics system after every step. Largest difference seen: 64 MB.");
});

test("should_count_room_lent_for_a_retry_as_room_to_work", () => {
    const limitPresentation = limitPresentationFor(ledgerForTest({ lease_bytes: 1 * GIBIBYTE, kept_weight_capacity_bytes: 7.68 * GIBIBYTE }));

    assert.equal(limitPresentation.parts[2].text, "3.0 GB");
});

test("should_show_what_is_left_free_for_macos_and_say_why", () => {
    const limitPresentation = limitPresentationFor(ledgerForTest({
        system_wired_reserve_bytes: 0.5 * GIBIBYTE, kept_weight_capacity_bytes: 8.18 * GIBIBYTE
    }));

    assert.equal(limitPresentation.parts[5].key, "system");
    assert.equal(limitPresentation.parts[5].text, "0.5 GB · keeps replies fast");
    const totalWidthPercent = limitPresentation.parts.reduce((total, part) => total + part.widthPercent, 0);
    assert.ok(Math.abs(totalWidthPercent - 100) < 0.01, "the parts must still fill the bar: " + totalWidthPercent);
});

test("should_count_room_kept_for_the_mlx_buffer_cache_as_room_to_work", () => {
    const limitPresentation = limitPresentationFor(ledgerForTest({ mlx_buffer_cache_bytes: 0.5 * GIBIBYTE, kept_weight_capacity_bytes: 8.18 * GIBIBYTE }));

    assert.equal(limitPresentation.parts[2].text, "2.5 GB");
});

test("should_say_that_room_to_work_is_held_until_a_step_is_measured", () => {
    const limitPresentation = limitPresentationFor(ledgerForTest({
        mlx_working_buffers_are_measured: false, mlx_working_buffer_bytes: 10.68 * GIBIBYTE, kept_weight_capacity_bytes: 0, held_kept_weight_bytes: 0, observed_step_count: 0
    }));

    assert.equal(limitPresentation.parts[2].text, "10.7 GB · held until a step is measured");
    assert.equal(limitPresentation.parts[6].text, "0.0 GB · 0.0 GB in use");
    assert.equal(limitPresentation.note, "Nothing has run yet, so nothing has been checked.");
});

test("should_say_plainly_when_the_limit_is_too_small_to_keep_anything", () => {
    const limitPresentation = limitPresentationFor(ledgerForTest({ shortfall_bytes: 300 * 1048576, kept_weight_capacity_bytes: 0 }));

    assert.equal(limitPresentation.note,
        "Your limit is 300 MB too small to keep any of the rest of the model, so all of it is read from the SSD.");
});

test("should_report_a_difference_under_a_megabyte_and_over_a_gigabyte_in_fitting_units", () => {
    assert.equal(limitPresentationFor(ledgerForTest({ largest_unaccounted_bytes: 1000 })).note,
        "Checked against the graphics system after every step. Largest difference seen: less than 1 MB.");
    assert.equal(limitPresentationFor(ledgerForTest({ largest_unaccounted_bytes: 2 * GIBIBYTE })).note,
        "Checked against the graphics system after every step. Largest difference seen: 2.0 GB.");
});

test("should_show_no_division_without_a_ledger_or_with_a_zero_limit", () => {
    for (const mlxMemorySnapshot of [null, {}, { memory_ledger: null }, { memory_ledger: ledgerForTest({ limit_bytes: 0 }) }]) {
        const limitPresentation = evaluate(createConsoleContext(), "overviewMemoryLimitPresentation(snapshotForTest, true)", {
            snapshotForTest: mlxMemorySnapshot
        });
        assert.equal(limitPresentation.isAvailable, false);
        assert.deepEqual(limitPresentation.parts, []);
    }
});

test("should_hide_the_division_when_no_model_reports_a_ledger_and_show_it_when_one_does", () => {
    const scriptContext = createConsoleContext();
    const elementsById = attachRecordingElements(scriptContext);
    vm.runInContext("renderOverviewMemoryLimit(undefined, false)", scriptContext);
    assert.equal(elementsById["overview-memory-limit"].hidden, true);

    scriptContext.snapshotForTest = { memory_ledger: ledgerForTest() };
    vm.runInContext("renderOverviewMemoryLimit(snapshotForTest, false)", scriptContext);
    assert.equal(elementsById["overview-memory-limit"].hidden, false);
    assert.equal(elementsById["overview-memory-limit-title"].textContent, "How your limit was divided at the last step");
    assert.equal(elementsById["overview-memory-limit-seg-fixed"].style.width, "18.8%");
    assert.equal(elementsById["overview-memory-limit-fixed"].textContent, "3.0 GB");
});

test("should_format_parallel_slots_fact_for_idle_active_clamped_and_protected_states", () => {
    const context = createConsoleContext();
    const activeFacts = evaluate(context, "overviewModelFacts(statusForTest, null, null)", {
        statusForTest: {
            ready_model_id: "chat-model",
            parallel_slots: {
                admitted_slots: 4,
                active_slots: 2,
                decoding_slots: 1,
                prefilling_slots: 1,
                protected_slot_zero_tokens: 4096,
                clamp_reason: null
            }
        }
    });
    assert.deepEqual(activeFacts, [
        { label: "Parallel requests", value: "4 slots · 2 active (1 writing, 1 reading) · slot 0 protected (4K tokens)" }
    ]);

    const clampedFacts = evaluate(context, "overviewModelFacts(statusForTest, null, null)", {
        statusForTest: {
            ready_model_id: "chat-model",
            parallel_slots: {
                admitted_slots: 1,
                active_slots: 0,
                decoding_slots: 0,
                prefilling_slots: 0,
                protected_slot_zero_tokens: 0,
                clamp_reason: "limited by memory budget"
            }
        }
    });
    assert.deepEqual(clampedFacts, [
        { label: "Parallel requests", value: "1 slot · limited by memory budget" }
    ]);

    const omittedFacts = evaluate(context, "overviewModelFacts(statusForTest, null, null)", {
        statusForTest: { ready_model_id: "chat-model", parallel_slots: null }
    });
    assert.deepEqual(omittedFacts, []);
});

test("should_surface_live_ngram_database_gpu_job_on_overview_even_without_ready_chat_model", () => {
    const context = createConsoleContext();
    const activeNgram = evaluate(context, "overviewNowPresentation(statusForTest)", {
        statusForTest: {
            status: "ready",
            activity: "ngram_database",
            ready_model_id: null,
            progress: {
                phase: "ngram_database",
                completed_steps: 65,
                total_steps: 100,
                elapsed_ms: 42000,
                model_id: "Qwen4-Custom",
                operation: "Refining N-gram facts",
                detail: "[compile 65% 4bit-STE] Step 4/6"
            }
        }
    });
    assert.equal(activeNgram.state, "working");
    assert.equal(activeNgram.stateLabel, "Refining N-gram facts");
    assert.equal(activeNgram.modelTitle, "Qwen4-Custom");
    assert.equal(activeNgram.fillPercent, 65);
    assert.equal(activeNgram.detail, "[compile 65% 4bit-STE] Step 4/6 · 42.0 s");
});

test("should_surface_worker_reported_prompt_preparation_stages_on_overview", () => {
    const context = createConsoleContext();
    const restoring = evaluate(context, "overviewNowPresentation(statusForTest)", {
        statusForTest: {
            status: "ready",
            activity: "prompt_processing",
            ready_model_id: "Qwen4-Custom",
            progress: {
                phase: "restoring_prompt_cache",
                completed_steps: 12,
                total_steps: 39,
                elapsed_ms: 600
            }
        }
    });
    assert.equal(restoring.state, "working");
    assert.equal(restoring.stateLabel, "Restoring prompt cache");
    assert.ok(Math.abs(restoring.fillPercent - (12 / 39) * 100) < 0.01);
    assert.equal(restoring.detail, "12 of 39 blocks · 0.6 s");

    const encoding = evaluate(context, "overviewNowPresentation(statusForTest)", {
        statusForTest: {
            status: "ready",
            activity: "prompt_processing",
            ready_model_id: "Qwen4-Custom",
            progress: {
                phase: "encoding_images",
                completed_steps: 3,
                total_steps: 18,
                elapsed_ms: 7500
            }
        }
    });
    assert.equal(encoding.state, "working");
    assert.equal(encoding.stateLabel, "Encoding images");
    assert.ok(Math.abs(encoding.fillPercent - (3 / 18) * 100) < 0.01);
    assert.equal(encoding.detail, "3 of 18 images · 7.5 s");

    const preparing = evaluate(context, "overviewNowPresentation(statusForTest)", {
        statusForTest: {
            status: "ready",
            activity: "prompt_processing",
            ready_model_id: "Qwen4-Custom",
            progress: {
                phase: "preparing_prompt",
                completed_steps: 0,
                total_steps: 0,
                elapsed_ms: 400
            }
        }
    });
    assert.equal(preparing.state, "working");
    assert.equal(preparing.stateLabel, "Preparing prompt");
    assert.equal(preparing.fillPercent, 0);
    assert.equal(preparing.detail, "0.4 s");
});

test("should_surface_neural_engine_vision_encoding_state_and_model_fact_on_overview", () => {
    const context = createConsoleContext();
    const aneEncoding = evaluate(context, "overviewNowPresentation(statusForTest)", {
        statusForTest: {
            status: "ready",
            activity: "prompt_processing",
            ready_model_id: "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
            neural_engine_vision: { layer_count: 27, gpu_memory_saved_bytes: 893142496, state: "encoding" },
            progress: { phase: "encoding_images", completed_steps: 1, total_steps: 2, elapsed_ms: 800 }
        }
    });
    assert.equal(aneEncoding.stateLabel, "Encoding images · Neural Engine");
    assert.equal(aneEncoding.engine, "ane");
    assert.equal(Boolean(aneEncoding.isIndeterminate), false);

    const aneCompiling = evaluate(context, "overviewNowPresentation(statusForTest)", {
        statusForTest: {
            status: "ready",
            activity: "prompt_processing",
            ready_model_id: "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
            neural_engine_vision: { layer_count: 27, gpu_memory_saved_bytes: 893142496, state: "compiling", active_bucket_patches: 4096 },
            progress: { phase: "encoding_images", completed_steps: 0, total_steps: 1, elapsed_ms: 34700 }
        }
    });
    assert.equal(aneCompiling.stateLabel, "Compiling vision · Neural Engine");
    assert.equal(aneCompiling.engine, "ane");
    assert.equal(aneCompiling.isIndeterminate, true);
    assert.equal(aneCompiling.detail, "Compiling 4,096p bucket (one-time per size) · 34.7 s");

    const facts = evaluate(context, "overviewModelFacts(statusForTest, listingForTest, null)", {
        statusForTest: {
            ready_model_id: "Qwen4-35B-A3B-Unsloth-4bit-MLX-ANE-vision-DFLASH2",
            neural_engine_vision: { layer_count: 27, gpu_memory_saved_bytes: 893142496, state: "ready" }
        },
        listingForTest: { supported_endpoints: ["/v1/chat/completions"], input_modalities: ["text", "image"] }
    });
    assert.deepEqual(
        facts.find((fact) => fact.label === "Vision"),
        { label: "Vision", value: "Apple Neural Engine (27 layers · 0.83 GB off GPU)" }
    );
});

test("should_skip_rebuilding_model_facts_when_repeated_status_polls_are_unchanged", () => {
    const context = createConsoleContext();
    attachRecordingElements(context);
    context.document.createElement = (tagName) => ({ tagName, textContent: "" });
    const factList = context.document.getElementById("overview-model-facts");
    let replaceCount = 0;
    factList.replaceChildren = (...nodes) => {
        replaceCount += 1;
        factList.children = nodes;
    };
    context.statusForTest = { ready_model_id: "chat-model", ready_model_size_bytes: 2 * 1073741824 };
    vm.runInContext("renderOverviewModel(statusForTest, {})", context);
    assert.equal(replaceCount, 1);
    assert.equal(factList.hidden, false);
    // Repeated identical status poll skips replaceChildren completely.
    vm.runInContext("renderOverviewModel(statusForTest, {})", context);
    assert.equal(replaceCount, 1);
    // Changed model size updates the fact list once.
    context.statusForTest = { ready_model_id: "chat-model", ready_model_size_bytes: 4 * 1073741824 };
    vm.runInContext("renderOverviewModel(statusForTest, {})", context);
    assert.equal(replaceCount, 2);
    // Boundary: unloading clears facts once and stays idempotent on repeat.
    context.statusForTest = null;
    vm.runInContext("renderOverviewModel(statusForTest, {})", context);
    assert.equal(replaceCount, 3);
    assert.equal(factList.hidden, true);
    vm.runInContext("renderOverviewModel(statusForTest, {})", context);
    assert.equal(replaceCount, 3);
});
