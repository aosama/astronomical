// Owns what Observatory Home and Under the Hood show about the Apple Neural
// Engine: hybrid ANE vision towers, dual-engine prompt prefill, and pure-ANE
// models. Pure presentation builders stay DOM-free so every state is tested
// directly in Node; renderers use textContent and createElement only.

const BYTES_PER_GIGABYTE = 1073741824;
const MILLISECONDS_PER_SECOND = 1000;
const SECONDS_PER_MINUTE = 60;
const MINUTES_PER_HOUR = 60;

// Always "about", because a chunk cannot run both ways at once, so this is never measured.
function formatEstimatedSavedTime(savedMilliseconds) {
    if (savedMilliseconds < MILLISECONDS_PER_SECOND) { return "under 1 s"; }
    const totalSeconds = Math.round(savedMilliseconds / MILLISECONDS_PER_SECOND);
    if (totalSeconds < SECONDS_PER_MINUTE) { return `about ${totalSeconds} s`; }
    const totalMinutes = Math.floor(totalSeconds / SECONDS_PER_MINUTE);
    if (totalMinutes < MINUTES_PER_HOUR) {
        return `about ${totalMinutes} min ${totalSeconds % SECONDS_PER_MINUTE} s`;
    }
    return `about ${Math.floor(totalMinutes / MINUTES_PER_HOUR)} h ${totalMinutes % MINUTES_PER_HOUR} min`;
}

function formatNeuralEngineGigabytes(byteCount) {
    if (!Number.isFinite(byteCount) || byteCount <= 0) { return "0.00 GB"; }
    return (byteCount / BYTES_PER_GIGABYTE).toFixed(2) + " GB";
}

function formatNeuralEngineEncodingLabel(weightEncoding) {
    if (weightEncoding === "pre_scaled_w8a8") { return "Pre-Scaled W8A8"; }
    if (weightEncoding === "dyn_w8") { return "DynW8 INT8"; }
    return "FP16";
}

function isThermalOffloadPrefill(prefill) {
    return Boolean(prefill && prefill.state === "thermal_offload");
}

function supportsThermalOffloadControl(statusDocument) {
    return Boolean(
        statusDocument?.loaded_model_supports_neural_engine_thermal_offload
        || isThermalOffloadPrefill(statusDocument?.neural_engine_prefill)
    );
}

function neuralEngineFlowNodes(aneRole, aneDetail, statusDocument, isPureAne) {
    const gpuCard = neuralEngineGpuCardSummary(statusDocument, isPureAne);
    const ssdCard = neuralEngineSsdCardSummary(statusDocument);
    return {
        ane: { role: aneRole, detail: aneDetail },
        gpu: { role: gpuCard.primary, detail: gpuCard.detail },
        ssd: { role: ssdCard.primary, detail: ssdCard.detail },
    };
}

function neuralEngineThermalOffloadControl(statusDocument) {
    if (!supportsThermalOffloadControl(statusDocument)) { return null; }
    const prefill = statusDocument?.neural_engine_prefill;
    const isEnabled = statusDocument?.neural_engine_prefill_mode !== "off";
    const isRunning = isThermalOffloadPrefill(prefill);
    const layerPrefix = isRunning && prefill.layer_count ? `${prefill.layer_count}L ` : "";
    let detail = "Off · all text prefill runs on the GPU (toggle on to resume ANE offload)";
    if (isEnabled && isRunning) {
        const flops = prefill.prefill_flops_share_percent || 12;
        detail = `On · ${flops}% of long prompt math runs on ANE while the GPU rests`;
    } else if (isEnabled) {
        detail = "On · engages automatically when the model next loads";
    }
    return {
        isEnabled,
        title: `ANE text offload (${layerPrefix}Mixer OUT)`,
        detail,
    };
}

// A pure-ANE model runs 100% of every chunk on the Apple Neural Engine with no GPU path,
// so it never alternates chunks to measure a speedup ratio against the GPU alone.
function isPureNeuralEngineModel(prefill) {
    return Boolean(
        prefill
        && prefill.state === "active"
        && prefill.chunk_token_count > 0
        && prefill.neural_engine_tokens_per_chunk >= prefill.chunk_token_count
        && !prefill.measured_speed_percent
    );
}

function neuralEngineSpeedTile(prefill) {
    if (isPureNeuralEngineModel(prefill)) {
        return { value: "Pure ANE", detail: "100% Neural Engine, 0% GPU" };
    }
    if (!prefill.measured_speed_percent) {
        return { value: "Measuring", detail: "finishes after a few long prompts" };
    }
    return {
        value: `${(prefill.measured_speed_percent / 100).toFixed(2)}×`,
        detail: "vs GPU alone, this model",
    };
}

function neuralEngineWorkTile(prefill, totals) {
    const promptTokenCount = totals.prompt_token_count || 0;
    if (promptTokenCount === 0) {
        const emptyDetail = isPureNeuralEngineModel(prefill)
            ? "every prompt runs on Neural Engine"
            : "only long prompts use it";
        return { value: "—", detail: emptyDetail };
    }
    const neuralEngineTokenCount = totals.neural_engine_token_count || 0;
    return {
        value: `${Math.round((neuralEngineTokenCount / promptTokenCount) * 100)}%`,
        detail: `${neuralEngineTokenCount.toLocaleString()} of ${promptTokenCount.toLocaleString()} prompt tokens`,
    };
}

function neuralEngineSavedTile(prefill, totals) {
    if (isPureNeuralEngineModel(prefill)) {
        return { value: "0% GPU", detail: "GPU memory and compute stay free" };
    }
    const savedMilliseconds = totals.estimated_saved_ms || 0;
    if (!prefill.measured_speed_percent && savedMilliseconds === 0) {
        return { value: "—", detail: "known once speed is measured" };
    }
    return {
        value: savedMilliseconds === 0 ? "None yet" : formatEstimatedSavedTime(savedMilliseconds),
        detail: "estimated, warm prompts only",
    };
}

function neuralEngineActiveNote(statusDocument, prefill, totals) {
    const memoryGigabytes = Math.ceil((prefill.measured_memory_bytes || 0) / BYTES_PER_GIGABYTE);
    if (isPureNeuralEngineModel(prefill)) {
        return `Using about ${memoryGigabytes} GB of memory on the Apple Neural Engine. `
            + "The GPU stays completely free.";
    }
    if (statusDocument.progress && totals.last_chunk_placement === "gpu_memory_tight") {
        const ceilingGigabytes = Math.round((statusDocument.mlx_memory_ceiling_bytes || 0) / BYTES_PER_GIGABYTE);
        return `This long prompt moved to the GPU because the programs' ${memoryGigabytes} GB wouldn't fit under `
            + `your ${ceilingGigabytes} GB memory ceiling beside it. A higher ceiling keeps it on both engines.`;
    }
    if (!prefill.measured_speed_percent) {
        return "Long prompts take turns between the GPU alone and both engines, "
            + "which costs them a few percent, once per model.";
    }
    const sharePercent = Math.round((prefill.neural_engine_tokens_per_chunk / prefill.chunk_token_count) * 100);
    return `Using about ${memoryGigabytes} GB of memory. It takes up to ${sharePercent}% of each long prompt, `
        + "and the GPU does the rest.";
}

function neuralEngineSettingUpNote(prefill) {
    if (prefill.state === "unavailable") {
        const reason = prefill.reason || "it can't run on this model";
        return `Not in use: ${reason}.`;
    }
    if (prefill.is_waiting_to_measure) {
        return `${prefill.total_program_count} programs built. Their memory is measured at the next pause `
            + "in requests, and your model serves on the GPU until then.";
    }
    return `Preparing programs, ${prefill.completed_program_count} of ${prefill.total_program_count}. `
        + "Your model is already serving on the GPU.";
}

function neuralEngineVisionBucketEntries(vision) {
    const buckets = Array.isArray(vision?.patch_buckets) ? vision.patch_buckets : [];
    const isBusy = vision.state === "encoding" || vision.state === "compiling";
    return buckets.map((patchCount) => {
        const isActive = isBusy && vision.active_bucket_patches === patchCount;
        const isLastUsed = !isActive && vision.last_bucket_patches === patchCount;
        const state = isActive ? "active" : isLastUsed ? "last-used" : "standby";
        const visualTokens = Math.max(1, Math.round(patchCount / 4));
        const approximateSidePixels = Math.round(Math.sqrt(patchCount) * 16);
        let stateLabel = "Standby";
        if (isActive) {
            stateLabel = vision.state === "compiling" ? "Compiling" : "Encoding";
        } else if (isLastUsed) {
            stateLabel = typeof vision.last_encode_ms === "number"
                ? `Last · ${vision.last_encode_ms} ms`
                : "Last used";
        }
        return {
            patchCount,
            patchLabel: patchCount.toLocaleString(),
            visualTokensLabel: `${visualTokens.toLocaleString()} vis tok`,
            resolutionLabel: `~${approximateSidePixels}² px`,
            state,
            stateLabel,
        };
    });
}

function neuralEngineGpuCardSummary(statusDocument, isPureAne) {
    if (isPureAne) {
        return { primary: "0% GPU", detail: "GPU memory and compute stay completely free" };
    }
    const lastReplySpeed = statusDocument.last_reply_generation_tok_per_second;
    const avgSpeed = statusDocument.serving_session?.average_generation_tok_per_second || 0;
    const speed = (typeof lastReplySpeed === "number" && lastReplySpeed > 0) ? lastReplySpeed : avgSpeed;
    const residencyLayers = statusDocument.expert_residency?.total_layer_count || 0;
    const draftMode = statusDocument.draft_model?.state === "drafting" ? " + DFlash" : "";
    const layerText = residencyLayers > 0 ? `${residencyLayers}L MoE${draftMode}` : `MLX Metal${draftMode}`;
    return {
        primary: speed > 0 ? `${Math.round(speed)} tok/s` : layerText,
        detail: speed > 0 ? `${layerText} · Language & decoding` : "Language model & speculative decoding",
    };
}

function neuralEngineSsdCardSummary(statusDocument) {
    const isSsdPromptCacheActive = statusDocument.astro_ssd_prompt_cache?.active === true;
    const ssdPromptCacheHits = statusDocument.astro_ssd_prompt_cache?.hits || 0;
    const residency = statusDocument.expert_residency;
    const hasExpertsOnSsd = residency && residency.complete_expert_payload_byte_count > 0
        ? residency.resident_expert_payload_bytes < residency.complete_expert_payload_byte_count
        : statusDocument.expert_memory_mode === "paged";
    if (hasExpertsOnSsd) {
        return {
            primary: "SSD Streaming",
            detail: isSsdPromptCacheActive
                ? "Experts on demand + prompt cache"
                : "Streaming cold experts from NVMe SSD",
        };
    }
    if (isSsdPromptCacheActive) {
        return {
            primary: ssdPromptCacheHits > 0
                ? `${ssdPromptCacheHits.toLocaleString()} cache hits`
                : "Prompt cache",
            detail: "Saves processed text & image embeddings on SSD",
        };
    }
    return { primary: "NVMe SSD", detail: "Fast local storage ready" };
}

function neuralEngineVisionPanelContent(statusDocument, vision, thermalOffload) {
    const savedGb = formatNeuralEngineGigabytes(vision.gpu_memory_saved_bytes);
    const encodingLabel = formatNeuralEngineEncodingLabel(vision.weight_encoding);
    const hasThermal = isThermalOffloadPrefill(thermalOffload);
    const isVisionBusy = vision.state === "encoding" || vision.state === "compiling"
        || (statusDocument.activity === "prompt_processing" && statusDocument.progress?.phase === "encoding_images");
    const isThermalBusy = hasThermal && statusDocument.activity === "prompt_processing" && !isVisionBusy;
    const isBusy = isVisionBusy || isThermalBusy;
    const idleLabel = vision.loaded_bucket_count === 0
        ? "0 MB idle"
        : `${vision.loaded_bucket_count} bucket${vision.loaded_bucket_count === 1 ? "" : "s"} resident`;
    let statusBadge = hasThermal
        ? `${vision.layer_count}L Vision + ${thermalOffload.layer_count || 0}L Mixer OUT`
        : `${vision.layer_count}L Vision · ${idleLabel}`;
    if (vision.state === "compiling") {
        statusBadge = vision.active_bucket_patches
            ? `Compiling · ${vision.active_bucket_patches.toLocaleString()}p`
            : "Compiling on ANE";
    } else if (vision.state === "encoding" && vision.active_bucket_patches) {
        statusBadge = `Encoding · ${vision.active_bucket_patches.toLocaleString()}p`;
    } else if (isVisionBusy) {
        statusBadge = "Encoding on ANE";
    } else if (isThermalBusy) {
        statusBadge = `Thermal offload · ${thermalOffload.layer_count || 0}L on ANE`;
    }

    const imagesCount = vision.images_encoded_count || 0;
    const visualTokens = vision.visual_tokens_encoded_count || 0;
    const avgMs = imagesCount > 0 ? Math.round((vision.total_encode_ms || 0) / imagesCount) : null;
    const workTile = imagesCount > 0
        ? {
            value: `${imagesCount.toLocaleString()} ${imagesCount === 1 ? "image" : "images"}`,
            detail: `${visualTokens.toLocaleString()} visual tokens · 100% on ANE`,
        }
        : {
            value: "Ready",
            detail: `${(vision.patch_buckets || []).length} compiled buckets · waits for first image`,
        };
    let speedLabel = "ANE vision speed";
    let speedTile = typeof vision.last_encode_ms === "number"
        ? {
            value: `${vision.last_encode_ms} ms`,
            detail: `last image · avg ${avgMs} ms · bucket ${(vision.last_bucket_patches || 0).toLocaleString()}`,
        }
        : {
            value: encodingLabel,
            detail: `${vision.layer_count}-layer ViT · 0 ops on GPU`,
        };
    if (hasThermal) {
        const thermalTokens = thermalOffload.offloaded_tokens_count || 0;
        const thermalPredictMs = thermalOffload.total_ane_predict_ms || 0;
        const thermalFlops = thermalOffload.prefill_flops_share_percent || 0;
        const thermalGb = formatNeuralEngineGigabytes(thermalOffload.weight_payload_bytes || 0);
        speedLabel = "ANE prompt offload";
        speedTile = thermalTokens > 0
            ? {
                value: `${thermalTokens.toLocaleString()} tok`,
                detail: `${thermalPredictMs.toLocaleString()} ms ANE · ${thermalFlops}% prompt math`,
            }
            : {
                value: `${thermalFlops}% math`,
                detail: `${thermalOffload.layer_count || 0}L Mixer OUT · ${thermalGb} · ${thermalOffload.tile_token_count || 512}t tiles`,
            };
    }
    const savedTile = {
        value: savedGb,
        detail: `Kept off MLX GPU · ${idleLabel}`,
    };
    const gpuCard = neuralEngineGpuCardSummary(statusDocument, false);
    const ssdCard = neuralEngineSsdCardSummary(statusDocument);
    const thermalEncoding = hasThermal ? formatNeuralEngineEncodingLabel(thermalOffload.weight_encoding) : "";
    const anePrimary = hasThermal
        ? `${vision.layer_count}L ViT + ${thermalOffload.layer_count || 0}L Mixer OUT`
        : `${vision.layer_count}L Vision (${encodingLabel})`;
    let aneDetail;
    if (vision.state === "compiling") {
        aneDetail = "First-time ANE bucket compile (cached after)";
    } else if (isVisionBusy) {
        aneDetail = "Running all vision blocks on ANE while GPU stays free";
    } else if (isThermalBusy) {
        aneDetail = `Offloading ${thermalOffload.layer_count || 0}L Mixer OUT (${thermalEncoding}) while GPU cools`;
    } else if (hasThermal) {
        const thermalTokens = thermalOffload.offloaded_tokens_count || 0;
        aneDetail = thermalTokens > 0
            ? `${thermalTokens.toLocaleString()} prompt tok offloaded · -${savedGb} GPU RAM`
            : `${thermalOffload.prefill_flops_share_percent || 0}% prompt math + -${savedGb} GPU RAM`;
    } else if (imagesCount > 0) {
        aneDetail = `${imagesCount.toLocaleString()} ${imagesCount === 1 ? "image" : "images"} encoded · ${idleLabel}`;
    } else {
        aneDetail = `-${savedGb} GPU RAM saved · ${idleLabel}`;
    }

    let note;
    if (vision.state === "compiling") {
        note = `Compiling the ${vision.active_bucket_patches ? `${vision.active_bucket_patches.toLocaleString()}-patch ` : ""}Apple Neural Engine vision bucket once for this Mac. Future images at this size reuse the cached ANE program.`;
    } else if (isVisionBusy) {
        note = `Encoding image patches across all ${vision.layer_count} Vision Transformer blocks directly on the Apple Neural Engine (${encodingLabel}) with zero GPU compute.`;
    } else if (hasThermal) {
        const thermalGb = formatNeuralEngineGigabytes(thermalOffload.weight_payload_bytes || 0);
        note = `Apple Neural Engine runs all ${vision.layer_count} Vision Transformer blocks (-${savedGb} GPU RAM) and ${thermalOffload.layer_count || 0} Mixer OUT text-prefill layers (${thermalEncoding}, ${thermalGb}, ${thermalOffload.prefill_flops_share_percent || 0}% of prompt math) on full ${thermalOffload.tile_token_count || 512}-token tiles while the GPU rests.`;
    } else {
        note = `All ${vision.layer_count} Vision Transformer blocks run 100% on the Apple Neural Engine (${encodingLabel}), saving ${savedGb} of unified GPU memory and keeping recent ANE buckets warm at 0 MB GPU memory.`;
    }

    return {
        isVisible: true,
        mode: hasThermal ? "vision_and_thermal_offload" : "vision",
        isLive: isBusy,
        statusBadge,
        scopeText: "Tri-silicon hardware pipeline · live",
        triSilicon: {
            ane: { primary: anePrimary, detail: aneDetail },
            gpu: gpuCard,
            ssd: ssdCard,
        },
        tileLabels: {
            speed: speedLabel,
            work: "Images on ANE",
            saved: "GPU memory saved",
        },
        tiles: {
            speed: speedTile,
            work: workTile,
            saved: savedTile,
        },
        buckets: neuralEngineVisionBucketEntries(vision),
        note,
        thermalOffloadControl: neuralEngineThermalOffloadControl(statusDocument),
    };
}

function neuralEngineThermalOffloadPanelContent(statusDocument, prefill) {
    const layers = prefill.layer_count || 0;
    const tileTokens = prefill.tile_token_count || 512;
    const flopsPercent = prefill.prefill_flops_share_percent || 0;
    const encodingLabel = formatNeuralEngineEncodingLabel(prefill.weight_encoding);
    const weightGb = formatNeuralEngineGigabytes(prefill.weight_payload_bytes || 0);
    const offloadedTokens = prefill.offloaded_tokens_count || 0;
    const predictMs = prefill.total_ane_predict_ms || 0;
    const isBusy = statusDocument.activity === "prompt_processing";
    const gpuCard = neuralEngineGpuCardSummary(statusDocument, false);
    const ssdCard = neuralEngineSsdCardSummary(statusDocument);
    return {
        isVisible: true,
        mode: "thermal_offload",
        isLive: isBusy,
        statusBadge: isBusy
            ? `Thermal offload · ${layers}L on ANE`
            : `${layers}L Mixer OUT · ${flopsPercent}% math`,
        scopeText: "Tri-silicon thermal offload · live",
        triSilicon: {
            ane: {
                primary: `${layers}L Mixer OUT (${encodingLabel})`,
                detail: offloadedTokens > 0
                    ? `${offloadedTokens.toLocaleString()} tok offloaded · ${predictMs.toLocaleString()} ms ANE`
                    : `${flopsPercent}% prompt math · ${weightGb} · ${tileTokens}t tiles`,
            },
            gpu: gpuCard,
            ssd: ssdCard,
        },
        tileLabels: {
            speed: "Thermal offload",
            work: "Prompt tokens on ANE",
            saved: "GPU rest on ANE",
        },
        tiles: {
            speed: {
                value: `${flopsPercent}% math`,
                detail: `${layers}L Mixer OUT · ${encodingLabel} · ${weightGb}`,
            },
            work: offloadedTokens > 0
                ? {
                    value: offloadedTokens.toLocaleString(),
                    detail: `across ${tileTokens}-token tiles on Neural Engine`,
                }
                : {
                    value: "Ready",
                    detail: `runs on prompts of ${tileTokens}+ tokens`,
                },
            saved: {
                value: predictMs > 0 ? `${predictMs.toLocaleString()} ms` : "0 ms yet",
                detail: "total Apple Neural Engine compute time",
            },
        },
        buckets: [],
        note: `Thermal Offload routes all ${layers} Mixer OUT projections (${encodingLabel}, ${weightGb}) to the Apple Neural Engine on full ${tileTokens}-token tiles so the GPU can rest during long prompts without slowing replies.`,
        thermalOffloadControl: neuralEngineThermalOffloadControl(statusDocument),
    };
}

function neuralEngineThermalOffloadDisabledContent(statusDocument) {
    const gpuCard = neuralEngineGpuCardSummary(statusDocument, false);
    const ssdCard = neuralEngineSsdCardSummary(statusDocument);
    return {
        isVisible: true,
        mode: "thermal_offload_off",
        isLive: false,
        statusBadge: "Off · GPU only",
        scopeText: "Tri-silicon thermal offload · paused",
        triSilicon: {
            ane: { primary: "Mixer OUT Off", detail: "Switched off · GPU handles all text" },
            gpu: gpuCard,
            ssd: ssdCard,
        },
        tileLabels: null,
        tiles: null,
        buckets: [],
        note: "This hybrid model ships pre-baked Apple Neural Engine Mixer OUT weights, currently switched off. Flip Thermal offload back on below anytime.",
        thermalOffloadControl: neuralEngineThermalOffloadControl(statusDocument),
    };
}

// What the Overview panel shows, apart from the page so every state can be tested without one.
function neuralEnginePanelContent(statusDocument) {
    const prefill = statusDocument?.neural_engine_prefill;
    const vision = statusDocument?.neural_engine_vision;
    const hasPrefill = Boolean(prefill && prefill.state !== "off");
    if (vision && isThermalOffloadPrefill(prefill)) {
        return neuralEngineVisionPanelContent(statusDocument, vision, prefill);
    }
    if (!hasPrefill && vision) {
        return neuralEngineVisionPanelContent(statusDocument, vision, null);
    }
    if (isThermalOffloadPrefill(prefill)) {
        return neuralEngineThermalOffloadPanelContent(statusDocument, prefill);
    }
    if (!hasPrefill && supportsThermalOffloadControl(statusDocument)) {
        return neuralEngineThermalOffloadDisabledContent(statusDocument);
    }
    if (!hasPrefill) { return { isVisible: false }; }
    if (prefill.state !== "active") {
        return {
            isVisible: true,
            mode: "prefill",
            isLive: prefill.state === "preparing",
            statusBadge: prefill.state === "preparing" ? "Preparing ANE" : "On GPU",
            scopeText: "Work and time since launch",
            triSilicon: null,
            tileLabels: { speed: "Prompt speed", work: "Work done", saved: "Time saved" },
            tiles: null,
            buckets: [],
            note: neuralEngineSettingUpNote(prefill),
        };
    }
    const totals = (statusDocument.serving_session && statusDocument.serving_session.neural_engine) || {};
    const isPureAne = isPureNeuralEngineModel(prefill);
    const isWorking = Boolean(statusDocument.activity) && statusDocument.activity !== "idle";
    return {
        isVisible: true,
        mode: isPureAne ? "pure_ane" : "prefill",
        isLive: isPureAne ? isWorking : statusDocument.activity === "prompt_processing",
        statusBadge: isPureAne
            ? "100% ANE · 0% GPU"
            : prefill.measured_speed_percent
                ? `Engaged · ${(prefill.measured_speed_percent / 100).toFixed(2)}×`
                : "Measuring engines",
        scopeText: "Work and time since launch",
        triSilicon: {
            ane: {
                primary: isPureAne ? "100% Neural Engine" : "Dual-Engine Prefill",
                detail: isPureAne ? `${prefill.layer_program_count || 0} layers on ANE` : "Shares long prompts with GPU",
            },
            gpu: neuralEngineGpuCardSummary(statusDocument, isPureAne),
            ssd: neuralEngineSsdCardSummary(statusDocument),
        },
        tileLabels: { speed: "Prompt speed", work: "Work done", saved: "Time saved" },
        tiles: {
            speed: neuralEngineSpeedTile(prefill),
            work: neuralEngineWorkTile(prefill, totals),
            saved: neuralEngineSavedTile(prefill, totals),
        },
        buckets: vision ? neuralEngineVisionBucketEntries(vision) : [],
        note: neuralEngineActiveNote(statusDocument, prefill, totals),
    };
}

// Pure presentation for the Under the Hood Apple Neural Engine hardware section.
function underTheHoodNeuralEngineContent(statusDocument) {
    const vision = statusDocument?.neural_engine_vision;
    const prefill = statusDocument?.neural_engine_prefill;
    const hasThermal = isThermalOffloadPrefill(prefill);
    if (vision) {
        const savedGb = formatNeuralEngineGigabytes(vision.gpu_memory_saved_bytes);
        const encodingLabel = formatNeuralEngineEncodingLabel(vision.weight_encoding);
        const isVisionBusy = vision.state === "encoding" || vision.state === "compiling"
            || (statusDocument.activity === "prompt_processing" && statusDocument.progress?.phase === "encoding_images");
        const isBusy = isVisionBusy || (hasThermal && statusDocument.activity === "prompt_processing");
        const imagesCount = vision.images_encoded_count || 0;
        const visualTokens = vision.visual_tokens_encoded_count || 0;
        const avgMs = imagesCount > 0 ? Math.round((vision.total_encode_ms || 0) / imagesCount) : null;
        const idleText = vision.loaded_bucket_count === 0 ? "0 MB idle" : `${vision.loaded_bucket_count} loaded`;
        const thermalLayers = hasThermal ? (prefill.layer_count || 0) : 0;
        const thermalTokens = hasThermal ? (prefill.offloaded_tokens_count || 0) : 0;
        const thermalPredictMs = hasThermal ? (prefill.total_ane_predict_ms || 0) : 0;
        const thermalGb = hasThermal ? formatNeuralEngineGigabytes(prefill.weight_payload_bytes || 0) : "";
        const thermalEncoding = hasThermal ? formatNeuralEngineEncodingLabel(prefill.weight_encoding) : "";
        const statusBadge = vision.state === "compiling"
            ? (vision.active_bucket_patches ? `Compiling ${vision.active_bucket_patches.toLocaleString()}p on ANE` : "Compiling vision on ANE")
            : vision.state === "encoding" && vision.active_bucket_patches
                ? `Encoding bucket ${vision.active_bucket_patches.toLocaleString()} · 0 W GPU`
                : hasThermal
                    ? `${vision.layer_count}L ViT + ${thermalLayers}L Mixer OUT · ANE`
                    : `${vision.layer_count}-Layer ViT · 100% Neural Engine`;
        const summary = hasThermal
            ? `Apple Neural Engine runs both the ${vision.layer_count}-layer Vision Transformer (${encodingLabel}, -${savedGb} GPU memory) and ${thermalLayers} Mixer OUT text-prefill layers (${thermalEncoding}, ${thermalGb}, ${prefill.prefill_flops_share_percent || 0}% of prompt math) on full ${prefill.tile_token_count || 512}-token tiles.`
            : `This model's ${vision.layer_count}-layer Vision Transformer (${encodingLabel}) runs entirely on the Apple Neural Engine, freeing ${savedGb} of unified GPU memory for the language layers below.`;
        const facts = [
            { label: "GPU memory saved", value: savedGb, detail: "Vision weights kept out of MLX GPU ceiling" },
            { label: "Images on ANE", value: imagesCount > 0 ? imagesCount.toLocaleString() : "0", detail: imagesCount > 0 ? `${visualTokens.toLocaleString()} visual tokens produced on ANE` : "Ready for the first image request" },
            hasThermal
                ? { label: "Text offload on ANE", value: thermalTokens > 0 ? `${thermalTokens.toLocaleString()} tok` : `${prefill.prefill_flops_share_percent || 0}% math`, detail: thermalTokens > 0 ? `${thermalPredictMs.toLocaleString()} ms ANE across ${thermalLayers}L Mixer OUT` : `${thermalLayers}L Mixer OUT (${thermalEncoding}, ${thermalGb})` }
                : { label: "ANE vision speed", value: typeof vision.last_encode_ms === "number" ? `${vision.last_encode_ms} ms` : "—", detail: avgMs !== null ? `Avg ${avgMs} ms · last bucket ${(vision.last_bucket_patches || 0).toLocaleString()}p` : "Measured on the first encoded image" },
            { label: "Warm ANE buckets", value: idleText, detail: vision.loaded_bucket_count === 0 ? "No buckets resident yet · 0 MB GPU memory" : "Warm on ANE for fast follow-up images (0 MB GPU)" },
        ];
        return {
            isVisible: true,
            isLive: isBusy,
            hasEncoded: imagesCount > 0 || thermalTokens > 0,
            statusBadge,
            summary,
            layerCount: vision.layer_count,
            layerHeading: hasThermal
                ? `${vision.layer_count} Vision Transformer blocks + 2×2 merger & ${thermalLayers}L Mixer OUT on ANE`
                : `${vision.layer_count} Vision Transformer blocks + 2×2 spatial merger on Apple Neural Engine`,
            showsMergerChip: true,
            buckets: neuralEngineVisionBucketEntries(vision),
            bucketCaption: `${(vision.patch_buckets || []).length} multi-function buckets · ${encodingLabel} · 0 ops off ANE`,
            facts,
            flow: neuralEngineFlowNodes(
                hasThermal ? `${vision.layer_count}L Vision + ${thermalLayers}L OUT` : `${vision.layer_count}L Vision Tower`,
                hasThermal ? `-${savedGb} GPU · ${thermalEncoding}` : `${savedGb} off GPU · ${encodingLabel}`,
                statusDocument,
                false,
            ),
            thermalOffloadControl: neuralEngineThermalOffloadControl(statusDocument),
        };
    }

    if (hasThermal) {
        const layers = prefill.layer_count || 0;
        const tileTokens = prefill.tile_token_count || 512;
        const flopsPercent = prefill.prefill_flops_share_percent || 0;
        const weightGb = formatNeuralEngineGigabytes(prefill.weight_payload_bytes || 0);
        const encodingLabel = formatNeuralEngineEncodingLabel(prefill.weight_encoding);
        const offloadedTokens = prefill.offloaded_tokens_count || 0;
        const predictMs = prefill.total_ane_predict_ms || 0;
        return {
            isVisible: true,
            isLive: statusDocument.activity === "prompt_processing",
            hasEncoded: offloadedTokens > 0,
            statusBadge: `${layers}L Mixer OUT · Thermal Offload`,
            summary: `All ${layers} Mixer OUT projections (${encodingLabel}, ${weightGb}) execute on the Apple Neural Engine on full ${tileTokens}-token prompt tiles (${flopsPercent}% of text-prefill math) while the GPU rests.`,
            layerCount: layers,
            layerHeading: `${layers} Mixer OUT decoder projections (${encodingLabel}) on Apple Neural Engine`,
            showsMergerChip: false,
            buckets: [],
            bucketCaption: "",
            facts: [
                { label: "ANE weight footprint", value: weightGb, detail: `${encodingLabel} · ${prefill.loaded_layer_count || layers}/${layers} layers loaded` },
                { label: "Prompt math offloaded", value: `${flopsPercent}%`, detail: `Full ${tileTokens}-token tiles · 0 ops off ANE` },
                { label: "Tokens on ANE", value: offloadedTokens.toLocaleString(), detail: "Prompt tokens offloaded since model loaded" },
                { label: "GPU rest time on ANE", value: `${predictMs.toLocaleString()} ms`, detail: "Cumulative ANE compute time while GPU idles" },
            ],
            flow: neuralEngineFlowNodes(`${layers}L Mixer OUT`, `${weightGb} · ${encodingLabel} · ${tileTokens}t tiles`, statusDocument, false),
            thermalOffloadControl: neuralEngineThermalOffloadControl(statusDocument),
        };
    }

    if (supportsThermalOffloadControl(statusDocument)) {
        return {
            isVisible: true,
            isLive: false,
            hasEncoded: false,
            statusBadge: "Off · GPU only",
            summary: "Pre-baked Apple Neural Engine Mixer OUT thermal offload is switched off for this model. Toggle it back on below to offload 12% of text prefill math onto the Neural Engine.",
            layerCount: 0,
            layerHeading: "",
            showsMergerChip: false,
            buckets: [],
            bucketCaption: "",
            facts: [
                { label: "ANE text offload", value: "Off", detail: "All text prefill running on MLX GPU" },
                { label: "Sidecar ready", value: "Mixer OUT", detail: "Pre-baked weights remain on disk" },
                { label: "Decode impact", value: "None", detail: "Toggle on anytime for cooler GPU prefill" },
                { label: "Status", value: "GPU only", detail: "Applies on next model load" },
            ],
            flow: neuralEngineFlowNodes("Mixer OUT Off", "Paused by user", statusDocument, false),
            thermalOffloadControl: neuralEngineThermalOffloadControl(statusDocument),
        };
    }

    if (prefill && prefill.state === "active") {
        const isPureAne = isPureNeuralEngineModel(prefill);
        const totals = (statusDocument.serving_session && statusDocument.serving_session.neural_engine) || {};
        const memoryGb = formatNeuralEngineGigabytes(prefill.measured_memory_bytes || 0);
        const promptTokens = totals.prompt_token_count || 0;
        const aneTokens = totals.neural_engine_token_count || 0;
        return {
            isVisible: true,
            isLive: isPureAne
                ? Boolean(statusDocument.activity) && statusDocument.activity !== "idle"
                : statusDocument.activity === "prompt_processing",
            hasEncoded: aneTokens > 0,
            statusBadge: isPureAne ? "Pure ANE · 0% GPU" : "Dual-Engine Prefill",
            summary: isPureAne
                ? `All ${prefill.layer_program_count || 0} layers execute on the Apple Neural Engine using ${memoryGb}, keeping the GPU completely free.`
                : `${prefill.layer_program_count || 0} layer programs accelerate long prompts beside the GPU.`,
            layerCount: prefill.layer_program_count || 0,
            layerHeading: `${prefill.layer_program_count || 0} decoder layer programs on Apple Neural Engine`,
            showsMergerChip: false,
            buckets: [],
            bucketCaption: "",
            facts: [
                { label: "ANE program memory", value: memoryGb, detail: isPureAne ? "0% GPU memory used" : "Dedicated Core ML programs" },
                { label: "ANE tokens processed", value: aneTokens.toLocaleString(), detail: promptTokens > 0 ? `of ${promptTokens.toLocaleString()} prompt tokens` : "Since launch" },
                { label: "Execution mode", value: isPureAne ? "100% ANE" : neuralEngineSpeedTile(prefill).value, detail: isPureAne ? "GPU stays free" : "Compared with GPU alone" },
                { label: "Time saved", value: neuralEngineSavedTile(prefill, totals).value, detail: neuralEngineSavedTile(prefill, totals).detail },
            ],
            flow: neuralEngineFlowNodes(
                isPureAne ? "Full Model on ANE" : "Prompt Prefill Offload",
                `${prefill.layer_program_count || 0} compiled programs`,
                statusDocument,
                isPureAne,
            ),
        };
    }

    return { isVisible: false };
}

// While the engines are being compared they alternate chunk by chunk, so this holds one
// label for the whole comparison instead of flickering between two.
function neuralEnginePhaseSuffix(statusDocument) {
    const prefill = statusDocument.neural_engine_prefill;
    if (!prefill || prefill.state === "off") { return ""; }
    if (prefill.state === "thermal_offload") { return " · GPU + Neural Engine (thermal offload)"; }
    if (prefill.state !== "active") { return " · GPU"; }
    if (isPureNeuralEngineModel(prefill)) { return " · Neural Engine"; }
    if (!prefill.measured_speed_percent) { return " · comparing engines"; }
    const totals = (statusDocument.serving_session && statusDocument.serving_session.neural_engine) || {};
    switch (totals.last_chunk_placement) {
        case "both_engines": return " · both engines";
        case "gpu_memory_tight": return " · GPU, memory is tight";
        case undefined:
        case null: return "";
        default: return " · GPU";
    }
}

