//! Unit tests for active Apple Neural Engine wired-memory accounting and
//! Tier 1 / Tier 2 reclamation primitives on `Qwen3_5OptionalAccelerators`
//! (issue #3002).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::{
    active_ane_prefill_wired_bytes_for, clear_idle_prefill_output_slab_pools,
    has_attached_prefill_handles_for, prefill_admission_program_bytes_for,
    release_all_prefill_handles_for, set_all_prefill_paused_for, sidecar_planned_program_bytes,
};
use crate::qwen3_5_core::artifacts::{QwenAnePrefillManifest, ValidatedQwenAnePrefillSidecar};
use crate::qwen3_5_core::model::attention::attention_in_engine::{
    AttentionInEngine, AttentionInTelemetry,
};
use crate::qwen3_5_core::model::attention::mixer_out_engine::{
    AneOverlapTileRequest, AnePrefillEngineTelemetry, PreparedAneOverlapTiles,
};
use crate::qwen3_5_core::model::attention::shared_expert_engine::{
    SharedExpertOverlapEngine, SharedExpertOverlapTelemetry,
};
use crate::qwen3_5_core::model::loading::optional_accelerators::Qwen3_5OptionalAccelerators;

const MIB: u64 = 1_024 * 1_024;

#[derive(Debug)]
struct StubAneSliceCounters {
    loaded_layers: AtomicUsize,
    clear_slab_calls: AtomicUsize,
    release_calls: AtomicUsize,
    paused: AtomicBool,
}

impl StubAneSliceCounters {
    fn new(loaded_layers: usize) -> Arc<Self> {
        Arc::new(Self {
            loaded_layers: AtomicUsize::new(loaded_layers),
            clear_slab_calls: AtomicUsize::new(0),
            release_calls: AtomicUsize::new(0),
            paused: AtomicBool::new(false),
        })
    }

    fn release(&self) -> usize {
        self.release_calls.fetch_add(1, Ordering::Relaxed);
        self.loaded_layers.swap(0, Ordering::Relaxed)
    }

    fn telemetry(&self) -> AnePrefillEngineTelemetry {
        AnePrefillEngineTelemetry {
            tile_token_count: 512,
            layer_count: 40,
            loaded_layer_count: self.loaded_layers.load(Ordering::Relaxed),
            ..AnePrefillEngineTelemetry::default()
        }
    }
}

#[derive(Debug)]
struct StubAneSlice(Arc<StubAneSliceCounters>);

impl SharedExpertOverlapEngine for StubAneSlice {
    fn tile_token_count(&self) -> usize {
        512
    }
    fn handles(&self, _token_count: i32) -> bool {
        !self.0.paused.load(Ordering::Relaxed)
    }
    fn is_fail_closed(&self) -> bool {
        false
    }
    fn prepare_and_flush_cb1(
        &self,
        _request: AneOverlapTileRequest<'_>,
    ) -> Result<Box<dyn PreparedAneOverlapTiles>, String> {
        Err("stub engine does not execute".to_owned())
    }
    fn release_loaded_layers(&self) -> usize {
        self.0.release()
    }
    fn clear_output_slab_pool(&self) {
        self.0.clear_slab_calls.fetch_add(1, Ordering::Relaxed);
    }
    fn set_paused(&self, is_paused: bool) {
        self.0.paused.store(is_paused, Ordering::Relaxed);
    }
    fn has_failed(&self) -> bool {
        false
    }
    fn telemetry_snapshot(&self) -> SharedExpertOverlapTelemetry {
        self.0.telemetry()
    }
}

impl AttentionInEngine for StubAneSlice {
    fn tile_token_count(&self) -> usize {
        512
    }
    fn is_fail_closed(&self) -> bool {
        false
    }
    fn release_loaded_layers(&self) -> usize {
        self.0.release()
    }
    fn clear_output_slab_pool(&self) {
        self.0.clear_slab_calls.fetch_add(1, Ordering::Relaxed);
    }
    fn set_paused(&self, is_paused: bool) {
        self.0.paused.store(is_paused, Ordering::Relaxed);
    }
    fn has_failed(&self) -> bool {
        false
    }
    fn telemetry_snapshot(&self) -> AttentionInTelemetry {
        self.0.telemetry()
    }
}

fn stub_sidecar(sidecar_payload_bytes: u64) -> ValidatedQwenAnePrefillSidecar {
    let manifest: QwenAnePrefillManifest = serde_json::from_value(serde_json::json!({
        "format_version": 2,
        "source_revision": "rev-test",
        "layer_count": 40,
        "shared_expert": {
            "package_file": "shared_expert.mlpackage",
            "hidden_channels": 2048,
            "intermediate_channels": 512,
            "tile_token_count": 512,
            "weight_encoding": "fp16",
            "contraction_part_width": 2048,
            "minimum_apple_silicon_generation": 1
        },
        "attn_gate": {
            "package_file": "in_proj_z.mlpackage",
            "input_channels": 2048,
            "output_channels": 4096,
            "layer_indices": (0..40).collect::<Vec<usize>>(),
            "tile_token_count": 512,
            "weight_encoding": "pre_scaled_w8_a8",
            "contraction_part_width": 2048,
            "minimum_apple_silicon_generation": 2
        },
        "content_sha256": "manifest-content-sha"
    }))
    .expect("stub sidecar manifest JSON must parse");
    ValidatedQwenAnePrefillSidecar {
        manifest,
        manifest_sha256: "manifest-sha".to_owned(),
        sidecar_payload_bytes,
        model_directory: std::path::PathBuf::from("/nonexistent-test-model"),
    }
}

#[test]
fn should_report_zero_wired_bytes_when_no_ane_prefill_engines_are_attached() {
    let acc = Qwen3_5OptionalAccelerators::default();
    assert!(!has_attached_prefill_handles_for(&acc));
    assert_eq!(active_ane_prefill_wired_bytes_for(&acc), 0);
    assert_eq!(prefill_admission_program_bytes_for(&acc), 0);
}

#[test]
fn should_account_sidecar_plus_ping_pong_surfaces_and_run_tier1_and_tier2_reclamation() {
    let se_counters = StubAneSliceCounters::new(40);
    let gate_counters = StubAneSliceCounters::new(40);
    let sidecar_bytes = 550 * MIB;
    let mut acc = Qwen3_5OptionalAccelerators {
        ane_prefill_sidecar: Some(stub_sidecar(sidecar_bytes)),
        shared_expert_overlap_engine: Some(Box::new(StubAneSlice(Arc::clone(&se_counters)))),
        attention_in_engine: Some(Box::new(StubAneSlice(Arc::clone(&gate_counters)))),
        ..Qwen3_5OptionalAccelerators::default()
    };

    assert!(has_attached_prefill_handles_for(&acc));
    assert_eq!(
        sidecar_planned_program_bytes(acc.ane_prefill_sidecar.as_ref().expect("sidecar")),
        sidecar_bytes + 20 * MIB
    );
    assert_eq!(
        active_ane_prefill_wired_bytes_for(&acc),
        sidecar_bytes + 20 * MIB
    );

    // Tier 1: clears idle output slab pools without unloading compiled layers.
    clear_idle_prefill_output_slab_pools(&acc);
    assert_eq!(se_counters.clear_slab_calls.load(Ordering::Relaxed), 1);
    assert_eq!(gate_counters.clear_slab_calls.load(Ordering::Relaxed), 1);
    assert_eq!(se_counters.release_calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        active_ane_prefill_wired_bytes_for(&acc),
        sidecar_bytes + 20 * MIB
    );

    // Mid-request Tier 2 pause: stops dispatching new spans before settlement.
    set_all_prefill_paused_for(&acc, true);
    assert!(se_counters.paused.load(Ordering::Relaxed));
    assert!(gate_counters.paused.load(Ordering::Relaxed));

    // Tier 2 release: drops handles and brings wired bytes cleanly to zero,
    // while planned admission bytes stay known for Tier 3 re-admission.
    assert_eq!(release_all_prefill_handles_for(&mut acc), 80);
    assert_eq!(se_counters.release_calls.load(Ordering::Relaxed), 1);
    assert_eq!(gate_counters.release_calls.load(Ordering::Relaxed), 1);
    assert!(!has_attached_prefill_handles_for(&acc));
    assert_eq!(active_ane_prefill_wired_bytes_for(&acc), 0);
    assert_eq!(
        prefill_admission_program_bytes_for(&acc),
        sidecar_bytes + 20 * MIB
    );
}

#[test]
fn should_account_full_attention_in_surfaces_when_paired_with_shared_expert() {
    let se_counters = StubAneSliceCounters::new(40);
    let attn_in_counters = StubAneSliceCounters::new(40);
    let sidecar_bytes = 1_800 * MIB;
    let manifest: QwenAnePrefillManifest = serde_json::from_value(serde_json::json!({
        "format_version": 1,
        "source_revision": "rev-v15",
        "layer_count": 40,
        "shared_expert": {
            "package_file": "shared_expert.mlpackage",
            "hidden_channels": 2048,
            "intermediate_channels": 512,
            "tile_token_count": 512,
            "weight_encoding": "fp16",
            "contraction_part_width": 2048,
            "minimum_apple_silicon_generation": 1
        },
        "attn_in": {
            "package_file": "attn_in.mlpackage",
            "input_channels": 2048,
            "layer_output_channels": vec![12_352; 40],
            "tile_token_count": 512,
            "weight_encoding": "pre_scaled_w8_a8",
            "contraction_part_width": 2048,
            "minimum_apple_silicon_generation": 2
        },
        "content_sha256": "manifest-v15-sha"
    }))
    .expect("v1.5 sidecar manifest JSON must parse");
    let sidecar = ValidatedQwenAnePrefillSidecar {
        manifest,
        manifest_sha256: "v15-sha".to_owned(),
        sidecar_payload_bytes: sidecar_bytes,
        model_directory: std::path::PathBuf::from("/nonexistent-v15-model"),
    };
    let acc = Qwen3_5OptionalAccelerators {
        ane_prefill_sidecar: Some(sidecar),
        shared_expert_overlap_engine: Some(Box::new(StubAneSlice(se_counters))),
        attention_in_engine: Some(Box::new(StubAneSlice(attn_in_counters))),
        ..Qwen3_5OptionalAccelerators::default()
    };
    // 8 MiB Shared Expert + 52 MiB Attention-IN = 60 MiB ping-pong surfaces.
    assert_eq!(
        sidecar_planned_program_bytes(acc.ane_prefill_sidecar.as_ref().expect("sidecar")),
        sidecar_bytes + 60 * MIB
    );
    assert_eq!(
        active_ane_prefill_wired_bytes_for(&acc),
        sidecar_bytes + 60 * MIB
    );
}
