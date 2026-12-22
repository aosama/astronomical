//! Catalog contracts for the Qwen4-35B-A3B builds — the oQ4e and oQ6e MTP
//! quantizations plus the oQ4e and Unsloth dynamic 4-bit DFlash2 packages:
//! what the Download Models page advertises must match what the Qwen4 MoE
//! engine serves.

use crate::download_catalog_tests::shipped_entry;
use crate::{DownloadCatalog, DownloadCatalogRole};

const QWEN4_35B_HUGGINGFACE_ID: &str = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp";
const QWEN4_35B_PINNED_REVISION: &str = "1818a053e7a73515b84be7661dd628c4db7e375f";
/// Exact safetensors payload of the 128-shard n-gram table that stays on SSD
/// and is read row by row on demand rather than loaded into MLX memory.
const QWEN4_35B_OFFLOADED_NGRAM_BYTES: u64 = 12_800_286_722;
/// On-disk safetensors payload outside the n-gram table (language backbone,
/// routed experts, vision tower, and MTP head).
const QWEN4_35B_NON_NGRAM_TENSOR_BYTES: u64 = 22_414_733_944;
/// Draft vocabulary output-head rows gathered at load when MTP drafting is enabled.
const QWEN4_35B_DRAFT_VOCABULARY_BYTES: u64 = 54_525_952;
const QWEN4_35B_RESIDENT_WEIGHTS_BYTES: u64 =
    QWEN4_35B_NON_NGRAM_TENSOR_BYTES + QWEN4_35B_DRAFT_VOCABULARY_BYTES;
/// Core payload + bootstrap context reserve + one complete expert layer + one
/// routed decode page + MTP head + draft vocabulary rows.
const QWEN4_35B_STREAMING_FLOOR_BYTES: u64 = 4_923_864_730;
const QWEN4_35B_CONTEXT_WINDOW_TOKENS: u32 = 1_048_576;

/// Positive: the shipped entry pins the reviewed commit, declares vision,
/// reasoning, tool use, and 1M context, and downloads the native tiktoken
/// vocabulary, processor configs, and all seven weight shards.
#[test]
fn should_ship_qwen4_35b_a3b_oq4e_mtp_with_vision_1m_context_and_pinned_revision() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let qwen4_entry = shipped_entry(&download_catalog, QWEN4_35B_HUGGINGFACE_ID);

    assert_eq!(qwen4_entry.revision(), QWEN4_35B_PINNED_REVISION);
    assert_eq!(qwen4_entry.family().as_str(), "qwen3_5");
    assert_eq!(qwen4_entry.role(), DownloadCatalogRole::Chat);
    assert!(!qwen4_entry.experimental() && !qwen4_entry.get_started());
    assert_eq!(qwen4_entry.upstream_license(), Some("Apache-2.0"));

    let capabilities = qwen4_entry.capabilities();
    assert!(capabilities.supports_reasoning);
    assert!(capabilities.supports_vision);
    assert!(capabilities.supports_tool_calls);
    assert_eq!(
        capabilities.context_window,
        Some(QWEN4_35B_CONTEXT_WINDOW_TOKENS)
    );

    let download_selection = qwen4_entry.download_path_selection();
    for required_artifact_path in [
        "config.json",
        "tiktoken.model",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "model.safetensors.index.json",
        "model-00001-of-00007.safetensors",
        "model-00007-of-00007.safetensors",
    ] {
        assert!(
            download_selection.includes(required_artifact_path),
            "{required_artifact_path} must be part of every Qwen4-35B-A3B download"
        );
    }
}

/// Boundary: disk size includes the ~11.92 GB n-gram table stored on SSD,
/// while memory reflects only the in-memory weights plus `mlx_working_buffers` so
/// Observatory shows a truthful fit on 32 GB Macs and streams on smaller Macs.
#[test]
fn should_count_offloaded_ngram_table_in_disk_size_but_not_in_memory_footprint() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let qwen4_entry = shipped_entry(&download_catalog, QWEN4_35B_HUGGINGFACE_ID);

    assert!(
        qwen4_entry.approximate_size_bytes()
            >= QWEN4_35B_NON_NGRAM_TENSOR_BYTES + QWEN4_35B_OFFLOADED_NGRAM_BYTES,
        "disk size must cover both the non-n-gram tensors and the SSD-resident n-gram table"
    );
    assert!(
        qwen4_entry.approximate_memory_bytes() > QWEN4_35B_RESIDENT_WEIGHTS_BYTES,
        "memory footprint must include mlx_working_buffers headroom above resident weights"
    );
    assert!(
        qwen4_entry.approximate_memory_bytes() < qwen4_entry.approximate_size_bytes(),
        "memory footprint must exclude the SSD-resident n-gram table"
    );
    let streaming_floor_bytes = qwen4_entry
        .minimum_memory_bytes()
        .expect("Qwen4-35B-A3B must declare its expert-streaming floor");
    assert_eq!(streaming_floor_bytes, QWEN4_35B_STREAMING_FLOOR_BYTES);
    assert!(streaming_floor_bytes < qwen4_entry.approximate_memory_bytes());
}

const QWEN4_35B_OQ6E_HUGGINGFACE_ID: &str = "mlx-community/Qwen4-35B-A3B-oQ6e-mtp";
const QWEN4_35B_OQ6E_PINNED_REVISION: &str = "d60cd0314fde847dc6e2eae7ed757006fefbb7ed";
/// Exact safetensors payload of the 128-shard n-gram table that stays on SSD
/// and is read row by row on demand rather than loaded into MLX memory.
const QWEN4_35B_OQ6E_OFFLOADED_NGRAM_BYTES: u64 = 17_920_401_408;
/// On-disk safetensors payload outside the n-gram table (language backbone,
/// routed experts, vision tower, and MTP head), as `cargo xtask
/// catalog-numbers` reads it from the artifact's headers.
const QWEN4_35B_OQ6E_NON_NGRAM_TENSOR_BYTES: u64 = 30_796_264_058;
/// Draft vocabulary output-head rows gathered at load when MTP drafting is
/// enabled; oQ6e's wider quantized rows make it larger than oQ4e's.
const QWEN4_35B_OQ6E_DRAFT_VOCABULARY_BYTES: u64 = 71_303_168;
const QWEN4_35B_OQ6E_RESIDENT_WEIGHTS_BYTES: u64 =
    QWEN4_35B_OQ6E_NON_NGRAM_TENSOR_BYTES + QWEN4_35B_OQ6E_DRAFT_VOCABULARY_BYTES;
/// Core payload + bootstrap context reserve + one complete expert layer + one
/// routed decode page + MTP head + draft vocabulary rows.
const QWEN4_35B_OQ6E_STREAMING_FLOOR_BYTES: u64 = 5_476_726_426;
const QWEN4_35B_OQ6E_CONTEXT_WINDOW_TOKENS: u32 = 1_048_576;

/// Positive: the shipped oQ6e entry pins the reviewed commit, declares vision,
/// reasoning, tool use, and 1M context, and downloads the native tiktoken
/// vocabulary, processor configs, and all ten weight shards.
#[test]
fn should_ship_qwen4_35b_a3b_oq6e_mtp_with_vision_1m_context_and_pinned_revision() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let qwen4_oq6e_entry = shipped_entry(&download_catalog, QWEN4_35B_OQ6E_HUGGINGFACE_ID);

    assert_eq!(qwen4_oq6e_entry.revision(), QWEN4_35B_OQ6E_PINNED_REVISION);
    assert_eq!(qwen4_oq6e_entry.family().as_str(), "qwen3_5");
    assert_eq!(qwen4_oq6e_entry.role(), DownloadCatalogRole::Chat);
    assert!(!qwen4_oq6e_entry.experimental() && !qwen4_oq6e_entry.get_started());
    assert_eq!(qwen4_oq6e_entry.upstream_license(), Some("Apache-2.0"));

    let capabilities = qwen4_oq6e_entry.capabilities();
    assert!(capabilities.supports_reasoning);
    assert!(capabilities.supports_vision);
    assert!(capabilities.supports_tool_calls);
    assert_eq!(
        capabilities.context_window,
        Some(QWEN4_35B_OQ6E_CONTEXT_WINDOW_TOKENS)
    );

    let download_selection = qwen4_oq6e_entry.download_path_selection();
    for required_artifact_path in [
        "config.json",
        "tiktoken.model",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "model.safetensors.index.json",
        "model-00001-of-00010.safetensors",
        "model-00010-of-00010.safetensors",
    ] {
        assert!(
            download_selection.includes(required_artifact_path),
            "{required_artifact_path} must be part of every Qwen4-35B-A3B-oQ6e-mtp download"
        );
    }
}

/// Boundary: disk size includes the ~16.69 GB n-gram table stored on SSD,
/// while memory reflects only the in-memory weights plus the measured
/// `mlx_working_buffers` headroom, so Observatory shows a truthful fit on
/// 48 GB Macs and streams on smaller Macs.
#[test]
fn should_count_the_oq6e_ngram_table_in_disk_size_but_not_in_memory_footprint() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let qwen4_oq6e_entry = shipped_entry(&download_catalog, QWEN4_35B_OQ6E_HUGGINGFACE_ID);

    assert!(
        qwen4_oq6e_entry.approximate_size_bytes()
            >= QWEN4_35B_OQ6E_NON_NGRAM_TENSOR_BYTES + QWEN4_35B_OQ6E_OFFLOADED_NGRAM_BYTES,
        "disk size must cover both the non-n-gram tensors and the SSD-resident n-gram table"
    );
    assert!(
        qwen4_oq6e_entry.approximate_memory_bytes() > QWEN4_35B_OQ6E_RESIDENT_WEIGHTS_BYTES,
        "memory footprint must include mlx_working_buffers headroom above resident weights"
    );
    assert!(
        qwen4_oq6e_entry.approximate_memory_bytes() < qwen4_oq6e_entry.approximate_size_bytes(),
        "memory footprint must exclude the SSD-resident n-gram table"
    );
    let streaming_floor_bytes = qwen4_oq6e_entry
        .minimum_memory_bytes()
        .expect("Qwen4-35B-A3B-oQ6e-mtp must declare its expert-streaming floor");
    assert_eq!(streaming_floor_bytes, QWEN4_35B_OQ6E_STREAMING_FLOOR_BYTES);
    assert!(streaming_floor_bytes < qwen4_oq6e_entry.approximate_memory_bytes());
}

const QWEN4_35B_OQ4E_DFLASH2_HUGGINGFACE_ID: &str = "ahmedihamdy/Qwen4-35B-A3B-oQ4e-vision-DFLASH2";
const QWEN4_35B_OQ4E_DFLASH2_PINNED_REVISION: &str = "18cb2850e4329f70e6b2d48f8e86eb9d02b006ca";
/// Packed `drafter/model.safetensors` produced by `astronomical quantize drafter`
/// from `incoai/Qwen4-35B-A3B-DFlash2`.
const QWEN4_35B_PACKED_DRAFTER_BYTES: u64 = 405_214_103;
const QWEN4_35B_OQ4E_DFLASH2_STREAMING_FLOOR_BYTES: u64 =
    QWEN4_35B_STREAMING_FLOOR_BYTES + QWEN4_35B_PACKED_DRAFTER_BYTES;

/// Positive: the DFlash2 package pins the published commit, declares vision,
/// reasoning, tool use, and 1M context, and downloads the bundled `drafter/`
/// weights alongside the target shards and vision configs.
#[test]
fn should_ship_qwen4_35b_a3b_oq4e_vision_dflash2_with_bundled_drafter_and_vision() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let package_entry = shipped_entry(&download_catalog, QWEN4_35B_OQ4E_DFLASH2_HUGGINGFACE_ID);

    assert_eq!(
        package_entry.revision(),
        QWEN4_35B_OQ4E_DFLASH2_PINNED_REVISION
    );
    assert!(package_entry.build().is_none());
    assert_eq!(package_entry.family().as_str(), "qwen3_5");
    assert_eq!(package_entry.role(), DownloadCatalogRole::Chat);
    assert!(!package_entry.experimental() && !package_entry.get_started());
    assert_eq!(package_entry.upstream_license(), Some("Apache-2.0"));

    let capabilities = package_entry.capabilities();
    assert!(capabilities.supports_reasoning);
    assert!(capabilities.supports_vision);
    assert!(capabilities.supports_tool_calls);
    assert_eq!(
        capabilities.context_window,
        Some(QWEN4_35B_CONTEXT_WINDOW_TOKENS)
    );

    let download_selection = package_entry.download_path_selection();
    for required_artifact_path in [
        "config.json",
        "tiktoken.model",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "model.safetensors.index.json",
        "model-00001-of-00007.safetensors",
        "model-00007-of-00007.safetensors",
        "drafter/config.json",
        "drafter/model.safetensors",
    ] {
        assert!(
            download_selection.includes(required_artifact_path),
            "{required_artifact_path} must be part of every Qwen4-35B-A3B-oQ4e-vision-DFLASH2 download"
        );
    }
}

/// Boundary: disk size, full memory, and streaming floor all include the
/// packed 4-bit drafter while keeping the SSD-resident n-gram table out of
/// the resident memory footprint.
#[test]
fn should_count_the_packed_drafter_and_exclude_ssd_ngram_table_for_qwen4_dflash2() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let target_entry = shipped_entry(&download_catalog, QWEN4_35B_HUGGINGFACE_ID);
    let package_entry = shipped_entry(&download_catalog, QWEN4_35B_OQ4E_DFLASH2_HUGGINGFACE_ID);

    assert!(
        package_entry.approximate_size_bytes()
            >= target_entry.approximate_size_bytes() + QWEN4_35B_PACKED_DRAFTER_BYTES,
        "disk size must cover the target checkpoint plus the packed drafter"
    );
    assert_eq!(
        package_entry.approximate_memory_bytes(),
        target_entry.approximate_memory_bytes() + QWEN4_35B_PACKED_DRAFTER_BYTES
    );
    assert!(
        package_entry.approximate_memory_bytes() < package_entry.approximate_size_bytes(),
        "memory footprint must exclude the SSD-resident n-gram table"
    );
    let streaming_floor_bytes = package_entry
        .minimum_memory_bytes()
        .expect("Qwen4-35B-A3B-oQ4e-vision-DFLASH2 must declare its streaming floor");
    assert_eq!(
        streaming_floor_bytes,
        QWEN4_35B_OQ4E_DFLASH2_STREAMING_FLOOR_BYTES
    );
    assert!(streaming_floor_bytes < package_entry.approximate_memory_bytes());
}

const QWEN4_35B_UNSLOTH_DFLASH2_HUGGINGFACE_ID: &str =
    "ahmedihamdy/Qwen4-35B-A3B-Unsloth-4bit-vision-DFLASH2";
const QWEN4_35B_UNSLOTH_DFLASH2_PINNED_REVISION: &str = "e3c051415e5ef5b27a7e6fd292592329a5efd5f4";
/// Exact safetensors payload of the 128-shard n-gram table in Unsloth's dynamic
/// 4-bit MLX checkpoint that stays on SSD rather than loading into MLX memory.
const QWEN4_35B_UNSLOTH_OFFLOADED_NGRAM_BYTES: u64 = 11_520_258_048;
/// Non-n-gram target safetensors payload (language backbone, 5-bit/4-bit routed
/// experts, 8-bit lm_head/attention/shared experts, BF16 vision tower, and MTP
/// head), as `cargo xtask catalog-numbers` reads it from the artifact's headers.
const QWEN4_35B_UNSLOTH_NON_NGRAM_TENSOR_BYTES: u64 = 23_921_635_960;
/// Draft vocabulary output-head rows gathered at load when MTP drafting is enabled.
const QWEN4_35B_UNSLOTH_DRAFT_VOCABULARY_BYTES: u64 = 71_303_168;
/// Packed `drafter/model.safetensors` produced by `astronomical quantize drafter`
/// from `RedHatAI/Qwen4-35B-A3B-speculator.dflash2`.
const QWEN4_35B_REDHAT_PACKED_DRAFTER_BYTES: u64 = 431_758_720;
const QWEN4_35B_UNSLOTH_RESIDENT_WEIGHTS_BYTES: u64 = QWEN4_35B_UNSLOTH_NON_NGRAM_TENSOR_BYTES
    + QWEN4_35B_UNSLOTH_DRAFT_VOCABULARY_BYTES
    + QWEN4_35B_REDHAT_PACKED_DRAFTER_BYTES;
/// Target streaming floor (`5,139,969,688` bytes from `catalog-numbers`) plus
/// the packed 4-bit RedHatAI DFlash2 drafter.
const QWEN4_35B_UNSLOTH_DFLASH2_STREAMING_FLOOR_BYTES: u64 =
    5_139_969_688 + QWEN4_35B_REDHAT_PACKED_DRAFTER_BYTES;

/// Positive: the Unsloth dynamic 4-bit + RedHatAI DFlash2 package pins the
/// published commit, declares vision, reasoning, tool use, and 1M context, and
/// downloads the target shards, BF16 vision tower, native tiktoken vocabulary,
/// and bundled `drafter/` weights.
#[test]
fn should_ship_qwen4_35b_a3b_unsloth_4bit_vision_dflash2_with_bundled_drafter_and_vision() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let package_entry = shipped_entry(&download_catalog, QWEN4_35B_UNSLOTH_DFLASH2_HUGGINGFACE_ID);

    assert_eq!(
        package_entry.revision(),
        QWEN4_35B_UNSLOTH_DFLASH2_PINNED_REVISION
    );
    assert!(package_entry.build().is_none());
    assert_eq!(package_entry.family().as_str(), "qwen3_5");
    assert_eq!(package_entry.role(), DownloadCatalogRole::Chat);
    assert!(!package_entry.experimental() && !package_entry.get_started());
    assert_eq!(package_entry.upstream_license(), Some("Apache-2.0"));

    let capabilities = package_entry.capabilities();
    assert!(capabilities.supports_reasoning);
    assert!(capabilities.supports_vision);
    assert!(capabilities.supports_tool_calls);
    assert_eq!(
        capabilities.context_window,
        Some(QWEN4_35B_CONTEXT_WINDOW_TOKENS)
    );

    let download_selection = package_entry.download_path_selection();
    for required_artifact_path in [
        "config.json",
        "tiktoken.model",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "model.safetensors.index.json",
        "model-00001-of-00007.safetensors",
        "model-00007-of-00007.safetensors",
        "model-vision.safetensors",
        "model-mtp.safetensors",
        "drafter/config.json",
        "drafter/model.safetensors",
    ] {
        assert!(
            download_selection.includes(required_artifact_path),
            "{required_artifact_path} must be part of every Qwen4-35B-A3B-Unsloth-4bit-vision-DFLASH2 download"
        );
    }
}

/// Boundary: disk size includes the SSD-resident n-gram table and packed
/// RedHatAI drafter, while resident memory excludes the n-gram table and adds
/// measured `mlx_working_buffers` headroom above the resident weights.
#[test]
fn should_count_unsloth_packed_drafter_and_exclude_ssd_ngram_table_for_qwen4_dflash2() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let package_entry = shipped_entry(&download_catalog, QWEN4_35B_UNSLOTH_DFLASH2_HUGGINGFACE_ID);

    assert!(
        package_entry.approximate_size_bytes()
            >= QWEN4_35B_UNSLOTH_NON_NGRAM_TENSOR_BYTES
                + QWEN4_35B_UNSLOTH_OFFLOADED_NGRAM_BYTES
                + QWEN4_35B_REDHAT_PACKED_DRAFTER_BYTES,
        "disk size must cover the target shards, SSD n-gram table, vision/MTP, and packed drafter"
    );
    assert!(
        package_entry.approximate_memory_bytes() > QWEN4_35B_UNSLOTH_RESIDENT_WEIGHTS_BYTES,
        "memory footprint must include measured mlx_working_buffers headroom above resident weights"
    );
    assert!(
        package_entry.approximate_memory_bytes() < package_entry.approximate_size_bytes(),
        "memory footprint must exclude the SSD-resident n-gram table"
    );
    let streaming_floor_bytes = package_entry
        .minimum_memory_bytes()
        .expect("Qwen4-35B-A3B-Unsloth-4bit-vision-DFLASH2 must declare its streaming floor");
    assert_eq!(
        streaming_floor_bytes,
        QWEN4_35B_UNSLOTH_DFLASH2_STREAMING_FLOOR_BYTES
    );
    assert!(streaming_floor_bytes < package_entry.approximate_memory_bytes());
}
