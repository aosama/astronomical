//! Catalog contract for `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`: what the
//! Download Models page advertises must match what the Qwen4 MoE engine serves.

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
    assert_eq!(
        qwen4_entry.quantization_label(),
        Some("oQ4e mixed-precision 4/6/8-bit (affine, group 64)")
    );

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

/// Negative: Qwen4-35B-A3B serves images through its vision tower, so neither
/// its summary nor its description may claim text-only serving or omit the
/// SSD-resident n-gram behavior that explains why disk exceeds memory.
#[test]
fn should_describe_qwen4_35b_a3b_oq4e_mtp_without_text_only_caveat() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let qwen4_entry = shipped_entry(&download_catalog, QWEN4_35B_HUGGINGFACE_ID);

    let summary_lowercase = qwen4_entry
        .summary()
        .expect("Qwen4-35B-A3B should carry a one-line summary")
        .to_lowercase();
    let description_lowercase = qwen4_entry
        .description()
        .expect("Qwen4-35B-A3B should carry a description")
        .to_lowercase();

    for shown_text in [&summary_lowercase, &description_lowercase] {
        assert!(!shown_text.contains("text only"));
        assert!(shown_text.contains("vision"));
        assert!(shown_text.contains("n-gram"));
        assert!(shown_text.contains("ssd"));
    }
}
