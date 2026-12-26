//! The folded ternary family's catalog entries. Since #2595 the shared Qwen
//! 3.5 core serves these packs, with their vision tower and a bundled DFlash
//! drafter, so the entries must say what each download really does.

use crate::DownloadCatalog;
use crate::download_catalog_tests::shipped_entry;

const FOLDED_TERNARY_FAMILY: &str = "prism_hadamard_qwen35";

/// The packed drafter alone is about 1.2 GB, so a package that ships one
/// must declare more than its target's 8 GB of weights.
const FOLDED_TARGET_WEIGHTS_BYTES: u64 = 8_595_477_990;

#[test]
fn should_offer_the_bonsai_2_5_package_with_vision_and_its_drafter() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let package_entry = shipped_entry(
        &download_catalog,
        "ahmedihamdy/Ternary-Bonsai-2.5-27B-MLX-2bit-vision-DFLASH2",
    );
    assert_eq!(package_entry.family().as_str(), FOLDED_TERNARY_FAMILY);
    assert_eq!(package_entry.revision().len(), 40);
    assert!(package_entry.capabilities().supports_vision);
    let selection = package_entry.download_path_selection();
    assert!(selection.includes("drafter/model.safetensors"));
    assert!(selection.includes("drafter/config.json"));
    assert!(selection.includes("hadamard.json"));
    assert!(package_entry.approximate_size_bytes() > FOLDED_TARGET_WEIGHTS_BYTES);
}

/// Ternary Bonsai 2.5 supersedes Bonsai 2 at 27B, so the catalog offers the
/// 2.5 package alone rather than two 27B Bonsai builds side by side.
#[test]
fn should_offer_bonsai_2_5_as_the_only_27b_bonsai() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let bonsai_27b_ids: Vec<&str> = download_catalog
        .entries()
        .iter()
        .map(crate::DownloadCatalogEntry::huggingface_id)
        .filter(|huggingface_id| {
            huggingface_id.contains("Bonsai") && huggingface_id.contains("27B")
        })
        .collect();
    assert_eq!(
        bonsai_27b_ids,
        ["ahmedihamdy/Ternary-Bonsai-2.5-27B-MLX-2bit-vision-DFLASH2"]
    );
}

/// Bonsai 2.5 is the 27B, the smaller MLX packs are Bonsai 2, and the
/// pre-compiled pure-ANE 2B, 4B, and 9B bundles join them as first-class chat
/// models in the complete Bonsai lineup the catalog offers.
#[test]
fn should_offer_only_the_shipped_bonsai_packs() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let mut bonsai_ids: Vec<&str> = download_catalog
        .entries()
        .iter()
        .map(crate::DownloadCatalogEntry::huggingface_id)
        .filter(|huggingface_id| huggingface_id.contains("Bonsai"))
        .collect();
    bonsai_ids.sort_unstable();
    assert_eq!(
        bonsai_ids,
        [
            "ahmedihamdy/Ternary-Bonsai-2-2B-ANE-vision-DFLASH2",
            "ahmedihamdy/Ternary-Bonsai-2-2B-MLX-2bit-vision-DFLASH2",
            "ahmedihamdy/Ternary-Bonsai-2-4B-ANE-vision-DFLASH2",
            "ahmedihamdy/Ternary-Bonsai-2-4B-MLX-2bit-vision-DFLASH2",
            "ahmedihamdy/Ternary-Bonsai-2-9B-ANE-vision-DFLASH2",
            "ahmedihamdy/Ternary-Bonsai-2-9B-MLX-2bit-vision-DFLASH2",
            "ahmedihamdy/Ternary-Bonsai-2.5-27B-MLX-2bit-vision-DFLASH2",
            "prism-ml/Ternary-Bonsai-2-2B-mlx-2bit",
            "prism-ml/Ternary-Bonsai-2-4B-mlx-2bit",
            "prism-ml/Ternary-Bonsai-2-9B-mlx-2bit",
        ]
    );
}

/// The pre-compiled pure-ANE Ternary Bonsai 2 2B, 4B, and 9B bundles ship as
/// first-class chat models with a 131,072-token (128K) context window and
/// select their `.mlmodelc` directories, packed lexicons, and manifest.
#[test]
fn should_offer_the_pure_ane_bonsai_chat_bundles() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let cases: [(&str, &[&str]); 3] = [
        (
            "ahmedihamdy/Ternary-Bonsai-2-2B-ANE-vision-DFLASH2",
            &["chunk_00.mlmodelc/model.mil", "chunk_01.mlmodelc/model.mil"],
        ),
        (
            "ahmedihamdy/Ternary-Bonsai-2-4B-ANE-vision-DFLASH2",
            &[
                "chunk_00.mlmodelc/model.mil",
                "chunk_01.mlmodelc/model.mil",
                "chunk_02.mlmodelc/model.mil",
                "chunk_03.mlmodelc/model.mil",
            ],
        ),
        (
            "ahmedihamdy/Ternary-Bonsai-2-9B-ANE-vision-DFLASH2",
            &[
                "chunk_00.mlmodelc/model.mil",
                "chunk_01.mlmodelc/model.mil",
                "chunk_02.mlmodelc/model.mil",
                "chunk_03.mlmodelc/model.mil",
                "lm_head.bin",
            ],
        ),
    ];
    let mut ane_memory_bytes = Vec::new();
    for (repo_id, model_specific_paths) in cases {
        let ane_entry = shipped_entry(&download_catalog, repo_id);
        assert_eq!(ane_entry.family().as_str(), "bonsai_ane");
        assert_eq!(ane_entry.revision().len(), 40);
        assert!(!ane_entry.experimental());
        assert!(!ane_entry.get_started());
        assert!(!ane_entry.suggested_on_models_page());
        assert!(ane_entry.capabilities().supports_reasoning);
        assert!(ane_entry.capabilities().supports_vision);
        assert!(ane_entry.capabilities().supports_tool_calls);
        assert_eq!(ane_entry.capabilities().context_window, Some(131_072));
        assert_eq!(ane_entry.upstream_license(), Some("Apache-2.0"));
        assert!(ane_entry.approximate_memory_bytes() > ane_entry.approximate_size_bytes());
        let selection = ane_entry.download_path_selection();
        for required in [
            "astronomical-ane-model.json",
            "drafter.mlmodelc/model.mil",
            "embed_tokens.bin",
            "output_head.mlmodelc/model.mil",
            "selector_codebooks.bin",
            "vision_pos_embed.bin",
            "vision_tower.mlmodelc/model.mil",
            "tokenizer.json",
        ]
        .iter()
        .chain(model_specific_paths.iter())
        {
            assert!(selection.includes(required), "{repo_id} missing {required}");
        }
        ane_memory_bytes.push(ane_entry.approximate_memory_bytes());
    }
    assert!(ane_memory_bytes[0] < ane_memory_bytes[1] && ane_memory_bytes[1] < ane_memory_bytes[2]);
}

/// The Get started chat pick is Ternary Bonsai 2 2B. The Library and the
/// first-run journey recommend that one model for chat.
#[test]
fn should_recommend_the_bonsai_2b_as_the_chat_get_started_pick() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let mut chat_pick_id = None;
    for catalog_entry in download_catalog.entries() {
        if catalog_entry.get_started() && catalog_entry.role().as_str() == "chat" {
            chat_pick_id = Some(catalog_entry.huggingface_id());
        }
    }
    assert_eq!(chat_pick_id, Some("prism-ml/Ternary-Bonsai-2-2B-mlx-2bit"));
}

/// Most Macs that run Astronomical have about 8 GB to spare for a model. The
/// Models page offers them Bonsai 2 9B, which runs entirely in that memory,
/// rather than the 2B newcomers start with; the 9B never becomes that
/// first-run pick.
#[test]
fn should_suggest_the_bonsai_2_9b_to_a_mac_with_8_gb_for_models_that_has_the_2b() {
    const EIGHT_GIGABYTES: u64 = 8 * 1_073_741_824;
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let bonsai_9b_entry = shipped_entry(&download_catalog, "prism-ml/Ternary-Bonsai-2-9B-mlx-2bit");
    assert!(bonsai_9b_entry.suggested_on_models_page() && !bonsai_9b_entry.get_started());

    let claimed_huggingface_ids =
        std::collections::BTreeSet::from(["prism-ml/Ternary-Bonsai-2-2B-mlx-2bit".to_owned()]);
    let suggestions = crate::suggest_models(&crate::SuggestionInputs {
        entries: download_catalog.entries(),
        claimed_huggingface_ids: &claimed_huggingface_ids,
        serving_ceiling_bytes: Some(EIGHT_GIGABYTES),
    });

    assert_eq!(
        suggestions
            .first()
            .map(|suggestion| suggestion.huggingface_id.as_str()),
        Some("prism-ml/Ternary-Bonsai-2-9B-mlx-2bit"),
        "the first suggestion on an 8 GB Mac with the 2B: {suggestions:?}"
    );
}

/// Ternary Bonsai 2's 2B, 4B and 9B packs are the small Bonsai builds, and the
/// shared core serves them with their vision tower.
#[test]
fn should_offer_the_small_bonsai_2_packs_with_vision() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let mut memory_bytes = Vec::new();
    for small_pack_id in [
        "prism-ml/Ternary-Bonsai-2-2B-mlx-2bit",
        "prism-ml/Ternary-Bonsai-2-4B-mlx-2bit",
        "prism-ml/Ternary-Bonsai-2-9B-mlx-2bit",
    ] {
        let small_pack = shipped_entry(&download_catalog, small_pack_id);
        assert_eq!(small_pack.family().as_str(), FOLDED_TERNARY_FAMILY);
        assert_eq!(small_pack.revision().len(), 40);
        assert!(small_pack.capabilities().supports_vision);
        assert!(small_pack.approximate_memory_bytes() < FOLDED_TARGET_WEIGHTS_BYTES);
        memory_bytes.push(small_pack.approximate_memory_bytes());
    }
    assert!(memory_bytes[0] < memory_bytes[1] && memory_bytes[1] < memory_bytes[2]);
}

/// The 9B pack ships its multi-token-prediction head in `mtp/`, which the
/// engine drafts with when asked, so the download keeps it beside every
/// file the pack loads with.
#[test]
fn should_download_the_4b_and_9b_prediction_heads_with_the_packs() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    for huggingface_id in [
        "prism-ml/Ternary-Bonsai-2-4B-mlx-2bit",
        "prism-ml/Ternary-Bonsai-2-9B-mlx-2bit",
    ] {
        let selection = shipped_entry(&download_catalog, huggingface_id).download_path_selection();
        assert_prediction_head_download(selection);
    }
}

fn assert_prediction_head_download(selection: &crate::DownloadPathSelection) {
    for packed_file in [
        "mtp/config.json",
        "mtp/model.safetensors",
        "config.json",
        "hadamard.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ] {
        assert!(selection.includes(packed_file), "{packed_file}");
    }
}

/// The 2B, 4B, and 9B Bonsai 2 DFlash2 packs each bundle a pre-quantized
/// 4-bit DFlash2 drafter beside the base vision pack and scale monotonically.
#[test]
fn should_offer_the_small_bonsai_2_dflash2_packages_with_vision_and_bundled_drafters() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let mut dflash2_memory_bytes = Vec::new();
    for (dflash2_id, plain_id) in [
        (
            "ahmedihamdy/Ternary-Bonsai-2-2B-MLX-2bit-vision-DFLASH2",
            "prism-ml/Ternary-Bonsai-2-2B-mlx-2bit",
        ),
        (
            "ahmedihamdy/Ternary-Bonsai-2-4B-MLX-2bit-vision-DFLASH2",
            "prism-ml/Ternary-Bonsai-2-4B-mlx-2bit",
        ),
        (
            "ahmedihamdy/Ternary-Bonsai-2-9B-MLX-2bit-vision-DFLASH2",
            "prism-ml/Ternary-Bonsai-2-9B-mlx-2bit",
        ),
    ] {
        let dflash2_entry = shipped_entry(&download_catalog, dflash2_id);
        let plain_entry = shipped_entry(&download_catalog, plain_id);
        assert_eq!(dflash2_entry.family().as_str(), FOLDED_TERNARY_FAMILY);
        assert_eq!(dflash2_entry.revision().len(), 40);
        assert!(dflash2_entry.capabilities().supports_vision);
        assert!(dflash2_entry.capabilities().supports_reasoning);
        assert!(dflash2_entry.capabilities().supports_tool_calls);
        assert_eq!(dflash2_entry.capabilities().context_window, Some(262_144));
        assert_eq!(dflash2_entry.upstream_license(), Some("Apache-2.0"));
        assert!(dflash2_entry.approximate_size_bytes() > plain_entry.approximate_size_bytes());
        assert!(dflash2_entry.approximate_memory_bytes() > plain_entry.approximate_memory_bytes());
        let selection = dflash2_entry.download_path_selection();
        for required_path in [
            "drafter/model.safetensors",
            "drafter/config.json",
            "hadamard.json",
            "model.safetensors",
        ] {
            assert!(
                selection.includes(required_path),
                "{dflash2_id} missing {required_path}"
            );
        }
        dflash2_memory_bytes.push(dflash2_entry.approximate_memory_bytes());
    }
    assert!(
        dflash2_memory_bytes[0] < dflash2_memory_bytes[1]
            && dflash2_memory_bytes[1] < dflash2_memory_bytes[2]
    );
}
