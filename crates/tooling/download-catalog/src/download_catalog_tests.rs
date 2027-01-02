//! Strict bundled catalog contracts: the shipped file parses, and malformed,
//! oversized or unsafe documents and entries are refused.

use crate::{DownloadCatalog, DownloadCatalogEntry, DownloadCatalogRole};

const VALID_REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

pub(crate) fn shipped_entry<'catalog>(
    download_catalog: &'catalog DownloadCatalog,
    huggingface_id: &str,
) -> &'catalog DownloadCatalogEntry {
    download_catalog
        .entries()
        .iter()
        .find(|catalog_entry| catalog_entry.huggingface_id() == huggingface_id)
        .unwrap_or_else(|| panic!("the shipped catalog should offer {huggingface_id}"))
}

fn valid_entry(huggingface_id: &str, family: &str) -> serde_json::Value {
    serde_json::json!({
        "huggingface_id": huggingface_id,
        "revision": VALID_REVISION,
        "family": family,
        "approximate_size_bytes": 4_000_000_000_u64,
        "approximate_memory_bytes": 2_000_000_000_u64,
        "role": "chat",
        "public": true,
    })
}

fn entry_with_overrides(overrides: serde_json::Value) -> serde_json::Value {
    let mut catalog_entry = valid_entry("astronomical-test/example-qwen", "qwen3_5");
    for (field_name, field_value) in overrides
        .as_object()
        .expect("entry overrides should be an object")
    {
        catalog_entry
            .as_object_mut()
            .expect("the valid entry should be an object")
            .insert(field_name.clone(), field_value.clone());
    }
    catalog_entry
}

fn catalog_with_entry(catalog_entry: serde_json::Value) -> serde_json::Value {
    serde_json::json!({"schema_version": 7, "entries": [catalog_entry]})
}

fn count_get_started_picks_for(
    download_catalog: &DownloadCatalog,
    role: DownloadCatalogRole,
) -> usize {
    download_catalog
        .entries()
        .iter()
        .filter(|catalog_entry| catalog_entry.get_started() && catalog_entry.role() == role)
        .count()
}

fn assert_standalone_dflash2_package(
    download_catalog: &DownloadCatalog,
    package_huggingface_id: &str,
    pinned_revision: &str,
    vision_tower_path: &str,
) {
    let package_entry = shipped_entry(download_catalog, package_huggingface_id);
    assert_eq!(package_entry.family().as_str(), "qwen3_5_moe");
    assert_eq!(package_entry.revision(), pinned_revision);
    assert!(!package_entry.experimental());
    assert!(package_entry.capabilities().supports_vision);
    let selection = package_entry.download_path_selection();
    assert!(selection.includes("drafter/model.safetensors"));
    assert!(selection.includes("drafter/config.json"));
    assert!(selection.includes(vision_tower_path));
    assert!(package_entry.minimum_memory_bytes().is_some());
}

#[test]
fn should_load_the_shipped_catalog_with_get_started_picks_and_decision_models() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    assert!(!download_catalog.entries().is_empty());
    for get_started_role in [
        DownloadCatalogRole::Chat,
        DownloadCatalogRole::Coding,
        DownloadCatalogRole::ImageGeneration,
    ] {
        assert_eq!(
            count_get_started_picks_for(&download_catalog, get_started_role),
            1
        );
    }

    let laya_entry = shipped_entry(&download_catalog, "cavi-ai/laya-MLX-8bit");
    assert_eq!(laya_entry.role(), DownloadCatalogRole::Decision);
    assert!(laya_entry.capabilities().supports_decisions);
    assert_eq!(laya_entry.upstream_license(), Some("Apache-2.0"));
    let laya_selection = laya_entry.download_path_selection();
    assert!(laya_selection.includes("model.safetensors"));
    assert!(laya_selection.includes("multilingual/model.safetensors"));
    assert!(!laya_selection.includes("typed-decisions/model.safetensors"));
    assert!(!laya_selection.includes("laya/laya.py"));

    let clef_entry = shipped_entry(&download_catalog, "mlx-community/clef-flash-8bit");
    assert_eq!(clef_entry.role(), DownloadCatalogRole::Decision);
    assert_eq!(clef_entry.family().as_str(), "clef");
    assert!(clef_entry.capabilities().supports_decisions);
    assert_eq!(clef_entry.upstream_license(), Some("Apache-2.0"));
    assert_eq!(clef_entry.approximate_memory_bytes(), 12_380_644_404);
    assert!(clef_entry.approximate_memory_bytes() > clef_entry.approximate_size_bytes());
    let clef_selection = clef_entry.download_path_selection();
    assert!(clef_selection.includes("joint_head.safetensors"));
    assert!(clef_selection.includes("joint_head_config.json"));
    assert!(clef_selection.includes("model-00002-of-00002.safetensors"));
    assert!(!clef_selection.includes("clef_mlx.py"));
}

#[test]
fn should_ship_kokoro_and_phonon_speech_models_with_curated_voice_selections() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let speech_entries: Vec<_> = download_catalog
        .entries()
        .iter()
        .filter(|entry| {
            entry.role() == DownloadCatalogRole::Speech && entry.capabilities().supports_speech
        })
        .collect();
    assert_eq!(speech_entries.len(), 2);
    for speech_entry in &speech_entries {
        assert!(!speech_entry.experimental());
        assert_eq!(speech_entry.upstream_license(), Some("Apache-2.0"));
    }
    let kokoro_selection =
        shipped_entry(&download_catalog, "mlx-community/Kokoro-82M-bf16").download_path_selection();
    assert!(kokoro_selection.includes("voices/af_heart.safetensors"));
    assert!(!kokoro_selection.includes("voices/af_heart.pt"));
    assert!(!kokoro_selection.includes("voices/bf_emma.safetensors"));
    let phonon_selection =
        shipped_entry(&download_catalog, "gradium/phonon-31m-en").download_path_selection();
    assert!(phonon_selection.includes("default-voice.safetensors"));
    assert!(!phonon_selection.includes("model.q8.gguf"));
}

#[test]
fn should_ship_qwen3_8_27b_dflash2_and_ternary_models_with_expected_footprints() {
    const QWEN3_8_TARGET_WEIGHTS_BYTES: u64 = 16_054_541_349;
    const PLAIN_TWIN_WORKING_ALLOWANCE_BYTES: u64 = 1_093_472_020;
    const QWEN3_8_DRAFTER_WEIGHTS_BYTES: u64 = 3_848_817_896;

    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let qwen_package = shipped_entry(
        &download_catalog,
        "ahmedihamdy/Qwen3.8-27B-MLX-4bit-vision-DFLASH2",
    );
    assert_eq!(
        qwen_package.revision(),
        "3ea6c842336d4a78cdeea6ffaf6908efc906bee1"
    );
    assert!(
        qwen_package.approximate_size_bytes()
            >= QWEN3_8_TARGET_WEIGHTS_BYTES + QWEN3_8_DRAFTER_WEIGHTS_BYTES
    );
    assert_eq!(
        qwen_package.approximate_memory_bytes() - qwen_package.approximate_size_bytes(),
        PLAIN_TWIN_WORKING_ALLOWANCE_BYTES
    );
    let qwen_selection = qwen_package.download_path_selection();
    for required_file in [
        "model-00003-of-00003.safetensors",
        "preprocessor_config.json",
        "chat_template.jinja",
        "drafter/model.safetensors",
        "drafter/config.json",
    ] {
        assert!(qwen_selection.includes(required_file));
    }
    assert!(
        download_catalog
            .entries()
            .iter()
            .map(DownloadCatalogEntry::huggingface_id)
            .all(|huggingface_id| {
                !huggingface_id.contains("Qwen3.8-27B")
                    || huggingface_id.contains("Ternary")
                    || huggingface_id == qwen_package.huggingface_id()
            })
    );
    let ternary_entry = shipped_entry(
        &download_catalog,
        "ahmedihamdy/Ternary-Bonsai-2.5-27B-MLX-2bit-vision-DFLASH2",
    );
    assert!(ternary_entry.approximate_memory_bytes() < 10 * 1024 * 1024 * 1024);
}

#[test]
fn should_ship_inkling2_mini_optiq_4bit_mlx_ane_vision_dflash2_with_sidecars_and_streaming_floor() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let inkling_entry = shipped_entry(
        &download_catalog,
        "ahmedihamdy/Inkling-2-Mini-OptiQ-4bit-MLX-ANE-vision-DFLASH2",
    );
    assert_eq!(inkling_entry.family().as_str(), "inkling2_loop");
    assert_eq!(
        inkling_entry.revision(),
        "344afb3bce549d701bf902d85b1989a0f1582880"
    );
    assert_eq!(inkling_entry.role(), DownloadCatalogRole::Chat);
    assert!(!inkling_entry.experimental());
    assert!(inkling_entry.capabilities().supports_reasoning);
    assert!(inkling_entry.capabilities().supports_vision);
    assert!(inkling_entry.capabilities().supports_tool_calls);
    assert_eq!(inkling_entry.capabilities().context_window, Some(1_048_576));
    assert_eq!(inkling_entry.upstream_license(), Some("Apache-2.0"));
    assert_eq!(inkling_entry.approximate_size_bytes(), 18_789_328_000);
    assert_eq!(inkling_entry.approximate_memory_bytes(), 19_913_649_000);
    assert_eq!(inkling_entry.minimum_memory_bytes(), Some(5_205_121_960));
    assert!(
        inkling_entry
            .minimum_memory_bytes()
            .is_some_and(|floor| floor < inkling_entry.approximate_memory_bytes())
    );
    let selection = inkling_entry.download_path_selection();
    for expected_path in [
        "model-00001-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
        "optiq/metadata.json",
        "drafter/config.json",
        "drafter/model.safetensors",
        "drafter/hot_vocab_64k_v2.json",
        "astronomical-ane-vision.json",
        "vision_pos_embed.bin",
        "vision_tower.mlpackage/Manifest.json",
        "vision_tower.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
    ] {
        assert!(selection.includes(expected_path), "{expected_path}");
    }
}

#[test]
fn should_ship_ornith_dflash2_packages_and_streaming_atlas_with_matching_contracts() {
    const DRAFTER_WEIGHTS_BYTES: u64 = 1_052_513_488;
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");

    for (package_id, revision, vision_tower_path) in [
        (
            "ahmedihamdy/Ornith-1.5-35B-A3B-OptiQ-4bit-vision-DFLASH2",
            "28c5203a83fa7bc39b3363b870273c23f6bcf04e",
            "optiq/optiq_vision.safetensors",
        ),
        (
            "ahmedihamdy/Ornith-1.5-35B-A3B-MLX-6bit-vision-DFLASH2",
            "0af05d417d9e886cf7ae5b85cc0f2417ff994f50",
            "model-vision.safetensors",
        ),
        (
            "ahmedihamdy/Ornith-1.5-35B-A3B-MLX-8bit-vision-DFLASH2",
            "73cb28bdf5ad151ddddefdfd5e4635117e1fbef7",
            "model-vision.safetensors",
        ),
    ] {
        assert_standalone_dflash2_package(
            &download_catalog,
            package_id,
            revision,
            vision_tower_path,
        );
    }

    let eight_bit_package = shipped_entry(
        &download_catalog,
        "ahmedihamdy/Ornith-1.5-35B-A3B-MLX-8bit-vision-DFLASH2",
    );
    let atlas_entry = shipped_entry(
        &download_catalog,
        "ahmedihamdy/Ornith-1.5-35B-A3B-MLX-8bit-vision-astro-atlas-streaming",
    );
    assert_eq!(
        atlas_entry.revision(),
        "c6be440baef6467e8779eb6c3be542885033f733"
    );
    assert_eq!(eight_bit_package.role(), atlas_entry.role());
    assert!(!eight_bit_package.get_started());
    assert_eq!(eight_bit_package.capabilities(), atlas_entry.capabilities());
    assert!(
        eight_bit_package.approximate_size_bytes()
            >= atlas_entry.approximate_size_bytes() + DRAFTER_WEIGHTS_BYTES
    );
    assert_eq!(
        eight_bit_package.approximate_memory_bytes() - eight_bit_package.approximate_size_bytes(),
        atlas_entry.approximate_memory_bytes() - atlas_entry.approximate_size_bytes()
    );
    assert_eq!(
        eight_bit_package.minimum_memory_bytes(),
        atlas_entry.minimum_memory_bytes()
    );
    let atlas_selection = atlas_entry.download_path_selection();
    for atlas_file in [
        "manifest.json",
        "resident.safetensors",
        "optiq/optiq_vision.safetensors",
        "experts/layer-000.atlas",
        "experts/layer-039.atlas",
    ] {
        assert!(atlas_selection.includes(atlas_file), "{atlas_file}");
    }
}

#[test]
fn should_accept_valid_families_roles_path_selections_and_safe_integer_size_bounds() {
    let family_catalog_json = serde_json::json!({
        "schema_version": 7,
        "entries": [
            entry_with_overrides(serde_json::json!({
                "huggingface_id": "astronomical-test/example-qwen",
                "family": "qwen3_5",
                "get_started": true,
            })),
            valid_entry("astronomical-test/example-flux", "flux2_klein"),
            valid_entry("astronomical-test/example-embedder", "modernbert"),
            valid_entry("astronomical-test/example-prism", "prism_hadamard_qwen35"),
            entry_with_overrides(serde_json::json!({
                "huggingface_id": "astronomical-test/example-decider",
                "family": "laya",
                "role": "decision",
                "approximate_size_bytes": 9_007_199_254_740_991_u64,
                "capabilities": {"supports_decisions": true},
                "included_paths": ["LICENSE.md", "model_index.json", "transformer/"],
            })),
        ]
    });
    let download_catalog = DownloadCatalog::parse_json(&family_catalog_json.to_string())
        .expect("complete entries across executable families should parse");
    assert_eq!(download_catalog.entry_count(), 5);
    assert_eq!(
        download_catalog.entries()[0].huggingface_id(),
        "astronomical-test/example-qwen"
    );
    assert!(download_catalog.entries()[0].get_started());
    let decision_entry = &download_catalog.entries()[4];
    assert_eq!(decision_entry.role(), DownloadCatalogRole::Decision);
    assert_eq!(decision_entry.role().as_str(), "decision");
    assert!(decision_entry.capabilities().supports_decisions);
    assert!(!decision_entry.capabilities().supports_embeddings);
    assert_eq!(
        decision_entry.approximate_size_bytes(),
        9_007_199_254_740_991
    );
    let selection = decision_entry.download_path_selection();
    assert!(selection.includes("LICENSE.md"));
    assert!(selection.includes("transformer/model.safetensors"));
    assert!(!selection.includes("alternate-model.safetensors"));
}

#[test]
fn should_reject_malformed_or_oversized_catalog_documents() {
    for invalid_catalog_json in [
        r#"{"entries":[]}"#,
        r#"{"schema_version":1,"entries":[]}"#,
        r#"{"schema_version":7}"#,
        r#"{"schema_version":7,"entries":{}}"#,
        r#"{"schema_version":7,"entries":[],"unexpected":true}"#,
        r#"{"schema_version":7,"schema_version":7,"entries":[]}"#,
        r#"{"schema_version":7,"entries":[]} trailing"#,
    ] {
        DownloadCatalog::parse_json(invalid_catalog_json)
            .expect_err("an invalid catalog document shape must fail closed");
    }

    DownloadCatalog::parse_json(&" ".repeat(1_000_001))
        .expect_err("catalog metadata beyond the startup byte bound must fail closed");

    let oversized_entry_count_catalog = serde_json::json!({
        "schema_version": 7,
        "entries": (0..1_025)
            .map(|entry_index| valid_entry(
                &format!("astronomical-test/example-{entry_index}"),
                "qwen3_5",
            ))
            .collect::<Vec<_>>()
    });
    DownloadCatalog::parse_json(&oversized_entry_count_catalog.to_string())
        .expect_err("catalog entry counts beyond the startup bound must fail closed");
}

#[test]
fn should_reject_unsafe_identities_and_path_selections() {
    for invalid_huggingface_id in [
        "",
        "single-component",
        "/model",
        "organization/",
        "organization/model/extra",
        " organization/model",
        "organization/model ",
        "organization/../model",
        "organization/model\\child",
        "organization/.model",
        "organization/model-",
        "organization/model--variant",
        "organization/model..variant",
        "organization/model.git",
        "organization/model name",
        "organization/modél",
    ] {
        let catalog_json = catalog_with_entry(valid_entry(invalid_huggingface_id, "qwen3_5"));
        DownloadCatalog::parse_json(&catalog_json.to_string())
            .expect_err("an unsafe or unsupported repository identity must fail closed");
    }

    let oversized_model_name = "m".repeat(97);
    let oversized_id_catalog = catalog_with_entry(valid_entry(
        &format!("astronomical-test/{oversized_model_name}"),
        "qwen3_5",
    ));
    DownloadCatalog::parse_json(&oversized_id_catalog.to_string())
        .expect_err("a repository name beyond the Hub bound must fail closed");

    for invalid_paths in [
        serde_json::json!([]),
        serde_json::json!(["../weights"]),
        serde_json::json!(["weights\\model.safetensors"]),
        serde_json::json!(["weights/", "weights/model.safetensors"]),
        serde_json::json!(["Transformer/", "transformer/"]),
    ] {
        let invalid_entry = entry_with_overrides(serde_json::json!({
            "included_paths": invalid_paths
        }));
        DownloadCatalog::parse_json(&catalog_with_entry(invalid_entry).to_string())
            .expect_err("unsafe, empty, colliding, or redundant selections must fail closed");
    }
}

#[test]
fn should_reject_invalid_entry_fields_retired_labels_and_duplicate_identities_or_picks() {
    for invalid_override in [
        serde_json::json!({"revision": "main"}),
        serde_json::json!({"revision": "0123456789abcdef0123456789abcdef0123456g"}),
        serde_json::json!({"revision": "0123456789abcdef0123456789abcdef0123456A"}),
        serde_json::json!({"family": "unsupported_family"}),
        serde_json::json!({"role": "translation"}),
        serde_json::json!({"public": false}),
        serde_json::json!({"approximate_size_bytes": 0}),
        serde_json::json!({"approximate_size_bytes": 9_007_199_254_740_992_u64}),
        serde_json::json!({"unexpected": true}),
    ] {
        let catalog_json = catalog_with_entry(entry_with_overrides(invalid_override));
        DownloadCatalog::parse_json(&catalog_json.to_string())
            .expect_err("invalid entry metadata must fail closed");
    }

    let retired_label_error = DownloadCatalog::parse_json(
        &catalog_with_entry(entry_with_overrides(
            serde_json::json!({"quantization_label": "4-bit (affine)"}),
        ))
        .to_string(),
    )
    .expect_err("the retired quantization label must fail closed");
    assert!(
        retired_label_error
            .to_string()
            .contains("quantization_label")
    );

    DownloadCatalog::parse_json(&format!(
        r#"{{"schema_version":7,"entries":[{{"huggingface_id":"astronomical-test/example-qwen","revision":"{VALID_REVISION}","family":"qwen3_5","approximate_size_bytes":4000000000,"approximate_memory_bytes":2000000000,"role":"chat"}}]}}"#
    ))
    .expect_err("public must remain a required field");

    for colliding_entries in [
        serde_json::json!([
            valid_entry("astronomical-test/example-qwen", "qwen3_5"),
            valid_entry("astronomical-test/example-qwen", "qwen3_5"),
        ]),
        serde_json::json!([
            valid_entry("Astronomical-Test/Example-Qwen", "qwen3_5"),
            valid_entry("astronomical-test/example-qwen", "qwen3_5"),
        ]),
        serde_json::json!([
            entry_with_overrides(serde_json::json!({
                "huggingface_id": "astronomical-test/first-chat",
                "get_started": true,
            })),
            entry_with_overrides(serde_json::json!({
                "huggingface_id": "astronomical-test/second-chat",
                "get_started": true,
            })),
        ]),
    ] {
        let duplicate_catalog =
            serde_json::json!({"schema_version": 7, "entries": colliding_entries});
        DownloadCatalog::parse_json(&duplicate_catalog.to_string())
            .expect_err("duplicate identities and duplicate role picks must fail closed");
    }
}
