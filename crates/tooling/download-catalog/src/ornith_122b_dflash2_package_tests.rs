//! The Ornith 1.5 122B packaged with Inco AI's DFlash2 drafter (#2959): the
//! 2-bit build byte for byte with a packed `drafter/` folder beside it. The
//! engine drafts with a bundled drafter as soon as the model loads, so the
//! drafter is on by default exactly when every download carries that folder.

use crate::download_catalog_tests::shipped_entry;
use crate::{DownloadCatalog, DownloadCatalogBuildDifference};

const PACKAGE_HUGGINGFACE_ID: &str = "ahmedihamdy/Ornith-1.5-122B-MLX-mixed-2bit-vision-DFLASH2";
const LEAD_HUGGINGFACE_ID: &str = "araysuter/Ornith-1.5-122B-MLX-mixed-2bit";
/// The drafter's weights after `astronomical quantize drafter` packed them.
const PACKED_DRAFTER_WEIGHTS_BYTES: u64 = 706_343_860;

#[test]
fn should_fold_the_drafting_package_under_the_ornith_122b_lead() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let package_entry = shipped_entry(&download_catalog, PACKAGE_HUGGINGFACE_ID);
    let lead_entry = shipped_entry(&download_catalog, LEAD_HUGGINGFACE_ID);

    let build = package_entry
        .build()
        .expect("the package should be a build of the 122B lead");
    assert_eq!(build.lead_model_id(), lead_entry.model_id());
    assert_eq!(
        build.difference(),
        DownloadCatalogBuildDifference::DraftModel
    );
    assert!(lead_entry.build().is_none());
    assert_eq!(package_entry.family().as_str(), "qwen3_5");
    assert_eq!(package_entry.revision().len(), 40);
    assert!(!package_entry.experimental() && !package_entry.get_started());
}

/// Positive: the whole repository comes down, so the drafter, its packed
/// weights and the vision shards and processor files are all in the download.
#[test]
fn should_download_the_drafter_and_the_vision_files_with_the_package() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let package_entry = shipped_entry(&download_catalog, PACKAGE_HUGGINGFACE_ID);

    assert!(package_entry.capabilities().supports_vision);
    let selection = package_entry.download_path_selection();
    for package_path in [
        "drafter/model.safetensors",
        "drafter/config.json",
        "model-00001.safetensors",
        "model-00002.safetensors",
        "model.safetensors.index.json",
        "preprocessor_config.json",
        "processor_config.json",
    ] {
        assert!(
            selection.includes(package_path),
            "{package_path} should be part of every download"
        );
    }
}

/// Boundary: the package leaves out its lead's charts and evaluation records
/// but adds the packed drafter, so it is larger on disk than the lead, and
/// both memory figures sit above the lead's by at least the drafter's weights.
#[test]
fn should_count_the_packed_drafter_in_the_package_size_and_memory() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let package_entry = shipped_entry(&download_catalog, PACKAGE_HUGGINGFACE_ID);
    let lead_entry = shipped_entry(&download_catalog, LEAD_HUGGINGFACE_ID);

    assert!(package_entry.approximate_size_bytes() > lead_entry.approximate_size_bytes());
    assert!(
        package_entry.approximate_memory_bytes()
            >= lead_entry.approximate_memory_bytes() + PACKED_DRAFTER_WEIGHTS_BYTES
    );
    let package_minimum = package_entry
        .minimum_memory_bytes()
        .expect("the package should state its least memory");
    let lead_minimum = lead_entry
        .minimum_memory_bytes()
        .expect("the lead should state its least memory");
    assert!(package_minimum >= lead_minimum + PACKED_DRAFTER_WEIGHTS_BYTES);
}

/// Negative: the drafter is Apache-2.0 while the model is MIT, so the license
/// shown must name both rather than the lead's alone.
#[test]
fn should_name_both_licenses_of_the_drafting_package() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let package_entry = shipped_entry(&download_catalog, PACKAGE_HUGGINGFACE_ID);
    let upstream_license = package_entry
        .upstream_license()
        .expect("the package should state its license");

    assert_ne!(upstream_license, "MIT");
    assert!(upstream_license.contains("MIT") && upstream_license.contains("Apache-2.0"));
}
