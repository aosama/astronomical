//! First-generation DFlash packages have been superseded by the faster DFlash2
//! packages and are no longer offered in the bundled catalog.

use crate::DownloadCatalog;

#[test]
fn should_not_offer_superseded_first_generation_dflash_packages() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    for superseded_huggingface_id in [
        "ahmedihamdy/Ornith-1.5-35B-A3B-MLX-4bit-vision-DFLASH",
        "ahmedihamdy/Ornith-1.5-35B-A3B-MLX-6bit-vision-DFLASH",
        "ahmedihamdy/Ornith-1.5-35B-A3B-OptiQ-4bit-vision-DFLASH",
    ] {
        assert!(
            download_catalog
                .entries()
                .iter()
                .all(|catalog_entry| catalog_entry.huggingface_id() != superseded_huggingface_id),
            "{superseded_huggingface_id} has been superseded by DFlash2 and is not offered"
        );
    }
}

#[test]
fn should_not_offer_the_text_only_publisher_dflash_packages() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    for text_only_huggingface_id in [
        "ahmedihamdy/Ornith-1.5-35B-A3B-MLX-4bit-DFLASH",
        "ahmedihamdy/Ornith-1.5-35B-A3B-MLX-6bit-DFLASH",
    ] {
        assert!(
            download_catalog
                .entries()
                .iter()
                .all(|catalog_entry| catalog_entry.huggingface_id() != text_only_huggingface_id),
            "{text_only_huggingface_id} has no vision tower and is not offered"
        );
    }
}
