//! The 2-bit Ornith 1.5 122B's catalog entry: what the Models page says it
//! can do must match what the build and the engine do.

use crate::DownloadCatalog;
use crate::download_catalog_tests::shipped_entry;

/// The 2-bit Ornith 122B keeps the model's bf16 vision tower in its shards
/// and reads pictures through it (#2959), though its entry once called it
/// text only. The processor files that turn a picture into the tower's input
/// must come down with it.
#[test]
fn should_offer_the_ornith_122b_as_a_model_that_sees_pictures() {
    let download_catalog =
        DownloadCatalog::load_bundled().expect("the shipped bundled catalog should parse");
    let ornith_122b_entry = shipped_entry(
        &download_catalog,
        "ahmedihamdy/Ornith-1.5-122B-MLX-mixed-2bit-vision-DFLASH2",
    );

    assert!(ornith_122b_entry.capabilities().supports_vision);
    let selection = ornith_122b_entry.download_path_selection();
    assert!(selection.includes("preprocessor_config.json"));
    assert!(selection.includes("processor_config.json"));
    for shown_text in [ornith_122b_entry.summary(), ornith_122b_entry.description()] {
        let shown_text = shown_text
            .expect("the 122B entry should have a summary and a description")
            .to_lowercase();
        assert!(
            !shown_text.contains("text only"),
            "the 122B entry should not describe a vision-capable model as text only"
        );
        assert!(
            shown_text.contains("pictures"),
            "the 122B entry should say it reads pictures"
        );
    }
}
