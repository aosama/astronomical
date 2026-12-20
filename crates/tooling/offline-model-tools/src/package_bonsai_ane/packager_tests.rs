use std::path::PathBuf;

use neural_engine::weights::shared_lookup_tables::LookupTableBits;

use super::packager::PackageBonsaiAneInvocation;

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|text| (*text).to_owned()).collect()
}

#[test]
fn should_parse_defaults_and_optional_flags_for_package_bonsai_ane() {
    let parsed = PackageBonsaiAneInvocation::parse(&strings(&[
        "--source", "src_dir", "--output", "out_dir",
    ]))
    .unwrap();
    assert_eq!(parsed.source_directory, PathBuf::from("src_dir"));
    assert_eq!(parsed.output_directory, PathBuf::from("out_dir"));
    assert_eq!(parsed.context_slots, 8192);
    assert_eq!(parsed.layers_per_chunk, 12);
    assert_eq!(parsed.function_widths, vec![128, 32, 1]);
    assert_eq!(parsed.lut_bits, LookupTableBits::Bits8);
    assert!(!parsed.use_matmul_hadamard);
    assert!(!parsed.verify_placement);

    let custom = PackageBonsaiAneInvocation::parse(&strings(&[
        "--source",
        "src_dir",
        "--output",
        "out_dir",
        "--context-slots",
        "4096",
        "--layers-per-chunk",
        "6",
        "--widths",
        "1,128,128",
        "--lut-bits",
        "6",
        "--matmul-hadamard",
        "--verify-placement",
    ]))
    .unwrap();
    assert_eq!(custom.context_slots, 4096);
    assert_eq!(custom.layers_per_chunk, 6);
    assert_eq!(custom.function_widths, vec![128, 1]);
    assert_eq!(custom.lut_bits, LookupTableBits::Bits6);
    assert!(custom.use_matmul_hadamard);
    assert!(custom.verify_placement);
}

#[test]
fn should_reject_missing_directories_unaligned_context_and_bad_lut_bits() {
    assert!(PackageBonsaiAneInvocation::parse(&strings(&["--source", "src_dir"])).is_err());
    assert!(
        PackageBonsaiAneInvocation::parse(&strings(&[
            "--source", "src_dir", "--output", "out_dir", "--widths", "128,32",
        ]))
        .is_err()
    );
    assert!(
        PackageBonsaiAneInvocation::parse(&strings(&[
            "--source",
            "src_dir",
            "--output",
            "out_dir",
            "--context-slots",
            "4095",
        ]))
        .is_err()
    );
    assert!(
        PackageBonsaiAneInvocation::parse(&strings(&[
            "--source",
            "src_dir",
            "--output",
            "out_dir",
            "--lut-bits",
            "5",
        ]))
        .is_err()
    );
}
