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
    assert_eq!(parsed.context_slots, 131_072);
    assert_eq!(parsed.bank_slots, 8_192);
    assert_eq!(
        parsed.context_tiers,
        vec![8_192, 16_384, 32_768, 65_536, 131_072]
    );
    assert_eq!(parsed.layers_per_chunk, 12);
    assert_eq!(parsed.function_widths, vec![128, 32, 1]);
    assert_eq!(parsed.lut_bits, LookupTableBits::Bits8);
    assert!(!parsed.factored_lut_scales);
    assert!(!parsed.drafter_only);
    assert!(!parsed.use_matmul_hadamard);
    assert!(!parsed.verify_placement);

    let custom = PackageBonsaiAneInvocation::parse(&strings(&[
        "--source",
        "src_dir",
        "--output",
        "out_dir",
        "--model-name",
        "Ternary-Bonsai-2-9B-ANE",
        "--context-slots",
        "4096",
        "--layers-per-chunk",
        "6",
        "--widths",
        "1,128,128",
        "--lut-bits",
        "6",
        "--drafter-only",
        "--matmul-hadamard",
        "--verify-placement",
    ]))
    .unwrap();
    assert_eq!(
        custom.model_name.as_deref(),
        Some("Ternary-Bonsai-2-9B-ANE")
    );
    assert_eq!(custom.context_slots, 4096);
    assert_eq!(custom.bank_slots, 4096);
    assert_eq!(custom.context_tiers, vec![4096]);
    assert_eq!(custom.layers_per_chunk, 6);
    assert_eq!(custom.function_widths, vec![128, 1]);
    assert_eq!(custom.lut_bits, LookupTableBits::Bits6);
    assert!(custom.drafter_only);
    assert!(custom.use_matmul_hadamard);
    assert!(custom.verify_placement);

    let explicit_tiers = PackageBonsaiAneInvocation::parse(&strings(&[
        "--source",
        "src_dir",
        "--output",
        "out_dir",
        "--context-slots",
        "65536",
        "--bank-slots",
        "8192",
        "--context-tiers",
        "8192,32768,65536",
    ]))
    .unwrap();
    assert_eq!(explicit_tiers.context_tiers, vec![8_192, 32_768, 65_536]);
}

fn parse_extra(extra: &[&str]) -> PackageBonsaiAneInvocation {
    let mut args = vec!["--source", "src_dir", "--output", "out_dir"];
    args.extend_from_slice(extra);
    PackageBonsaiAneInvocation::parse(&strings(&args)).expect("valid lut arguments")
}

#[test]
fn should_parse_sub_byte_lut_bits_and_factored_scale_flags() {
    let subbyte_uint2 = parse_extra(&["--lut-bits", "2"]);
    assert_eq!(subbyte_uint2.lut_bits, LookupTableBits::Bits2);
    assert!(subbyte_uint2.factored_lut_scales);

    let subbyte_uint3_unfactored = parse_extra(&["--lut-bits", "3", "--no-factored-lut-scales"]);
    assert_eq!(subbyte_uint3_unfactored.lut_bits, LookupTableBits::Bits3);
    assert!(!subbyte_uint3_unfactored.factored_lut_scales);

    let lut4_factored = parse_extra(&["--lut-bits", "4", "--factored-lut-scales"]);
    assert_eq!(lut4_factored.lut_bits, LookupTableBits::Bits4);
    assert!(lut4_factored.factored_lut_scales);
}

#[test]
fn should_reject_missing_directories_unaligned_context_bad_tiers_and_bad_lut_bits() {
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
            "--context-slots",
            "32768",
            "--bank-slots",
            "32768",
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
            "32768",
            "--context-tiers",
            "8192,16384",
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
