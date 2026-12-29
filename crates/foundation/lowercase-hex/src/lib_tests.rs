use super::{decode_lowercase_hex, encode_lowercase_hex, is_lowercase_hex_of_length};

const ASCENDING_DIGEST_HEX: &str =
    "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";

fn ascending_digest() -> [u8; 32] {
    core::array::from_fn(byte_value_from_index)
}

fn byte_value_from_index(byte_index: usize) -> u8 {
    u8::try_from(byte_index).expect("a digest index fits in a byte")
}

#[test]
fn should_encode_and_round_trip_lowercase_hex_across_boundary_widths() {
    let digest = ascending_digest();
    assert_eq!(encode_lowercase_hex(&digest), ASCENDING_DIGEST_HEX);
    assert_eq!(encode_lowercase_hex(&[0xab, 0xcd, 0xef]), "abcdef");
    assert_eq!(encode_lowercase_hex(&[0x00; 32]), "0".repeat(64));
    assert_eq!(encode_lowercase_hex(&[0xff; 32]), "f".repeat(64));
    assert_eq!(encode_lowercase_hex(&[]), "");

    assert_eq!(
        decode_lowercase_hex::<32>(ASCENDING_DIGEST_HEX),
        Some(digest)
    );
    assert_eq!(
        decode_lowercase_hex::<32>(&encode_lowercase_hex(&digest)),
        Some(digest)
    );
    assert_eq!(
        decode_lowercase_hex::<32>(&"0".repeat(64)),
        Some([0x00; 32])
    );
    assert_eq!(
        decode_lowercase_hex::<32>(&"f".repeat(64)),
        Some([0xff; 32])
    );
    assert_eq!(
        decode_lowercase_hex::<8>("0001020304050607"),
        Some([0, 1, 2, 3, 4, 5, 6, 7])
    );
    assert_eq!(decode_lowercase_hex::<0>(""), Some([]));
}

#[test]
fn should_refuse_to_decode_wrong_length_uppercase_signed_non_hex_or_multibyte_text() {
    assert_eq!(decode_lowercase_hex::<32>(""), None);
    assert_eq!(decode_lowercase_hex::<1>("a"), None);
    assert_eq!(decode_lowercase_hex::<1>("abc"), None);

    let multibyte_digest = format!("a\u{e9}{}", "a".repeat(61));
    assert_eq!(multibyte_digest.len(), 64);

    for invalid_digest in [
        ASCENDING_DIGEST_HEX[..63].to_owned(),
        format!("{ASCENDING_DIGEST_HEX}0"),
        ASCENDING_DIGEST_HEX.to_ascii_uppercase(),
        format!("+f{}", &ASCENDING_DIGEST_HEX[2..]),
        format!("g0{}", &ASCENDING_DIGEST_HEX[2..]),
        ASCENDING_DIGEST_HEX.replacen('a', "A", 1),
        multibyte_digest,
    ] {
        assert_eq!(
            decode_lowercase_hex::<32>(&invalid_digest),
            None,
            "{invalid_digest}"
        );
    }
}

#[test]
fn should_validate_exact_length_lowercase_hex_predicates() {
    assert!(is_lowercase_hex_of_length(ASCENDING_DIGEST_HEX, 64));
    assert!(is_lowercase_hex_of_length("0123456789abcdef", 16));
    assert!(is_lowercase_hex_of_length(&"0".repeat(40), 40));
    assert!(is_lowercase_hex_of_length(&"f".repeat(40), 40));
    assert!(is_lowercase_hex_of_length("", 0));

    let multibyte_digest = format!("a\u{e9}{}", "a".repeat(61));
    assert!(!is_lowercase_hex_of_length(&multibyte_digest, 64));
    for (candidate_text, expected_length) in [
        ("0123456789ABCDEF", 16),
        ("0123456789abcdeg", 16),
        ("+123456789abcdef", 16),
        ("0123456789abcde", 16),
        ("0123456789abcdef0", 16),
        ("abcd", 3),
        ("", 16),
    ] {
        assert!(!is_lowercase_hex_of_length(candidate_text, expected_length));
    }
}
