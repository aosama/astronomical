use super::{PackedTernaryLexicon, PackedTernaryLexiconError, PackedTernaryLexiconShape};
use crate::weights::half_precision::{f16_bits_slice_to_f32, f32_to_f16_bits};

fn sample_lexicon() -> PackedTernaryLexicon {
    // 2 rows × 16 channels, 1 block per row, rotation block size 4.
    // Row 0: all codes = 1, scale = 2.0, bias = -1.0 => stored = +1.0 everywhere.
    // Row 1: all codes = 0, scale = 1.0, bias = 0.0  => stored =  0.0 everywhere.
    let all_ones_word = 0x5555_5555_u32;
    PackedTernaryLexicon::new(
        PackedTernaryLexiconShape {
            row_count: 2,
            input_channels: 16,
            block_input_columns: 16,
            rotation_block_size: 4,
        },
        vec![all_ones_word, 0],
        vec![f32_to_f16_bits(2.0), f32_to_f16_bits(1.0)],
        vec![f32_to_f16_bits(-1.0), f32_to_f16_bits(0.0)],
        vec![1.0_f32; 16],
    )
    .unwrap()
}

#[test]
fn should_round_trip_packed_lexicon_and_decode_rotated_embeddings() {
    let lexicon = sample_lexicon();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("embed_tokens.bin");
    lexicon.write_to_file(&path).unwrap();
    let reloaded = PackedTernaryLexicon::read_from_file(&path).unwrap();
    assert_eq!(reloaded, lexicon);

    // Walsh-Hadamard of [1, 1, 1, 1] / sqrt(4) = [2, 0, 0, 0] per block of 4.
    let row_zero = f16_bits_slice_to_f32(&reloaded.token_meaning(0).unwrap());
    assert_eq!(
        row_zero,
        vec![
            2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0
        ]
    );
    let mut channel_major = vec![0_u16; 16 * 2];
    reloaded
        .write_channel_major_meanings(&[0, 1], &mut channel_major)
        .unwrap();
    assert_eq!(f16_bits_slice_to_f32(&channel_major[..2]), vec![2.0, 0.0]);
}

#[test]
fn should_reject_out_of_range_token_and_corrupt_files() {
    let lexicon = sample_lexicon();
    let out_of_range = lexicon.token_meaning(2);
    assert!(matches!(
        out_of_range,
        Err(PackedTernaryLexiconError::TokenOutOfRange {
            token_id: 2,
            vocabulary_size: 2
        })
    ));

    let directory = tempfile::tempdir().unwrap();
    let bad_path = directory.path().join("corrupt.bin");
    std::fs::write(&bad_path, b"NOT_A_VALID_LEXICON_HEADER_BYTES").unwrap();
    assert!(matches!(
        PackedTernaryLexicon::read_from_file(&bad_path),
        Err(PackedTernaryLexiconError::InvalidHeader)
    ));
}

#[test]
fn should_match_reference_token_meaning_across_all_2bit_codes_and_oversized_rows() {
    // Boundary test: > 4,096 channels exercises the heap fallback buffer and
    // non-word-multiple `block_input_columns` (8 channels/block) alongside 128-col blocks.
    let channels = 8_192_usize;
    let block_cols = 128_usize;
    let blocks = channels / block_cols;
    let words = channels / 16;
    // Pattern `0xE4E4_E4E4` cycles codes `0, 1, 2, 3` across every 4 channels.
    let packed_codes = vec![0xE4E4_E4E4_u32; words];
    let scales = vec![f32_to_f16_bits(0.5); blocks];
    let biases = vec![f32_to_f16_bits(-0.75); blocks];
    let signs: Vec<f32> = (0..channels)
        .map(|idx| if idx % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let lexicon = PackedTernaryLexicon::new(
        PackedTernaryLexiconShape {
            row_count: 1,
            input_channels: channels,
            block_input_columns: block_cols,
            rotation_block_size: 512,
        },
        packed_codes,
        scales,
        biases,
        signs.clone(),
    )
    .unwrap();

    let mut stored_reference = Vec::with_capacity(channels);
    for ch in 0..channels {
        let code = (ch % 4) as f32;
        stored_reference.push(0.5 * code - 0.75);
    }
    let expected =
        crate::decoder_run::token_embedding::token_meaning(&stored_reference, &signs, 512).unwrap();
    let actual = lexicon.token_meaning(0).unwrap();
    assert_eq!(actual, expected);

    // Empty token slice is a valid no-op edge case.
    let mut empty_dst: [u16; 0] = [];
    lexicon
        .write_channel_major_meanings(&[], &mut empty_dst)
        .unwrap();
}
