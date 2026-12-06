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
