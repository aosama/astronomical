use super::{GatedDeltaChunking, GatedDeltaHeads, GatedDeltaLayoutError};

const BONSAI_2B_DELTANET_HEADS: GatedDeltaHeads = GatedDeltaHeads {
    head_count: 16,
    key_dimension: 128,
    value_dimension: 128,
};

#[test]
fn should_count_channels_and_tokens_of_the_bonsai_2b_layer() {
    let chunking = GatedDeltaChunking::new(BONSAI_2B_DELTANET_HEADS, 64, 32).expect("valid");

    assert_eq!(chunking.heads().key_channels(), 2048);
    assert_eq!(chunking.heads().value_channels(), 2048);
    assert_eq!(chunking.token_count(), 2048);
}

#[test]
fn should_accept_a_single_one_token_chunk() {
    let chunking = GatedDeltaChunking::new(BONSAI_2B_DELTANET_HEADS, 1, 1).expect("valid");

    assert_eq!(chunking.token_count(), 1);
}

#[test]
fn should_refuse_a_chunk_that_is_not_a_power_of_two() {
    for chunk_token_count in [0, 3, 48] {
        assert_eq!(
            GatedDeltaChunking::new(BONSAI_2B_DELTANET_HEADS, chunk_token_count, 1),
            Err(GatedDeltaLayoutError::ChunkNotPowerOfTwo(chunk_token_count))
        );
    }
}

#[test]
fn should_refuse_empty_heads_or_no_chunks() {
    let headless = GatedDeltaHeads {
        head_count: 0,
        ..BONSAI_2B_DELTANET_HEADS
    };

    assert!(matches!(
        GatedDeltaChunking::new(headless, 64, 1),
        Err(GatedDeltaLayoutError::EmptyDimension(_))
    ));
    assert!(matches!(
        GatedDeltaChunking::new(BONSAI_2B_DELTANET_HEADS, 64, 0),
        Err(GatedDeltaLayoutError::EmptyDimension(_))
    ));
}
