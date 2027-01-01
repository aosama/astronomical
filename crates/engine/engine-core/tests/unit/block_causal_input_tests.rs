use engine_core::astro_ssd_prompt_cache::format::block_causal_input::{
    AstroSsdPromptCacheBlockCausalInput, AstroSsdPromptCacheBlockCausalSpan,
};

const TEST_DOMAIN: &[u8] = b"test-causal-domain-v1";

fn span(
    digest_byte: u8,
    block_token_offset: usize,
    source_item_start: usize,
    item_count: usize,
) -> AstroSsdPromptCacheBlockCausalSpan {
    AstroSsdPromptCacheBlockCausalSpan {
        source_digest: [digest_byte; 32],
        block_token_offset,
        source_item_start,
        item_count,
    }
}

#[test]
fn should_match_the_canonical_bytes_digest_layout_for_positioned_spans() {
    let first_span = span(7, 12, 0, 4);
    let from_spans =
        AstroSsdPromptCacheBlockCausalInput::from_positioned_spans(TEST_DOMAIN, vec![first_span]);
    let mut expected_bytes = Vec::new();
    expected_bytes.extend_from_slice(TEST_DOMAIN);
    expected_bytes.extend_from_slice(&1_u64.to_be_bytes());
    expected_bytes.extend_from_slice(&[7_u8; 32]);
    expected_bytes.extend_from_slice(&12_u64.to_be_bytes());
    expected_bytes.extend_from_slice(&0_u64.to_be_bytes());
    expected_bytes.extend_from_slice(&4_u64.to_be_bytes());
    let from_bytes = AstroSsdPromptCacheBlockCausalInput::from_canonical_bytes(&expected_bytes);

    assert_eq!(from_spans, from_bytes);
    assert_eq!(from_spans.canonical_digest(), from_bytes.canonical_digest());
}

#[test]
fn should_drop_spans_that_start_at_or_after_the_prefix_boundary() {
    let first_only = AstroSsdPromptCacheBlockCausalInput::from_positioned_spans(
        TEST_DOMAIN,
        vec![span(1, 10, 0, 4)],
    );
    let two_spans = AstroSsdPromptCacheBlockCausalInput::from_positioned_spans(
        TEST_DOMAIN,
        vec![span(1, 10, 0, 4), span(2, 20, 0, 4)],
    );

    assert_eq!(two_spans.for_prefix_token_count(20), first_only);
    assert_eq!(two_spans.for_prefix_token_count(16), first_only);
    assert_eq!(
        two_spans.for_prefix_token_count(10),
        AstroSsdPromptCacheBlockCausalInput::empty()
    );
    assert_eq!(
        two_spans.for_prefix_token_count(0),
        AstroSsdPromptCacheBlockCausalInput::empty()
    );
}

#[test]
fn should_clip_a_span_that_straddles_the_prefix_boundary() {
    let full = AstroSsdPromptCacheBlockCausalInput::from_positioned_spans(
        TEST_DOMAIN,
        vec![span(3, 10, 2, 6)],
    );
    let expected_clipped = AstroSsdPromptCacheBlockCausalInput::from_positioned_spans(
        TEST_DOMAIN,
        vec![span(3, 10, 2, 3)],
    );

    assert_eq!(full.for_prefix_token_count(13), expected_clipped);
    assert_eq!(full.for_prefix_token_count(16), full);
}

#[test]
fn should_keep_opaque_canonical_byte_inputs_unchanged_for_any_prefix() {
    let opaque = AstroSsdPromptCacheBlockCausalInput::from_canonical_bytes(b"opaque-input");

    assert_eq!(opaque.for_prefix_token_count(0), opaque);
    assert_eq!(opaque.for_prefix_token_count(10), opaque);
    assert_eq!(
        AstroSsdPromptCacheBlockCausalInput::from_positioned_spans(TEST_DOMAIN, Vec::new()),
        AstroSsdPromptCacheBlockCausalInput::empty()
    );
}
