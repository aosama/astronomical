//! Architecture-neutral causal input attached to one decoder-state astro SSD prompt cache block.
//!
//! Model families own the canonical bytes because only they understand which
//! non-token inputs enter the decoder at each prompt position. The persistent
//! astro SSD prompt cache treats those bytes as opaque identity and never interprets model syntax.

use std::sync::Arc;

use sha2::{Digest, Sha256};

/// One architecture-neutral non-token causal input span inside a single block.
///
/// Storing the positioned spans alongside the full-block digest lets partial-tail
/// probing and capture derive the exact causal input for any shorter prefix of
/// the block (`0..prefix_token_count`) without letting non-token inputs that
/// arrive later in the same block invalidate an earlier turn's partial tail.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AstroSsdPromptCacheBlockCausalSpan {
    pub source_digest: [u8; 32],
    pub block_token_offset: usize,
    pub source_item_start: usize,
    pub item_count: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct PositionedBlockCausalSpans {
    family_domain: Box<[u8]>,
    spans: Box<[AstroSsdPromptCacheBlockCausalSpan]>,
}

/// Canonical non-token causal input introduced by one astro SSD prompt cache block.
#[derive(Clone, Debug, Default)]
pub struct AstroSsdPromptCacheBlockCausalInput {
    canonical_digest: Option<[u8; 32]>,
    positioned_spans: Option<Arc<PositionedBlockCausalSpans>>,
}

impl PartialEq for AstroSsdPromptCacheBlockCausalInput {
    fn eq(&self, other: &Self) -> bool {
        self.canonical_digest == other.canonical_digest
    }
}

impl Eq for AstroSsdPromptCacheBlockCausalInput {}

impl AstroSsdPromptCacheBlockCausalInput {
    /// Represents a block whose decoder inputs are fully identified by its tokens and ancestry.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            canonical_digest: None,
            positioned_spans: None,
        }
    }

    /// Reduces model-owned canonical identity to one bounded digest.
    #[must_use]
    pub fn from_canonical_bytes(canonical_bytes: &[u8]) -> Self {
        if canonical_bytes.is_empty() {
            return Self::empty();
        }
        Self {
            canonical_digest: Some(Sha256::digest(canonical_bytes).into()),
            positioned_spans: None,
        }
    }

    /// Builds a block causal input from ordered positioned non-token spans under
    /// `family_domain`, retaining the spans so shorter prefixes of this block
    /// compute the exact digest of only the spans within `0..prefix_token_count`.
    #[must_use]
    pub fn from_positioned_spans(
        family_domain: &[u8],
        spans: Vec<AstroSsdPromptCacheBlockCausalSpan>,
    ) -> Self {
        if spans.is_empty() {
            return Self::empty();
        }
        let canonical_digest = digest_positioned_spans(family_domain, &spans);
        Self {
            canonical_digest: Some(canonical_digest),
            positioned_spans: Some(Arc::new(PositionedBlockCausalSpans {
                family_domain: family_domain.into(),
                spans: spans.into_boxed_slice(),
            })),
        }
    }

    /// Returns the causal input covering only token offsets `0..prefix_token_count`
    /// within this block.
    ///
    /// Spans starting at or after `prefix_token_count` did not participate in
    /// that shorter prefix and are excluded; spans straddling the boundary are
    /// clipped to `prefix_token_count`. Inputs built from opaque canonical bytes
    /// without position spans are returned unchanged.
    #[must_use]
    pub fn for_prefix_token_count(&self, prefix_token_count: usize) -> Self {
        let Some(positioned) = &self.positioned_spans else {
            return self.clone();
        };
        if positioned.spans.iter().all(|span| {
            span.block_token_offset.saturating_add(span.item_count) <= prefix_token_count
        }) {
            return self.clone();
        }
        let clipped_spans: Vec<AstroSsdPromptCacheBlockCausalSpan> = positioned
            .spans
            .iter()
            .filter_map(|span| clip_span_to_prefix(span, prefix_token_count))
            .collect();
        Self::from_positioned_spans(&positioned.family_domain, clipped_spans)
    }

    /// Returns whether this block introduces no additional non-token input.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.canonical_digest.is_none()
    }

    pub const fn canonical_digest(&self) -> Option<&[u8; 32]> {
        self.canonical_digest.as_ref()
    }
}

fn clip_span_to_prefix(
    span: &AstroSsdPromptCacheBlockCausalSpan,
    prefix_token_count: usize,
) -> Option<AstroSsdPromptCacheBlockCausalSpan> {
    if span.block_token_offset >= prefix_token_count {
        return None;
    }
    let clipped_count = span
        .item_count
        .min(prefix_token_count - span.block_token_offset);
    (clipped_count > 0).then_some(AstroSsdPromptCacheBlockCausalSpan {
        source_digest: span.source_digest,
        block_token_offset: span.block_token_offset,
        source_item_start: span.source_item_start,
        item_count: clipped_count,
    })
}

fn digest_positioned_spans(
    family_domain: &[u8],
    spans: &[AstroSsdPromptCacheBlockCausalSpan],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(family_domain);
    hasher.update((spans.len() as u64).to_be_bytes());
    for span in spans {
        hasher.update(span.source_digest);
        hasher.update((span.block_token_offset as u64).to_be_bytes());
        hasher.update((span.source_item_start as u64).to_be_bytes());
        hasher.update((span.item_count as u64).to_be_bytes());
    }
    hasher.finalize().into()
}

#[cfg(test)]
#[path = "block_causal_input_tests.rs"]
mod block_causal_input_tests;
