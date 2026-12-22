//! Bounded per-request evidence explaining persistent astro SSD prompt cache behavior.
//!
//! These types cross the worker/daemon boundary and can enter local JSONL
//! performance logs. They intentionally contain counters, enums, and a short hash
//! prefix only—never prompts, complete hashes, model paths, or tensor contents.

use serde::{Deserialize, Deserializer, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerAstroSsdPromptCacheLookupOutcome {
    Hit,
    Miss,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerAstroSsdPromptCacheMissReason {
    /// The prompt does not contain one complete astro SSD prompt cache block.
    PromptTooShortForAstroSsdPromptCache,
    /// The content-addressed root sequence block was not durable.
    RootSequenceStateBlockMissing,
    /// Sequence ancestry matched, but no required restart boundary was available.
    BoundaryStateSnapshotMissing,
}

/// Whether this request adopted the retained live decoder state instead of
/// restoring the prefix KV from the disk store (issue #1167). Absent when the
/// adoption lever is off.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerInMemoryPrefixAdoptionOutcome {
    /// The live state covered at least the disk-matched prefix: zero disk
    /// block reads, the append-only state continued directly.
    Adopted,
    /// No retained state existed (restart, different conversation, policy drop).
    NoRetainedState,
    /// The retained chain diverged from this prompt's chain root.
    ChainMismatch,
    /// The retained chain matched less than the disk store; the disk restore served.
    RetainedStateShorter,
}

/// Count and byte total for one startup-cleanup reason.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerAstroSsdPromptCacheStartupCleanupCategory {
    /// Standalone files removed for this reason.
    pub artifact_count: u64,
    /// Atomic block directories removed for this reason.
    pub block_count: u64,
    /// Total non-directory bytes removed for this reason.
    pub byte_count: u64,
}

/// Bounded reason-separated evidence retained from astro SSD prompt cache startup.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerAstroSsdPromptCacheStartupCleanupEvidence {
    pub interrupted_transaction_recovery: WorkerAstroSsdPromptCacheStartupCleanupCategory,
    pub obsolete_format: WorkerAstroSsdPromptCacheStartupCleanupCategory,
    pub corrupt_current_format: WorkerAstroSsdPromptCacheStartupCleanupCategory,
    pub quota_eviction: WorkerAstroSsdPromptCacheStartupCleanupCategory,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(transparent)]
pub struct WorkerAstroSsdPromptCacheExpectedBlockHashPrefix(String);

impl WorkerAstroSsdPromptCacheExpectedBlockHashPrefix {
    #[must_use]
    pub fn from_block_hash(block_hash: [u8; 32]) -> Self {
        // Eight bytes (16 hexadecimal characters) are enough to correlate local
        // diagnostics while avoiding publication of complete content identity.
        Self(encode_block_hash_prefix(&block_hash[..8]))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

fn encode_block_hash_prefix(prefix_bytes: &[u8]) -> String {
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut encoded_prefix = String::with_capacity(prefix_bytes.len() * 2);
    for &byte in prefix_bytes {
        encoded_prefix.push(HEX_DIGITS[usize::from(byte >> 4)] as char);
        encoded_prefix.push(HEX_DIGITS[usize::from(byte & 0x0f)] as char);
    }
    encoded_prefix
}

fn is_valid_block_hash_prefix(candidate_prefix: &str) -> bool {
    candidate_prefix.len() == 16
        && candidate_prefix
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

impl<'de> Deserialize<'de> for WorkerAstroSsdPromptCacheExpectedBlockHashPrefix {
    fn deserialize<DeserializerType>(
        deserializer: DeserializerType,
    ) -> Result<Self, DeserializerType::Error>
    where
        DeserializerType: Deserializer<'de>,
    {
        let hash_prefix = String::deserialize(deserializer)?;
        if !is_valid_block_hash_prefix(&hash_prefix) {
            return Err(serde::de::Error::custom(
                "expected block hash prefix must be 16 lowercase hexadecimal characters",
            ));
        }
        Ok(Self(hash_prefix))
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerAstroSsdPromptCacheRequestDiagnostics {
    /// Final user-visible classification after longest-prefix lookup.
    pub lookup_outcome: WorkerAstroSsdPromptCacheLookupOutcome,
    /// Immutable model-derived block geometry used for this request.
    pub block_token_count: u64,
    /// Number of complete blocks represented by the prompt.
    pub complete_prompt_block_count: u64,
    /// Complete blocks eligible after retaining the final generation-start token.
    pub maximum_restorable_block_count: u64,
    /// Consecutive sequence-state blocks found from root.
    pub matched_sequence_state_block_count: u64,
    /// Blocks actually reconstructed after boundary selection.
    pub restored_block_count: u64,
    /// Token count of the restored partial tail block, when one matched.
    pub partial_tail_block_token_count: Option<u64>,
    /// First expected sequence block absent from the durable chain, if any.
    pub first_missing_sequence_state_block_index: Option<u64>,
    pub miss_reason: Option<WorkerAstroSsdPromptCacheMissReason>,
    /// Bounded correlation hint for the first expected missing block.
    pub expected_block_hash_prefix: Option<WorkerAstroSsdPromptCacheExpectedBlockHashPrefix>,
    /// Startup cleanup that can explain this first structural cold miss.
    pub startup_cleanup_evidence: Option<WorkerAstroSsdPromptCacheStartupCleanupEvidence>,
    /// Blocks physically committed by this request; idempotent reuse is excluded.
    pub published_block_count: u64,
    /// MLX buffer cache released before direct tensor materialization.
    pub allocator_bytes_cleared_for_publication: u64,
    /// Pageable expert payload evicted to satisfy publication memory pressure.
    pub expert_bytes_reclaimed_for_publication: u64,
    /// Expert payload reclaimed to admit astro SSD prompt cache reconstruction and remaining context.
    pub expert_bytes_reclaimed_for_restore: u64,
    /// In-memory prefix adoption outcome; absent when the lever is off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_memory_prefix_adoption: Option<WorkerInMemoryPrefixAdoptionOutcome>,
}

impl WorkerAstroSsdPromptCacheRequestDiagnostics {
    pub fn record_published_block(&mut self) {
        self.published_block_count = self.published_block_count.saturating_add(1);
    }
}
