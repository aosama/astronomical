//! Stable, model-isolated hashing for persistent decoder-state blocks.

use sha2::{Digest, Sha256};

use crate::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;
use crate::astro_ssd_prompt_cache::model_contract::AstroSsdPromptCacheModelContract;

#[cfg(test)]
mod tests;

const ASTRO_SSD_PROMPT_CACHE_ROOT_SEED: &[u8] = b"astronomical-astro-decoder-state-cache-root";
const ASTRO_SSD_PROMPT_CACHE_BLOCK_CAUSAL_INPUT_DOMAIN: &[u8] =
    b"astronomical-astro-decoder-state-cache-block-causal-input";
const ASTRO_SSD_PROMPT_CACHE_LINEAGE_ANCHOR_DOMAIN: &[u8] =
    b"astronomical-astro-ssd-prompt-cache-lineage-anchor-v1";
/// Number of leading tokens bound into a block's lineage anchor digest so
/// monotonically growing partial tails from one conversation stay grouped
/// while divergent branches under the same parent stay isolated.
pub const LINEAGE_ANCHOR_TOKEN_COUNT: usize = 32;

/// One immutable, content-addressed block identity inside a model-state chain.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AstroSsdPromptCacheBlockKey {
    block_hash: [u8; 32],
    lineage_anchor_digest: [u8; 16],
    block_index: u32,
    token_count: u32,
    block_token_count: usize,
    storage_contract_fingerprint: [u8; 32],
}

impl AstroSsdPromptCacheBlockKey {
    /// Hashes the first block under one exact model storage contract.
    pub fn for_root_block(
        astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
        block_tokens: &[u32],
    ) -> Result<Self, AstroSsdPromptCacheBlockKeyError> {
        Self::for_root_block_with_causal_input(
            astro_ssd_prompt_cache_model_contract,
            block_tokens,
            &AstroSsdPromptCacheBlockCausalInput::empty(),
        )
    }

    /// Hashes the first block while binding non-token causal input introduced there.
    pub fn for_root_block_with_causal_input(
        astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
        block_tokens: &[u32],
        block_causal_input: &AstroSsdPromptCacheBlockCausalInput,
    ) -> Result<Self, AstroSsdPromptCacheBlockKeyError> {
        let block_token_count = astro_ssd_prompt_cache_model_contract.block_token_count();
        validate_block_tokens(block_tokens, block_token_count)?;
        // Persisted tensors are reusable only when their complete storage geometry agrees.
        // Carrying the contract fingerprint in the root digest prevents equal prompt tokens from
        // crossing model revisions, dtypes, layer layouts, or model-derived block lengths.
        let storage_contract_fingerprint =
            astro_ssd_prompt_cache_model_contract.storage_contract_fingerprint();
        let block_hash = chain_hash_with_causal_input(
            None,
            &storage_contract_fingerprint,
            block_tokens,
            block_causal_input,
        );
        let lineage_anchor_digest = compute_lineage_anchor_digest(
            None,
            &storage_contract_fingerprint,
            block_tokens,
            block_causal_input,
        );
        Ok(Self {
            block_hash,
            lineage_anchor_digest,
            block_index: 0,
            token_count: u32::try_from(block_tokens.len())
                .map_err(|_| AstroSsdPromptCacheBlockKeyError::BlockTokenCountOverflow)?,
            block_token_count,
            storage_contract_fingerprint,
        })
    }

    /// Hashes the next block in the chain, carrying the complete storage identity forward.
    pub fn for_child_block(
        &self,
        block_tokens: &[u32],
    ) -> Result<Self, AstroSsdPromptCacheBlockKeyError> {
        self.for_child_block_with_causal_input(
            block_tokens,
            &AstroSsdPromptCacheBlockCausalInput::empty(),
        )
    }

    /// Hashes the next block with the non-token causal input introduced by that block.
    pub fn for_child_block_with_causal_input(
        &self,
        block_tokens: &[u32],
        block_causal_input: &AstroSsdPromptCacheBlockCausalInput,
    ) -> Result<Self, AstroSsdPromptCacheBlockKeyError> {
        validate_block_tokens(block_tokens, self.block_token_count)?;
        // Include the parent digest rather than only the child tokens so a shared suffix cannot
        // restore state produced by a divergent prompt prefix.
        let block_hash = chain_hash_with_causal_input(
            Some(&self.block_hash),
            &self.storage_contract_fingerprint,
            block_tokens,
            block_causal_input,
        );
        let lineage_anchor_digest = compute_lineage_anchor_digest(
            Some(&self.block_hash),
            &self.storage_contract_fingerprint,
            block_tokens,
            block_causal_input,
        );
        let next_block_index = self
            .block_index
            .checked_add(1)
            .ok_or(AstroSsdPromptCacheBlockKeyError::BlockIndexOverflow)?;
        Ok(Self {
            block_hash,
            lineage_anchor_digest,
            block_index: next_block_index,
            token_count: u32::try_from(block_tokens.len())
                .map_err(|_| AstroSsdPromptCacheBlockKeyError::BlockTokenCountOverflow)?,
            block_token_count: self.block_token_count,
            storage_contract_fingerprint: self.storage_contract_fingerprint,
        })
    }

    #[must_use]
    pub const fn block_hash(&self) -> [u8; 32] {
        self.block_hash
    }

    #[must_use]
    pub const fn lineage_anchor_digest(&self) -> [u8; 16] {
        self.lineage_anchor_digest
    }

    #[must_use]
    pub const fn is_partial_tail(&self) -> bool {
        (self.token_count as usize) < self.block_token_count
    }

    #[must_use]
    pub const fn block_index(&self) -> u32 {
        self.block_index
    }

    #[must_use]
    pub const fn token_count(&self) -> usize {
        self.token_count as usize
    }

    #[must_use]
    pub const fn block_token_count(&self) -> usize {
        self.block_token_count
    }
}

fn validate_block_tokens(
    block_tokens: &[u32],
    block_token_count: usize,
) -> Result<(), AstroSsdPromptCacheBlockKeyError> {
    if block_tokens.is_empty() {
        return Err(AstroSsdPromptCacheBlockKeyError::EmptyBlockTokens);
    }
    if block_tokens.len() > block_token_count {
        return Err(
            AstroSsdPromptCacheBlockKeyError::BlockTokenCountExceedsBlock {
                actual_token_count: block_tokens.len(),
                maximum_token_count: block_token_count,
            },
        );
    }
    Ok(())
}

fn chain_hash_with_causal_input(
    parent_hash: Option<&[u8; 32]>,
    storage_contract_fingerprint: &[u8; 32],
    block_tokens: &[u32],
    block_causal_input: &AstroSsdPromptCacheBlockCausalInput,
) -> [u8; 32] {
    let mut block_digest = Sha256::new();
    if let Some(parent_hash) = parent_hash {
        block_digest.update(parent_hash);
    } else {
        block_digest.update(ASTRO_SSD_PROMPT_CACHE_ROOT_SEED);
    }
    block_digest.update(storage_contract_fingerprint);
    if let Some(block_causal_input_digest) = block_causal_input.canonical_digest() {
        block_digest.update(ASTRO_SSD_PROMPT_CACHE_BLOCK_CAUSAL_INPUT_DOMAIN);
        block_digest.update(block_causal_input_digest);
    }
    for block_token in block_tokens {
        block_digest.update(block_token.to_be_bytes());
    }
    block_digest.finalize().into()
}

fn compute_lineage_anchor_digest(
    parent_hash: Option<&[u8; 32]>,
    storage_contract_fingerprint: &[u8; 32],
    block_tokens: &[u32],
    block_causal_input: &AstroSsdPromptCacheBlockCausalInput,
) -> [u8; 16] {
    let mut lineage_hasher = Sha256::new();
    lineage_hasher.update(ASTRO_SSD_PROMPT_CACHE_LINEAGE_ANCHOR_DOMAIN);
    if let Some(parent_hash) = parent_hash {
        lineage_hasher.update(parent_hash);
    } else {
        lineage_hasher.update(ASTRO_SSD_PROMPT_CACHE_ROOT_SEED);
    }
    lineage_hasher.update(storage_contract_fingerprint);
    if let Some(block_causal_input_digest) = block_causal_input.canonical_digest() {
        lineage_hasher.update(ASTRO_SSD_PROMPT_CACHE_BLOCK_CAUSAL_INPUT_DOMAIN);
        lineage_hasher.update(block_causal_input_digest);
    }
    let anchor_token_count = block_tokens.len().min(LINEAGE_ANCHOR_TOKEN_COUNT);
    for anchor_token in &block_tokens[..anchor_token_count] {
        lineage_hasher.update(anchor_token.to_be_bytes());
    }
    let full_digest: [u8; 32] = lineage_hasher.finalize().into();
    let mut truncated_digest = [0_u8; 16];
    truncated_digest.copy_from_slice(&full_digest[..16]);
    truncated_digest
}

/// A persistent model-state block identity could not be produced.
#[derive(Debug, thiserror::Error)]
pub enum AstroSsdPromptCacheBlockKeyError {
    #[error("persistent model-state block tokens must not be empty")]
    EmptyBlockTokens,
    #[error(
        "persistent model-state block has {actual_token_count} tokens, maximum {maximum_token_count}"
    )]
    BlockTokenCountExceedsBlock {
        actual_token_count: usize,
        maximum_token_count: usize,
    },
    #[error("persistent model-state block token count exceeds the u32 range")]
    BlockTokenCountOverflow,
    #[error("persistent model-state block index exceeds the u32 range")]
    BlockIndexOverflow,
}
