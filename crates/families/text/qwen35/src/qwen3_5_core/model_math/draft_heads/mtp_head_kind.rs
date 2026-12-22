//! The three kinds of multi-token-prediction head the engine drafts with.
//!
//! All guess the token after next from the model's own state and all feed
//! the model's output head, but they read different state: Flash-Next's head
//! reads the model's several residual lanes and runs a Flash-Next layer with
//! routed experts; a dense Qwen 3.5 head reads the model's one final hidden
//! state and runs a plain full-attention layer; a head fused into a Qwen 3.5
//! mixture-of-experts checkpoint reads that same final hidden state and runs
//! a full-attention layer with routed experts. An enum keeps every place
//! that must tell them apart an exhaustive match.

use crate::qwen3_5_core::dense::mtp_head_weights::DenseMtpHeadWeights;
use crate::qwen3_5_core::model_math::moe_mtp_head_weights::MoeMtpHeadWeights;
use crate::qwen4_exp::mtp_head_weights::FlashNextMtpHeadWeights;

#[derive(Debug)]
pub enum MtpHead {
    /// Shipped inside a Flash-Next checkpoint as its `mtp.*` tensors.
    FlashNext(Box<FlashNextMtpHeadWeights>),
    /// Shipped beside a dense Qwen 3.5 pack in its `mtp/` folder.
    DenseQwen3_5(Box<DenseMtpHeadWeights>),
    /// Fused into a Qwen 3.5 mixture-of-experts checkpoint as its
    /// `language_model.mtp.*` tensors.
    Qwen35Moe(Box<MoeMtpHeadWeights>),
}

/// Which kind of head a model hosts, apart from its weights.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MtpHeadKind {
    FlashNext,
    /// Qwen4 MoE (`Qwen4-35B-A3B`) bundled `mtp.*` head: drafts two tokens
    /// when all routed experts fit resident in memory (engine benchmark: 88.1
    /// vs 86.1 tok/s at 1 draft and 77.3 at 3 drafts; HTTP short code: 73.5
    /// vs 70.8 tok/s at 1 draft, 53.3 at 0 drafts, 32 GB limit) and one token
    /// when experts stream from storage (engine: 70.7 vs 62.5 tok/s at 2
    /// drafts; HTTP: 44.5/42.0 vs 42.7/39.7 tok/s at 2 drafts and 37.7/35.8
    /// at 0 drafts, 16 GB limit).
    Qwen4Moe {
        experts_fit_resident: bool,
    },
    DenseQwen3_5,
    /// One extra mixture-of-experts layer fused into the checkpoint as
    /// `language_model.mtp.*`, as Tiel Coder's oQ pack ships it.
    Qwen35Moe,
}

impl MtpHeadKind {
    /// The draft count a reply uses when the configuration leaves it to
    /// the engine.
    ///
    /// Flash-Next drafts one token a round: streamed after a 10,000-token
    /// prompt it read 26.2 tokens a second against 20.5 with none at a 34 GB
    /// limit and 22.5 against 21.8 at 26 GB, where two drafts read 18.8 and
    /// three 17.8, because each further draft is one more row of experts to
    /// read and compute whether it is kept or not.
    ///
    /// A dense pack drafts none: Ternary Bonsai 2 9B, held whole, already
    /// writes about 80 tokens a second, and its head cost more than it saved
    /// (code at 0.7: 70.8 plain, 66.9 with one draft). A one-draft round took
    /// 20.3 ms (2.9 drafting, 16.5 verifying two rows, 0.8 picking) for 1.56
    /// tokens, against 12.1 ms of GPU time for a plain token. The head still
    /// drafts when the configuration asks for a count.
    ///
    /// A fused mixture-of-experts head drafts two, its drafts scoring the
    /// draft vocabulary (`draft_vocabulary.rs`). On Tiel Coder 35B-A3B
    /// oQ6e, held whole, code at 0.7 took 11.96 ms a token with one draft
    /// over the whole output head, 11.31 with one over the draft
    /// vocabulary, 10.15 with two and 10.78 with three
    /// (`cargo measure draft-vocabulary-rounds`): the draft vocabulary cut a
    /// draft step from about 3.0 to 1.1 ms, which is what lets a second
    /// draft pay for the expert row it adds to the verify, and a third
    /// costs more than the 0.4 tokens a round it keeps.
    #[must_use]
    pub const fn automatic_draft_tokens(self) -> u32 {
        match self {
            Self::FlashNext => 1,
            Self::Qwen4Moe {
                experts_fit_resident: true,
            } => 2,
            Self::Qwen4Moe {
                experts_fit_resident: false,
            } => 1,
            Self::Qwen35Moe => 2,
            Self::DenseQwen3_5 => 0,
        }
    }
}

/// The most tokens a round drafts: none without a hosted head, the
/// configured count when there is one, otherwise the head kind's own.
#[must_use]
pub fn resolved_mtp_draft_token_count(
    configured_draft_tokens: Option<u32>,
    hosted_head_kind: Option<MtpHeadKind>,
) -> u32 {
    let Some(head_kind) = hosted_head_kind else {
        return 0;
    };
    configured_draft_tokens.unwrap_or(head_kind.automatic_draft_tokens())
}

impl MtpHead {
    /// What the head occupies once a reply drafts with it.
    #[must_use]
    pub const fn payload_byte_count(&self) -> u64 {
        match self {
            Self::FlashNext(head) => head.payload_byte_count,
            Self::DenseQwen3_5(head) => head.payload_byte_count,
            Self::Qwen35Moe(head) => head.payload_byte_count,
        }
    }

    /// Which kind of head this is.
    #[must_use]
    pub const fn kind(&self) -> MtpHeadKind {
        match self {
            Self::FlashNext(_) => MtpHeadKind::FlashNext,
            Self::DenseQwen3_5(_) => MtpHeadKind::DenseQwen3_5,
            Self::Qwen35Moe(_) => MtpHeadKind::Qwen35Moe,
        }
    }
}

#[cfg(test)]
#[path = "mtp_head_kind_tests.rs"]
mod mtp_head_kind_tests;
