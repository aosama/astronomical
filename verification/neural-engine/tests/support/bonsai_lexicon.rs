//! Ternary-Bonsai-2-2B's token lexicon (issue #2900, rung 4): the one table
//! the embedding lookup reads a row of and the output head multiplies by.
//!
//! The table has 248,320 rows of 2,048, far too large to hold dense, so it
//! stays packed at 2 bits a weight. A row is decoded for a lookup; the head's
//! program takes the table as 16 slices of 15,520 rows, each under the widest
//! axis the Neural Engine takes, encoded as `bonsai_layer_weights` describes.

use neural_engine::decoder_run::token_embedding::token_meaning;
use neural_engine::documents::vocabulary_head::VocabularyHeadWeights;
use neural_engine::weights::half_precision::f16_bits_slice_to_f32;
use neural_engine::weights::shared_lookup_tables::SharedLookupTables;

use super::bonsai_layer_weights::ROTATION_BLOCK_SIZE;
use super::ternary_checkpoint::{TernaryCheckpoint, TernaryProjection};

const LEXICON_TENSOR_PREFIX: &str = "language_model.model.embed_tokens";
const FINAL_NORM_TENSOR_NAME: &str = "language_model.model.norm.weight";
pub(crate) const LEXICON_SLICE_COUNT: usize = 16;
const ROWS_PER_LOOKUP_TABLE: usize = 8;

/// The packed lexicon and the final norm's gain.
pub(crate) struct BonsaiLexicon {
    packed_lexicon: TernaryProjection,
    final_norm_gain: Vec<f32>,
}

/// The lexicon as the head's program takes it, owned.
pub(crate) struct BonsaiHeadSlices {
    lexicon_slices: Vec<Vec<SharedLookupTables>>,
    /// Weights a lookup table could not hold exactly.
    pub(crate) merged_weight_count: usize,
}

impl BonsaiLexicon {
    pub(crate) fn read(checkpoint: &mut TernaryCheckpoint) -> Self {
        Self {
            packed_lexicon: checkpoint.projection_named(LEXICON_TENSOR_PREFIX),
            final_norm_gain: checkpoint.tensor_values(FINAL_NORM_TENSOR_NAME),
        }
    }

    pub(crate) fn token_count(&self) -> usize {
        self.packed_lexicon.row_count
    }

    /// The embedding lookup: the fp16 meaning of `token` the first layer reads.
    pub(crate) fn token_meaning(&self, token: u32) -> Vec<u16> {
        let stored_row =
            f16_bits_slice_to_f32(&self.packed_lexicon.fp16_weights_of_rows(token as usize, 1));
        token_meaning(&stored_row, &self.packed_lexicon.signs, ROTATION_BLOCK_SIZE)
            .expect("a lexicon row turns to the layers' basis")
    }

    /// The meanings of `tokens`, channel-major `[hidden][tokens]`.
    pub(crate) fn token_meanings(&self, tokens: &[u32]) -> Vec<u16> {
        let hidden_channels = self.packed_lexicon.input_channels;
        let mut channel_major = vec![0_u16; hidden_channels * tokens.len()];
        for (token_index, token) in tokens.iter().enumerate() {
            let meaning = self.token_meaning(*token);
            for (channel_index, meaning_value) in meaning.iter().enumerate() {
                channel_major[channel_index * tokens.len() + token_index] = *meaning_value;
            }
        }
        channel_major
    }

    /// Encodes the lexicon as the head's slices; a few seconds a slice.
    pub(crate) fn head_slices(&self) -> BonsaiHeadSlices {
        let slice_token_count = self.token_count() / LEXICON_SLICE_COUNT;
        assert_eq!(slice_token_count * LEXICON_SLICE_COUNT, self.token_count());
        let mut lexicon_slices = Vec::with_capacity(LEXICON_SLICE_COUNT);
        let mut merged_weight_count = 0;
        for slice_index in 0..LEXICON_SLICE_COUNT {
            let slice_weights = self
                .packed_lexicon
                .fp16_weights_of_rows(slice_index * slice_token_count, slice_token_count);
            let slice_tables = SharedLookupTables::from_fp16_weights(
                &slice_weights,
                slice_token_count,
                self.packed_lexicon.input_channels,
                ROWS_PER_LOOKUP_TABLE,
            )
            .expect("a lexicon slice encodes as shared lookup tables");
            merged_weight_count += slice_tables.merged_weight_count;
            lexicon_slices.push(vec![slice_tables]);
        }
        BonsaiHeadSlices {
            lexicon_slices,
            merged_weight_count,
        }
    }

    pub(crate) fn head_weights<'weights>(
        &'weights self,
        head_slices: &'weights BonsaiHeadSlices,
    ) -> VocabularyHeadWeights<'weights> {
        VocabularyHeadWeights {
            final_norm_gain: &self.final_norm_gain,
            hidden_signs: &self.packed_lexicon.signs,
            lexicon_slices: &head_slices.lexicon_slices,
        }
    }
}
