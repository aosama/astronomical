//! Contracts for reading learned representations out of a compressed
//! lexicon: the selected entries come back unpacked, exactly as unpacking
//! the whole lexicon would give them, in the order asked for.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use qwen4_hybrid::qwen3_5_core::model_math::compressed_lexicon::CompressedLexicon;
use qwen4_hybrid::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;

const ENTRY_COUNT: i32 = 16;
const NUMBERS_PER_ENTRY: i32 = 128;
const BITS_PER_NUMBER: i32 = 4;
const NUMBERS_PER_GROUP: i32 = 64;

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the lexicon test memory limits are valid"),
    )
    .expect("the direct MLX runtime initializes")
}

/// A lexicon's three arrays, quantized from pseudo-random entries that
/// include values far from zero.
struct LexiconArrays {
    packed_entries: MlxArray,
    entry_scales: MlxArray,
    entry_offsets: MlxArray,
}

impl LexiconArrays {
    fn drawn(runtime: &MlxRuntime) -> Self {
        let random_key = runtime.random_key(2_701).expect("a key builds");
        let entries = runtime
            .random_normal(
                &[ENTRY_COUNT, NUMBERS_PER_ENTRY],
                MlxDtype::Float32,
                0.0,
                3.0,
                &random_key,
            )
            .expect("the entries are drawn");
        let (packed_entries, entry_scales, entry_offsets) = runtime
            .quantize_affine(&entries, NUMBERS_PER_GROUP, BITS_PER_NUMBER)
            .expect("the entries quantize");
        Self {
            packed_entries,
            entry_scales,
            entry_offsets,
        }
    }

    fn lexicon(&self) -> CompressedLexicon<'_> {
        CompressedLexicon {
            packed_entries: &self.packed_entries,
            entry_scales: &self.entry_scales,
            entry_offsets: &self.entry_offsets,
            bits_per_number: BITS_PER_NUMBER,
            numbers_per_group: NUMBERS_PER_GROUP,
        }
    }

    /// Every entry unpacked: what each selected row must equal.
    fn every_entry_unpacked(&self, runtime: &MlxRuntime) -> Vec<f32> {
        runtime
            .dequantize_affine(
                &self.packed_entries,
                &self.entry_scales,
                &self.entry_offsets,
                NUMBERS_PER_GROUP,
                BITS_PER_NUMBER,
            )
            .expect("the whole lexicon unpacks")
            .to_vec_f32()
            .expect("the unpacked lexicon reads back")
    }
}

fn entry_of(every_entry: &[f32], entry_index: usize) -> &[f32] {
    let width = NUMBERS_PER_ENTRY as usize;
    &every_entry[entry_index * width..(entry_index + 1) * width]
}

fn symbols(runtime: &MlxRuntime, symbol_ids: &[i32]) -> MlxArray {
    runtime
        .array_from_i32(symbol_ids, &[symbol_ids.len() as i32])
        .expect("the symbols upload")
}

fn assert_lexicon_selection_and_scale_refusal(
    runtime: &MlxRuntime,
    lexicon_arrays: &LexiconArrays,
    every_entry: &[f32],
) {
    let selected = lexicon_arrays
        .lexicon()
        .learned_representations_of(runtime, &symbols(runtime, &[3, 11, 0]))
        .expect("the representations are read")
        .to_vec_f32()
        .expect("the representations read back");
    for (row_index, entry_index) in [3_usize, 11, 0].into_iter().enumerate() {
        assert_eq!(
            entry_of(&selected, row_index),
            entry_of(every_entry, entry_index)
        );
    }

    let last_entry = ENTRY_COUNT - 1;
    let tail_row = lexicon_arrays
        .lexicon()
        .learned_representations_of(runtime, &symbols(runtime, &[last_entry]))
        .expect("the representation is read");
    assert_eq!(tail_row.shape(), vec![1, NUMBERS_PER_ENTRY]);
    assert_eq!(
        tail_row.to_vec_f32().unwrap(),
        entry_of(every_entry, last_entry as usize)
    );

    let repeated = lexicon_arrays
        .lexicon()
        .learned_representations_of(runtime, &symbols(runtime, &[7, 7]))
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert_eq!(entry_of(&repeated, 0), entry_of(&repeated, 1));

    let one_group_of_scales = runtime
        .slice(
            &lexicon_arrays.entry_scales,
            &[0, 0],
            &[ENTRY_COUNT, 1],
            &[1, 1],
        )
        .expect("the scales slice");
    let mismatched_lexicon = CompressedLexicon {
        entry_scales: &one_group_of_scales,
        ..lexicon_arrays.lexicon()
    };
    assert!(
        mismatched_lexicon
            .learned_representations_of(runtime, &symbols(runtime, &[0, 1]))
            .is_err()
    );
}

#[test]
#[file_serial]
fn should_unpack_selected_compressed_lexicon_entries_and_reject_mismatched_or_dense_tables() {
    let runtime = test_runtime();
    let lexicon_arrays = LexiconArrays::drawn(&runtime);
    let every_entry = lexicon_arrays.every_entry_unpacked(&runtime);
    assert_lexicon_selection_and_scale_refusal(&runtime, &lexicon_arrays, &every_entry);

    let affine_weights = Qwen3_5AffineWeights::Quantized {
        packed_weight: lexicon_arrays.packed_entries,
        quantization_scales: lexicon_arrays.entry_scales,
        quantization_biases: lexicon_arrays.entry_offsets,
        quantization_bits: BITS_PER_NUMBER,
        quantization_group_size: NUMBERS_PER_GROUP,
    };
    let compressed_lexicon = affine_weights
        .as_compressed_lexicon()
        .expect("affine-quantized weights read as a compressed lexicon");
    assert_eq!(compressed_lexicon.bits_per_number, BITS_PER_NUMBER);
    assert_eq!(compressed_lexicon.numbers_per_group, NUMBERS_PER_GROUP);
    let row_five = compressed_lexicon
        .learned_representations_of(&runtime, &symbols(&runtime, &[5]))
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert_eq!(row_five, entry_of(&every_entry, 5));

    let full_precision_weights = Qwen3_5AffineWeights::Unquantized {
        weight: runtime.array_from_f32(&[0.0; 8], &[2, 4]).unwrap(),
    };
    assert!(full_precision_weights.as_compressed_lexicon().is_none());
}
