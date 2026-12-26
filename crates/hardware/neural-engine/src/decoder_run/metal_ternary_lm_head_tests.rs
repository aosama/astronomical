use std::ffi::c_char;

use super::{
    MetalTernaryLmHead, MetalTernaryLmHeadError, bridge_error_string,
    read_final_norm_gain_from_output_head_modelc,
};
use crate::decoder_run::packed_ternary_lexicon::{PackedTernaryLexicon, PackedTernaryLexiconShape};
use crate::weights::half_precision::f32_to_f16_bits;

fn make_synthetic_lexicon(
    row_count: usize,
    hidden_channels: usize,
    block_input_columns: usize,
) -> PackedTernaryLexicon {
    let words_per_row = hidden_channels / 16;
    let blocks_per_row = hidden_channels / block_input_columns;
    let mut packed_codes = Vec::with_capacity(row_count * words_per_row);
    let mut fp16_scales = Vec::with_capacity(row_count * blocks_per_row);
    let mut fp16_biases = Vec::with_capacity(row_count * blocks_per_row);
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        state
    };
    for _ in 0..row_count {
        for _ in 0..words_per_row {
            let mut word = 0_u32;
            for slot in 0..16 {
                let code = (next_u64() % 3) as u32;
                word |= code << (2 * slot);
            }
            packed_codes.push(word);
        }
        for _ in 0..blocks_per_row {
            let scale = 0.01 + ((next_u64() % 100) as f32) * 0.001;
            fp16_scales.push(f32_to_f16_bits(scale));
            fp16_biases.push(f32_to_f16_bits(-scale));
        }
    }
    let signs: Vec<f32> = (0..hidden_channels)
        .map(|idx| if idx % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    PackedTernaryLexicon::new(
        PackedTernaryLexiconShape {
            row_count,
            input_channels: hidden_channels,
            block_input_columns,
            rotation_block_size: hidden_channels.min(512),
        },
        packed_codes,
        fp16_scales,
        fp16_biases,
        signs,
    )
    .expect("valid synthetic lexicon")
}

#[test]
fn should_decode_nul_terminated_c_char_bridge_error_buffers() {
    let empty_buffer = [0 as c_char; 8];
    assert_eq!(bridge_error_string(&empty_buffer), "");

    let mut message_buffer = [0 as c_char; 16];
    for (slot, byte) in message_buffer.iter_mut().zip(b"Metal err") {
        *slot = *byte as c_char;
    }
    assert_eq!(bridge_error_string(&message_buffer), "Metal err");

    let mut trailing_buffer = [0 as c_char; 16];
    for (slot, byte) in trailing_buffer.iter_mut().zip(b"ok\0ignored") {
        *slot = *byte as c_char;
    }
    assert_eq!(bridge_error_string(&trailing_buffer), "ok");
}

#[test]
fn should_reject_mismatched_norm_gain_and_invalid_epsilon() {
    let lexicon = make_synthetic_lexicon(16, 128, 64);
    let bad_gain = MetalTernaryLmHead::from_packed_lexicon(&lexicon, vec![1.0; 64], 1.0e-6);
    assert!(matches!(
        bad_gain,
        Err(MetalTernaryLmHeadError::InvalidConfiguration { .. })
    ));

    let bad_eps = MetalTernaryLmHead::from_packed_lexicon(&lexicon, vec![1.0; 128], 0.0);
    assert!(matches!(
        bad_eps,
        Err(MetalTernaryLmHeadError::InvalidConfiguration { .. })
    ));

    let missing = read_final_norm_gain_from_output_head_modelc(
        std::path::Path::new("/nonexistent"),
        128,
        &[],
    );
    assert!(matches!(
        missing,
        Err(MetalTernaryLmHeadError::FinalNormExtraction { .. })
    ));
}

#[cfg(target_os = "macos")]
mod macos_metal_contracts {
    use super::super::prepare_rotated_normalized_hidden;
    use super::*;
    use crate::core_ml::compile_model_to;
    use crate::documents::decoder_layer::layer_shape::DecoderLayerShape;
    use crate::documents::package_layout::write_named_ml_package;
    use crate::documents::vocabulary_head::{VocabularyHeadWeights, vocabulary_head_graph};
    use crate::weights::half_precision::{f16_bits_to_f32, f32_slice_to_f16_bits};
    use crate::weights::shared_lookup_tables::SharedLookupTables;

    fn cpu_reference_logits(
        lexicon: &PackedTernaryLexicon,
        final_norm_gain: &[f32],
        rms_norm_epsilon: f32,
        hidden_fp16: &[u16],
    ) -> Vec<f32> {
        let hidden = lexicon.hidden_channels();
        let mut rotated = vec![0.0_f32; hidden];
        prepare_rotated_normalized_hidden(
            hidden_fp16,
            final_norm_gain,
            lexicon.signs(),
            rms_norm_epsilon,
            lexicon.rotation_block_size(),
            &mut rotated,
        );
        let words_per_row = hidden / 16;
        let blocks_per_row = hidden / lexicon.block_input_columns();
        let mut logits = Vec::with_capacity(lexicon.vocabulary_size());
        for row_index in 0..lexicon.vocabulary_size() {
            let mut dot = 0.0_f32;
            for (col_index, &rot_val) in rotated.iter().enumerate() {
                let word = lexicon.packed_codes()[row_index * words_per_row + col_index / 16];
                let code = ((word >> (2 * (col_index % 16))) & 3) as f32;
                let block_idx =
                    row_index * blocks_per_row + col_index / lexicon.block_input_columns();
                let scale = f16_bits_to_f32(lexicon.fp16_scales()[block_idx]);
                let bias = f16_bits_to_f32(lexicon.fp16_biases()[block_idx]);
                dot += (scale * code + bias) * rot_val;
            }
            logits.push(dot);
        }
        logits
    }

    #[test]
    fn should_match_cpu_reference_on_non_multiple_of_32_vocab_and_bonsai_hidden_dim() {
        // Odd vocab size (37 rows) exercises tail clamping inside the 4-row SIMD
        // loop while hidden=2048, block=128 matches Bonsai-2-2B's exact inner dim.
        let lexicon = make_synthetic_lexicon(37, 2048, 128);
        let gain: Vec<f32> = (0..2048)
            .map(|idx| 0.5 + (idx % 17) as f32 * 0.05)
            .collect();
        let hidden_f32: Vec<f32> = (0..2048)
            .map(|idx| ((idx as f32 * 0.13).sin()) * 1.5)
            .collect();
        let hidden_fp16 = f32_slice_to_f16_bits(&hidden_f32);
        let expected = cpu_reference_logits(&lexicon, &gain, 1.0e-6, &hidden_fp16);

        let mut head = MetalTernaryLmHead::from_packed_lexicon(&lexicon, gain, 1.0e-6)
            .expect("Metal LM head should initialize on macOS");
        let actual_fp16 = head
            .compute_logits_from_hidden_fp16(&hidden_fp16)
            .expect("Metal LM head dispatch should succeed");
        assert_eq!(actual_fp16.len(), 37);
        for (row_index, (&ref_val, &got_bits)) in
            expected.iter().zip(actual_fp16.iter()).enumerate()
        {
            let got_val = f16_bits_to_f32(got_bits);
            assert!(
                got_val.is_finite(),
                "row {row_index} produced non-finite logit"
            );
            let abs_err = (ref_val - got_val).abs();
            assert!(
                abs_err <= 2.0e-2,
                "row {row_index} mismatch: ref={ref_val}, got={got_val}, abs_err={abs_err}"
            );
        }
    }

    #[test]
    fn should_extract_verified_final_norm_gain_from_compiled_output_head_modelc() {
        let hidden = 128;
        let vocab = 32;
        let gain: Vec<f32> = (0..hidden)
            .map(|idx| 0.25 + (idx % 9) as f32 * 0.125)
            .collect();
        let signs: Vec<f32> = (0..hidden)
            .map(|idx| if idx % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let slice_weights = f32_slice_to_f16_bits(&vec![0.125_f32; vocab * hidden]);
        let tables = SharedLookupTables::from_fp16_weights(&slice_weights, vocab, hidden, 8)
            .expect("shared tables");
        let shape = DecoderLayerShape {
            hidden_channels: hidden,
            intermediate_channels: hidden * 2,
            token_count: 1,
            rms_norm_epsilon: 1.0e-6,
            rotation_block_size: 64,
        };
        let graph = vocabulary_head_graph(
            shape,
            &VocabularyHeadWeights {
                final_norm_gain: &gain,
                hidden_signs: &signs,
                lexicon_slices: &[vec![tables]],
            },
        )
        .expect("vocab head graph");
        let (_, contents) = graph.finish().expect("finish");
        let dir = tempfile::tempdir().expect("tempdir");
        let pkg = write_named_ml_package(dir.path(), "output_head", &contents).expect("write pkg");
        let compiled = dir.path().join("output_head.mlmodelc");
        compile_model_to(&pkg, &compiled).expect("compile output_head");

        let extracted = read_final_norm_gain_from_output_head_modelc(&compiled, hidden, &signs)
            .expect("extract final_norm_gain");
        assert_eq!(extracted.len(), hidden);
        for (idx, (&ref_g, &got_g)) in gain.iter().zip(extracted.iter()).enumerate() {
            assert!(
                (ref_g - got_g).abs() < 1.0e-3,
                "gain[{idx}] mismatch: expected {ref_g}, got {got_g}"
            );
        }
    }
}
