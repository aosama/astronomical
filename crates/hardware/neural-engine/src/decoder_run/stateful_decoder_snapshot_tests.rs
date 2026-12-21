use super::{BankedKvRowSegment, plan_banked_kv_row_segments};
use crate::decoder_run::run_error::DecoderRunError;

#[test]
fn should_map_single_bank_and_packed_pair_archive_kv_spans_accurately() {
    // Active-only span inside bank 0 (no archives filled yet).
    assert_eq!(
        plan_banked_kv_row_segments(3, 1_024, 2_048, 0, 0, 8_192).unwrap(),
        vec![BankedKvRowSegment {
            state_name: "kv_state_3".to_owned(),
            row_offset: 1_024,
            row_count: 1_024,
        }]
    );

    // Multi-bank span crossing from archive bank 0 into paired archive bank 1 (p1[0..])
    // and paired archive bank 2 (p1[8192..]) and into active kv_state_3.
    assert_eq!(
        plan_banked_kv_row_segments(3, 7_168, 25_600, 3, 3, 8_192).unwrap(),
        vec![
            BankedKvRowSegment {
                state_name: "kv_archive_3_b0".to_owned(),
                row_offset: 7_168,
                row_count: 1_024,
            },
            BankedKvRowSegment {
                state_name: "kv_archive_3_p1".to_owned(),
                row_offset: 0,
                row_count: 8_192,
            },
            BankedKvRowSegment {
                state_name: "kv_archive_3_p1".to_owned(),
                row_offset: 8_192,
                row_count: 8_192,
            },
            BankedKvRowSegment {
                state_name: "kv_state_3".to_owned(),
                row_offset: 0,
                row_count: 1_024,
            },
        ]
    );
}

#[test]
fn should_reject_invalid_or_out_of_bounds_banked_kv_spans() {
    assert!(matches!(
        plan_banked_kv_row_segments(1, 10, 10, 0, 0, 8_192),
        Err(DecoderRunError::InvalidStateSpan { .. })
    ));
    assert!(matches!(
        plan_banked_kv_row_segments(1, 20, 10, 0, 0, 8_192),
        Err(DecoderRunError::InvalidStateSpan { .. })
    ));
    assert!(matches!(
        plan_banked_kv_row_segments(1, 0, 10, 0, 0, 0),
        Err(DecoderRunError::InvalidStateSpan { .. })
    ));
    assert!(matches!(
        plan_banked_kv_row_segments(1, 0, 8_192, 2, 1, 8_192),
        Err(DecoderRunError::InvalidStateSpan { .. })
    ));
    assert!(matches!(
        plan_banked_kv_row_segments(1, 8_192, 8_193, 0, 0, 8_192),
        Err(DecoderRunError::InvalidStateSpan { .. })
    ));
}

#[cfg(target_os = "macos")]
mod macos_round_trip {
    use std::path::Path;

    use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, compile_model_to};
    use crate::decoder_run::packed_ternary_lexicon::{
        PackedTernaryLexicon, PackedTernaryLexiconShape,
    };
    use crate::decoder_run::run_error::DecoderRunError;
    use crate::decoder_run::stateful_decoder_stack::{
        StatefulChunk, StatefulChunkBucket, StatefulDecoderStack, StatefulStackConfig,
    };
    use crate::documents::decoder_layer::attention_layer::{
        ROTARY_COSINES_NAME, ROTARY_SINES_NAME,
    };
    use crate::documents::decoder_layer::causal_attention::CONTEXT_MASK_NAME;
    use crate::documents::decoder_layer::deltanet_layer::{HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME};
    use crate::documents::decoder_layer::feature_names::layer_feature_name;
    use crate::documents::decoder_layer::stateful_decoder::{
        KEY_VALUE_STATE_PREFIX, SLOT_START_NAME,
    };
    use crate::documents::mil_graph::MilGraph;
    use crate::documents::mil_graph_operations::{BinaryOperation, Reduction, UnaryOperation};
    use crate::documents::mil_multi_function::MilMultiFunctionProgram;
    use crate::documents::package_layout::write_named_ml_package;
    use crate::documents::vocabulary_head::{FINAL_HIDDEN_STATES_NAME, logits_slice_name};
    use crate::graph_interface::{GraphFeature, GraphInt32Input, GraphState};
    use crate::weights::half_precision::{f32_slice_to_f16_bits, f32_to_f16_bits};

    const TEST_HIDDEN: usize = 32;
    const TEST_ROTARY_PAIRS: usize = 8;
    const TEST_BANK_SLOTS: usize = 16;

    fn build_kv_chunk_function(mut graph: MilGraph, token_count: usize) -> MilGraph {
        let hidden =
            graph.input(GraphFeature::new(HIDDEN_STATES_NAME, TEST_HIDDEN, token_count).unwrap());
        let rotary_cos = graph
            .input(GraphFeature::new(ROTARY_COSINES_NAME, TEST_ROTARY_PAIRS, token_count).unwrap());
        let rotary_sin = graph
            .input(GraphFeature::new(ROTARY_SINES_NAME, TEST_ROTARY_PAIRS, token_count).unwrap());
        let context_mask =
            graph.input(GraphFeature::new(CONTEXT_MASK_NAME, TEST_BANK_SLOTS, 1).unwrap());
        let slot_start = graph.int32_input(GraphInt32Input::new(SLOT_START_NAME, 1).unwrap());
        let scale = graph
            .fp16_weight_blob(
                &[1, TEST_HIDDEN, 1, 1],
                &f32_slice_to_f16_bits(&[0.125_f32; TEST_HIDDEN]),
            )
            .unwrap();
        let kv_handle = graph.state(
            GraphState::new(
                &layer_feature_name(KEY_VALUE_STATE_PREFIX, 0),
                TEST_BANK_SLOTS,
                TEST_HIDDEN,
            )
            .unwrap(),
        );
        let existing_kv = graph.read_state(&kv_handle);
        let new_kv_rows = if token_count == 1 {
            graph.reshape(&hidden, &[1, 1, 1, TEST_HIDDEN]).unwrap()
        } else {
            graph.transpose(&hidden, &[0, 3, 2, 1]).unwrap()
        };
        let updated_kv = graph
            .slice_update_axis(&existing_kv, &new_kv_rows, 1, &slot_start)
            .unwrap();
        graph.write_state(&kv_handle, &updated_kv).unwrap();

        let slot_weights = graph.unary(UnaryOperation::Exp, &context_mask).unwrap();
        let masked_kv = graph
            .binary(BinaryOperation::Multiply, &updated_kv, &slot_weights)
            .unwrap();
        let kv_sum = graph.reduce(Reduction::Sum, &masked_kv, &[1]).unwrap();
        let kv_summary = graph.reshape(&kv_sum, &[1, TEST_HIDDEN, 1, 1]).unwrap();
        let scaled_summary = graph
            .binary(BinaryOperation::Multiply, &kv_summary, &scale)
            .unwrap();

        let rotary_sum = graph
            .binary(BinaryOperation::Add, &rotary_cos, &rotary_sin)
            .unwrap();
        let rotary_by_token = graph.reduce(Reduction::Sum, &rotary_sum, &[1]).unwrap();
        let rotary_scalar = graph
            .reduce(Reduction::Sum, &rotary_by_token, &[3])
            .unwrap();
        let rotary_bias = graph
            .binary(BinaryOperation::Multiply, &rotary_scalar, &scale)
            .unwrap();

        let with_kv = graph
            .binary(BinaryOperation::Add, &hidden, &scaled_summary)
            .unwrap();
        let outputs = graph
            .binary(BinaryOperation::Add, &with_kv, &rotary_bias)
            .unwrap();
        graph.output(LAYER_OUTPUTS_NAME, &outputs).unwrap();
        graph
    }

    fn build_recurrent_chunk_function(mut graph: MilGraph, token_count: usize) -> MilGraph {
        let hidden =
            graph.input(GraphFeature::new(HIDDEN_STATES_NAME, TEST_HIDDEN, token_count).unwrap());
        let decay = graph
            .fp16_weight_blob(
                &[1, TEST_HIDDEN, 1, 1],
                &f32_slice_to_f16_bits(&[0.25_f32; TEST_HIDDEN]),
            )
            .unwrap();
        let rec_handle = graph.state(GraphState::new("rec_state_0", TEST_HIDDEN, 1).unwrap());
        let last_hidden = graph.slice_axis(&hidden, 3, token_count - 1, 1).unwrap();
        let prev_rec = graph.read_state(&rec_handle);
        let scaled_rec = graph
            .binary(BinaryOperation::Multiply, &prev_rec, &decay)
            .unwrap();
        let next_rec = graph
            .binary(BinaryOperation::Add, &scaled_rec, &last_hidden)
            .unwrap();
        graph.write_state(&rec_handle, &next_rec).unwrap();
        let outputs = graph
            .binary(BinaryOperation::Add, &hidden, &next_rec)
            .unwrap();
        graph.output(LAYER_OUTPUTS_NAME, &outputs).unwrap();
        graph
    }

    fn compile_two_width_chunk(
        directory: &Path,
        stem: &str,
        builder: fn(MilGraph, usize) -> MilGraph,
    ) -> StatefulChunk {
        let mut program = MilMultiFunctionProgram::new();
        for (name, width) in [("reply_1", 1_usize), ("prompt_4", 4_usize)] {
            let graph = builder(program.start_function(), width);
            program.commit_function(name, graph).unwrap();
        }
        let (interfaces, contents) = program.finish("reply_1").unwrap();
        let package = write_named_ml_package(directory, stem, &contents).unwrap();
        let compiled = directory.join(format!("{stem}.mlmodelc"));
        compile_model_to(&package, &compiled).unwrap();
        let buckets = [("reply_1", 1_usize), ("prompt_4", 4_usize)]
            .into_iter()
            .map(|(name, width)| {
                let interface = interfaces.interface(name).unwrap().clone();
                let loaded = CoreMlGraphProgram::load_function(
                    &compiled,
                    Some(name),
                    interface,
                    CoreMlComputeUnits::CpuOnly,
                )
                .unwrap();
                StatefulChunkBucket::loaded_for_tier(TEST_BANK_SLOTS, width, loaded)
            })
            .collect();
        StatefulChunk::new(buckets, TEST_BANK_SLOTS).unwrap()
    }

    fn build_two_chunk_test_stack(
        directory: &Path,
    ) -> (StatefulDecoderStack, PackedTernaryLexicon) {
        let recurrent_chunk =
            compile_two_width_chunk(directory, "chunk_rec", build_recurrent_chunk_function);
        let attention_chunk =
            compile_two_width_chunk(directory, "chunk_attn", build_kv_chunk_function);

        let mut head_graph = MilGraph::new();
        let final_hidden =
            head_graph.input(GraphFeature::new(FINAL_HIDDEN_STATES_NAME, TEST_HIDDEN, 1).unwrap());
        let first_half = head_graph
            .slice_axis(&final_hidden, 1, 0, TEST_HIDDEN / 2)
            .unwrap();
        let second_half = head_graph
            .slice_axis(&final_hidden, 1, TEST_HIDDEN / 2, TEST_HIDDEN / 2)
            .unwrap();
        head_graph
            .output(&logits_slice_name(0), &first_half)
            .unwrap();
        head_graph
            .output(&logits_slice_name(1), &second_half)
            .unwrap();
        let (head_iface, head_contents) = head_graph.finish().unwrap();
        let head_path = write_named_ml_package(directory, "output_head", &head_contents).unwrap();
        let output_head =
            CoreMlGraphProgram::load(&head_path, head_iface, CoreMlComputeUnits::CpuOnly).unwrap();

        let stack = StatefulDecoderStack::new(
            vec![recurrent_chunk, attention_chunk],
            output_head,
            StatefulStackConfig {
                hidden_channels: TEST_HIDDEN,
                lexicon_slice_count: 2,
                context_slots: TEST_BANK_SLOTS,
                bank_slots: TEST_BANK_SLOTS,
                context_tiers: vec![TEST_BANK_SLOTS],
                rotary_pair_count: TEST_ROTARY_PAIRS,
                rotary_base: 100.0,
            },
        )
        .unwrap();

        let vocab_size = 32;
        let words_per_row = TEST_HIDDEN / 16;
        let mut packed_codes = Vec::with_capacity(vocab_size * words_per_row);
        let mut fp16_scales = Vec::with_capacity(vocab_size);
        let mut fp16_biases = Vec::with_capacity(vocab_size);
        for token_index in 0..vocab_size {
            for word_index in 0..words_per_row {
                let pattern = ((token_index as u32).wrapping_mul(0x1357_2468)
                    ^ (word_index as u32).wrapping_mul(0x5555_AAAA))
                    & 0x5555_5555;
                packed_codes.push(pattern);
            }
            fp16_scales.push(f32_to_f16_bits(0.15 + (token_index % 5) as f32 * 0.03));
            fp16_biases.push(f32_to_f16_bits(-0.1));
        }
        let lexicon = PackedTernaryLexicon::new(
            PackedTernaryLexiconShape {
                row_count: vocab_size,
                input_channels: TEST_HIDDEN,
                block_input_columns: TEST_HIDDEN,
                rotation_block_size: 4,
            },
            packed_codes,
            fp16_scales,
            fp16_biases,
            vec![1.0_f32; TEST_HIDDEN],
        )
        .unwrap();
        (stack, lexicon)
    }

    #[test]
    fn should_restore_recurrent_and_kv_snapshot_with_bit_exact_logits_parity() {
        let temp_dir = tempfile::tempdir().unwrap();
        let (mut stack, lexicon) = build_two_chunk_test_stack(temp_dir.path());
        let prompt_tokens: Vec<u32> = (0..12).map(|token| (token * 3 + 1) % 32).collect();

        // Cold pass: prefill 11 tokens (2 complete 4-token blocks + 3-token partial tail),
        // capture KV spans + recurrent boundary state, then score token 12 and decode token 13.
        stack.prepare_for_target_context(TEST_BANK_SLOTS).unwrap();
        stack
            .ingest_prompt_tokens(&prompt_tokens[..11], &lexicon)
            .unwrap();
        assert_eq!(stack.attention_kv_width(1, 0).unwrap(), TEST_HIDDEN);
        assert_eq!(
            stack.state_dimensions(0, "rec_state_0").unwrap(),
            (TEST_HIDDEN, 1)
        );
        let block_0_kv = stack.read_attention_kv_span(1, 0, 0, 4).unwrap();
        let block_1_kv = stack.read_attention_kv_span(1, 0, 4, 8).unwrap();
        let tail_kv = stack.read_attention_kv_span(1, 0, 8, 11).unwrap();
        let boundary_rec = stack.read_named_state_fp16(0, "rec_state_0").unwrap();

        let last_width = stack
            .ingest_prompt_tokens(&prompt_tokens[11..12], &lexicon)
            .unwrap();
        stack.predict_head_from_last_step(last_width).unwrap();
        let cold_logits_12 = stack.read_output_head_logits().unwrap();
        stack.step_decode_without_sampling(7, &lexicon).unwrap();
        let cold_logits_13 = stack.read_output_head_logits().unwrap();

        // Wipe completely, restore the 11-token prefix across both chunks, and verify
        // bit-exact logits for both the uncached prompt token and the following decode step.
        stack.restart().unwrap();
        assert_eq!(stack.position(), 0);
        stack.begin_state_restore(11, TEST_BANK_SLOTS).unwrap();
        assert_eq!(stack.position(), 11);
        stack
            .write_restored_attention_kv_span(1, 0, 0, 4, &block_0_kv)
            .unwrap();
        stack
            .write_restored_attention_kv_span(1, 0, 4, 4, &block_1_kv)
            .unwrap();
        stack
            .write_restored_attention_kv_span(1, 0, 8, 3, &tail_kv)
            .unwrap();
        stack
            .write_named_state_fp16(0, "rec_state_0", &boundary_rec)
            .unwrap();

        let restored_width = stack
            .ingest_prompt_tokens(&prompt_tokens[11..12], &lexicon)
            .unwrap();
        stack.predict_head_from_last_step(restored_width).unwrap();
        assert_eq!(stack.read_output_head_logits().unwrap(), cold_logits_12);

        stack.step_decode_without_sampling(7, &lexicon).unwrap();
        assert_eq!(stack.read_output_head_logits().unwrap(), cold_logits_13);

        // Negative cases: invalid chunk index, oversized restore, element mismatch.
        assert!(matches!(
            stack.read_named_state_fp16(9, "rec_state_0"),
            Err(DecoderRunError::ChunkIndexOutOfBounds { .. })
        ));
        assert!(matches!(
            stack.begin_state_restore(TEST_BANK_SLOTS + 1, TEST_BANK_SLOTS + 1),
            Err(DecoderRunError::InvalidStateSpan { .. })
        ));
        assert!(matches!(
            stack.begin_state_restore(12, 8),
            Err(DecoderRunError::InvalidStateSpan { .. })
        ));
        assert!(matches!(
            stack.write_restored_attention_kv_span(1, 0, 0, 4, &[0_u16; 3]),
            Err(DecoderRunError::StateElementCountMismatch { .. })
        ));
    }
}
