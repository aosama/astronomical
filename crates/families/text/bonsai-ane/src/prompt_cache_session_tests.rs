#[cfg(target_os = "macos")]
mod macos_session_round_trip {
    use std::path::Path;

    use engine_core::{AstroSsdPromptCacheBlockCausalInput, AstroSsdPromptCacheDiskStoreConfig};
    use ipc_protocol::{RequestId, WorkerEvent};
    use model_discovery::families::bonsai_ane::{
        BonsaiAneChunkEntry, BonsaiAneLayerKind, BonsaiAneManifest,
    };
    use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram, compile_model_to};
    use neural_engine::decoder_run::packed_ternary_lexicon::{
        PackedTernaryLexicon, PackedTernaryLexiconShape,
    };
    use neural_engine::decoder_run::stateful_decoder_stack::{
        StatefulChunk, StatefulChunkBucket, StatefulDecoderStack, StatefulStackConfig,
    };
    use neural_engine::documents::decoder_layer::attention_layer::{
        ROTARY_COSINES_NAME, ROTARY_SINES_NAME,
    };
    use neural_engine::documents::decoder_layer::causal_attention::CONTEXT_MASK_NAME;
    use neural_engine::documents::decoder_layer::deltanet_layer::{
        HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME,
    };
    use neural_engine::documents::decoder_layer::stateful_decoder::{
        KEY_VALUE_STATE_PREFIX, SLOT_START_NAME,
    };
    use neural_engine::documents::mil_graph::MilGraph;
    use neural_engine::documents::mil_graph_operations::{
        BinaryOperation, Reduction, UnaryOperation,
    };
    use neural_engine::documents::mil_multi_function::MilMultiFunctionProgram;
    use neural_engine::documents::package_layout::write_named_ml_package;
    use neural_engine::documents::vocabulary_head::{FINAL_HIDDEN_STATES_NAME, logits_slice_name};
    use neural_engine::graph_interface::{GraphFeature, GraphInt32Input, GraphState};
    use neural_engine::weights::half_precision::{f32_slice_to_f16_bits, f32_to_f16_bits};
    use text_generation::astro_ssd_prompt_cache_visual_identity::plan_visual_block_causal_inputs;

    use crate::prompt_cache_layout::next_prefill_stop_position;
    use crate::prompt_cache_session::{BonsaiAnePromptCacheConfig, BonsaiAnePromptCacheSession};

    const SESSION_TEST_HIDDEN: usize = 16;
    const SESSION_TEST_ROTARY: usize = 4;
    const SESSION_TEST_SLOTS: usize = 24;

    fn build_session_kv_graph(mut mil: MilGraph, width: usize) -> MilGraph {
        let hidden =
            mil.input(GraphFeature::new(HIDDEN_STATES_NAME, SESSION_TEST_HIDDEN, width).unwrap());
        let cos =
            mil.input(GraphFeature::new(ROTARY_COSINES_NAME, SESSION_TEST_ROTARY, width).unwrap());
        let sin =
            mil.input(GraphFeature::new(ROTARY_SINES_NAME, SESSION_TEST_ROTARY, width).unwrap());
        let mask = mil.input(GraphFeature::new(CONTEXT_MASK_NAME, SESSION_TEST_SLOTS, 1).unwrap());
        let slot = mil.int32_input(GraphInt32Input::new(SLOT_START_NAME, 1).unwrap());
        let gain = mil
            .fp16_weight_blob(
                &[1, SESSION_TEST_HIDDEN, 1, 1],
                &f32_slice_to_f16_bits(&[0.25_f32; SESSION_TEST_HIDDEN]),
            )
            .unwrap();
        let kv_state = mil.state(
            GraphState::new(
                &format!("{KEY_VALUE_STATE_PREFIX}_0"),
                SESSION_TEST_SLOTS,
                SESSION_TEST_HIDDEN,
            )
            .unwrap(),
        );
        let prev_kv = mil.read_state(&kv_state);
        let new_rows = if width == 1 {
            mil.reshape(&hidden, &[1, 1, 1, SESSION_TEST_HIDDEN])
                .unwrap()
        } else {
            mil.transpose(&hidden, &[0, 3, 2, 1]).unwrap()
        };
        let next_kv = mil
            .slice_update_axis(&prev_kv, &new_rows, 1, &slot)
            .unwrap();
        mil.write_state(&kv_state, &next_kv).unwrap();
        let mask_exp = mil.unary(UnaryOperation::Exp, &mask).unwrap();
        let weighted = mil
            .binary(BinaryOperation::Multiply, &next_kv, &mask_exp)
            .unwrap();
        let pooled = mil.reduce(Reduction::Sum, &weighted, &[1]).unwrap();
        let pooled_vec = mil
            .reshape(&pooled, &[1, SESSION_TEST_HIDDEN, 1, 1])
            .unwrap();
        let scaled = mil
            .binary(BinaryOperation::Multiply, &pooled_vec, &gain)
            .unwrap();
        let phase_bias = mil.binary(BinaryOperation::Add, &cos, &sin).unwrap();
        let phase_sum = mil.reduce(Reduction::Sum, &phase_bias, &[1, 3]).unwrap();
        let combined = mil.binary(BinaryOperation::Add, &hidden, &scaled).unwrap();
        let final_out = mil
            .binary(BinaryOperation::Add, &combined, &phase_sum)
            .unwrap();
        mil.output(LAYER_OUTPUTS_NAME, &final_out).unwrap();
        mil
    }

    fn build_session_test_fixture(
        work_dir: &Path,
    ) -> (
        BonsaiAneManifest,
        StatefulDecoderStack,
        PackedTernaryLexicon,
    ) {
        let mut multi = MilMultiFunctionProgram::new();
        for (fn_name, width) in [("reply_1", 1_usize), ("prompt_4", 4_usize)] {
            let graph = build_session_kv_graph(multi.start_function(), width);
            multi.commit_function(fn_name, graph).unwrap();
        }
        let (ifaces, pkg_bytes) = multi.finish("reply_1").unwrap();
        let pkg = write_named_ml_package(work_dir, "session_chunk", &pkg_bytes).unwrap();
        let compiled = work_dir.join("session_chunk.mlmodelc");
        compile_model_to(&pkg, &compiled).unwrap();
        let chunk_buckets = [("reply_1", 1_usize), ("prompt_4", 4_usize)]
            .into_iter()
            .map(|(fn_name, width)| {
                let prog = CoreMlGraphProgram::load_function(
                    &compiled,
                    Some(fn_name),
                    ifaces.interface(fn_name).unwrap().clone(),
                    CoreMlComputeUnits::CpuOnly,
                )
                .unwrap();
                StatefulChunkBucket::loaded_for_tier(SESSION_TEST_SLOTS, width, prog)
            })
            .collect();
        let chunk = StatefulChunk::new(chunk_buckets, SESSION_TEST_SLOTS).unwrap();

        let mut head_mil = MilGraph::new();
        let head_in = head_mil
            .input(GraphFeature::new(FINAL_HIDDEN_STATES_NAME, SESSION_TEST_HIDDEN, 1).unwrap());
        head_mil.output(&logits_slice_name(0), &head_in).unwrap();
        let (head_iface, head_bytes) = head_mil.finish().unwrap();
        let head_pkg = write_named_ml_package(work_dir, "session_head", &head_bytes).unwrap();
        let head_prog =
            CoreMlGraphProgram::load(&head_pkg, head_iface, CoreMlComputeUnits::CpuOnly).unwrap();

        let stack = StatefulDecoderStack::new(
            vec![chunk],
            head_prog,
            StatefulStackConfig {
                hidden_channels: SESSION_TEST_HIDDEN,
                lexicon_slice_count: 1,
                context_slots: SESSION_TEST_SLOTS,
                bank_slots: SESSION_TEST_SLOTS,
                context_tiers: vec![SESSION_TEST_SLOTS],
                rotary_pair_count: SESSION_TEST_ROTARY,
                rotary_base: 50.0,
            },
        )
        .unwrap();
        (session_test_manifest(), stack, session_test_lexicon())
    }

    fn session_test_manifest() -> BonsaiAneManifest {
        BonsaiAneManifest {
            format_version: 1,
            architecture: "bonsai_ane".to_owned(),
            model_name: "session-test-ane".to_owned(),
            hidden_channels: SESSION_TEST_HIDDEN,
            intermediate_channels: SESSION_TEST_HIDDEN,
            vocabulary_size: 32,
            lexicon_slice_count: 1,
            context_slots: SESSION_TEST_SLOTS,
            bank_slots: Some(SESSION_TEST_SLOTS),
            context_tiers: vec![SESSION_TEST_SLOTS],
            rms_norm_epsilon: 1e-6,
            rotation_block_size: 4,
            rotary_pair_count: SESSION_TEST_ROTARY,
            rotary_base: 50.0,
            deltanet_head_count: 1,
            deltanet_key_head_count: None,
            deltanet_key_dimension: 16,
            deltanet_value_dimension: 16,
            deltanet_conv_kernel_width: 4,
            deltanet_recurrence_chunk_tokens: 4,
            attention_query_heads: 2,
            attention_key_value_heads: 1,
            attention_head_dimension: 8,
            attention_rotary_dimension: 8,
            function_widths: vec![4, 1],
            publish_recurrence_output_for_multi_token: false,
            output_head_file: "session_head.mlmodelc".to_owned(),
            embed_tokens_file: "embed_tokens.bin".to_owned(),
            tied_output_head: true,
            lm_head_file: None,
            chunks: vec![BonsaiAneChunkEntry {
                file_name: "session_chunk.mlmodelc".to_owned(),
                layer_kinds: vec![BonsaiAneLayerKind::Attention],
            }],
            vision: None,
            drafter: None,
            core_ai: None,
        }
    }

    fn session_test_lexicon() -> PackedTernaryLexicon {
        let codes: Vec<u32> = (0..32_u32)
            .map(|token| token.wrapping_mul(0x2468_1357) & 0x5555_5555)
            .collect();
        let scales: Vec<u16> = (0..32_usize)
            .map(|token| f32_to_f16_bits(0.2 + (token % 4) as f32 * 0.04))
            .collect();
        let biases = vec![f32_to_f16_bits(-0.05); 32];
        PackedTernaryLexicon::new(
            PackedTernaryLexiconShape {
                row_count: 32,
                input_channels: SESSION_TEST_HIDDEN,
                block_input_columns: SESSION_TEST_HIDDEN,
                rotation_block_size: 4,
            },
            codes,
            scales,
            biases,
            vec![1.0_f32; SESSION_TEST_HIDDEN],
        )
        .unwrap()
    }

    fn session_test_cache_config(
        cache_root: &Path,
        revision: &str,
        block_tokens: u32,
    ) -> BonsaiAnePromptCacheConfig {
        BonsaiAnePromptCacheConfig {
            disk_store_config: AstroSsdPromptCacheDiskStoreConfig::new(
                cache_root.to_path_buf(),
                cache_root.to_path_buf(),
                64 * 1_048_576,
            )
            .for_model("session-test-ane", revision),
            model_id: "session-test-ane".to_owned(),
            model_revision: revision.to_owned(),
            active_memory_limit_bytes: 512 * 1_048_576,
            configured_block_tokens: Some(block_tokens),
            common_prefix_stride_blocks: 1,
        }
    }

    fn run_prefill_with_cache(
        session: &mut BonsaiAnePromptCacheSession,
        stack: &mut StatefulDecoderStack,
        lexicon: &PackedTernaryLexicon,
        request_id: RequestId,
        prompt: &[u32],
        causal_inputs: Vec<AstroSsdPromptCacheBlockCausalInput>,
        pinned_offsets: Vec<usize>,
    ) -> (usize, Vec<f32>) {
        let lookup = session.lookup_prefix(prompt, &causal_inputs);
        let mut state = session
            .apply_lookup_to_stack(
                request_id,
                prompt,
                causal_inputs,
                pinned_offsets,
                &lookup,
                prompt.len() + 1,
                stack,
            )
            .unwrap();
        let restored = state.restored_token_count;
        let mut cursor = restored;
        let mut last_width = 0_usize;
        while cursor < prompt.len() {
            let stop = next_prefill_stop_position(cursor, &state.stop_positions, prompt.len());
            let step = stack.next_prefill_step_width(stop - cursor);
            last_width = stack
                .ingest_prompt_tokens(&prompt[cursor..cursor + step], lexicon)
                .unwrap();
            cursor += step;
            session.capture_after_prefill_step(stack, prompt, &mut state, cursor);
        }
        stack.predict_head_from_last_step(last_width).unwrap();
        (restored, stack.read_output_head_logits().unwrap())
    }

    #[test]
    fn should_persist_restore_partial_tail_survive_reopen_and_clear_cache() {
        let model_dir = tempfile::tempdir().unwrap();
        let cache_root = tempfile::tempdir().unwrap();
        let (manifest, mut stack, lexicon) = build_session_test_fixture(model_dir.path());
        let cache_config = session_test_cache_config(cache_root.path(), "rev-1", 4);

        let turn_1: Vec<u32> = (0..11).map(|index| (index * 3 + 1) % 32).collect();
        let mut turn_2 = turn_1.clone();
        turn_2.extend_from_slice(&[5, 9, 13, 21]);

        stack.restart().unwrap();
        let ref_width = stack.ingest_prompt_tokens(&turn_2, &lexicon).unwrap();
        stack.predict_head_from_last_step(ref_width).unwrap();
        let cold_turn_2_logits = stack.read_output_head_logits().unwrap();

        let mut session =
            BonsaiAnePromptCacheSession::open(&cache_config, &manifest, &stack).unwrap();
        let (restored_1, _) = run_prefill_with_cache(
            &mut session,
            &mut stack,
            &lexicon,
            RequestId::new(1),
            &turn_1,
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(restored_1, 0);
        session.wait_for_queued_publications();
        drop(session);

        // Simulate daemon restart / model swap: re-open fresh session against same SSD root.
        let mut reopened =
            BonsaiAnePromptCacheSession::open(&cache_config, &manifest, &stack).unwrap();
        let (restored_2, warm_turn_2_logits) = run_prefill_with_cache(
            &mut reopened,
            &mut stack,
            &lexicon,
            RequestId::new(2),
            &turn_2,
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(restored_2, 10);
        assert_eq!(warm_turn_2_logits, cold_turn_2_logits);

        match reopened.stats_event() {
            WorkerEvent::AstroSsdPromptCacheStats {
                astro_ssd_prompt_cache_hits,
                astro_ssd_prompt_cache_tokens_saved,
                astro_ssd_prompt_cache_partial_tail_hits,
                ..
            } => {
                assert_eq!(astro_ssd_prompt_cache_hits, 1);
                assert_eq!(astro_ssd_prompt_cache_tokens_saved, 10);
                assert_eq!(astro_ssd_prompt_cache_partial_tail_hits, 1);
            }
            other => panic!("unexpected stats event: {other:?}"),
        }

        reopened.wait_for_queued_publications();
        match reopened
            .clear(
                Some("session-test-ane"),
                ipc_protocol::AstroSsdPromptCacheClearScope::All,
            )
            .unwrap()
        {
            WorkerEvent::AstroSsdPromptCacheCleared {
                blocks_removed,
                bytes_freed,
                ..
            } => {
                assert!(blocks_removed > 0);
                assert!(bytes_freed > 0);
            }
            other => panic!("unexpected clear event: {other:?}"),
        }
        assert_eq!(
            reopened.lookup_prefix(&turn_2, &[]).restored_token_count(),
            0
        );
    }

    #[test]
    fn should_clip_visual_causal_inputs_for_interior_pinned_partial_tail_before_later_image() {
        let model_dir = tempfile::tempdir().unwrap();
        let cache_root = tempfile::tempdir().unwrap();
        let (manifest, mut stack, lexicon) = build_session_test_fixture(model_dir.path());
        let cache_config = session_test_cache_config(cache_root.path(), "rev-visual-clip", 8);

        let image_pad_id = 31_u32;
        // Block 0 has 8 tokens: text tokens 0..3 pinned at offset 3, followed
        // by a 2-token image at positions 4..6 inside the same block.
        let turn_1 = vec![1, 2, 3, 4, image_pad_id, image_pad_id, 5, 6, 7];
        let causal_plan_1 = plan_visual_block_causal_inputs(
            b"bonsai-ane-visual-v1",
            &turn_1,
            8,
            &[[0xAA_u8; 32]],
            &[2],
            image_pad_id,
        )
        .unwrap();

        let mut session =
            BonsaiAnePromptCacheSession::open(&cache_config, &manifest, &stack).unwrap();
        let (restored_1, _) = run_prefill_with_cache(
            &mut session,
            &mut stack,
            &lexicon,
            RequestId::new(1),
            &turn_1,
            causal_plan_1.block_causal_inputs().to_vec(),
            vec![3],
        );
        assert_eq!(restored_1, 0);
        session.wait_for_queued_publications();

        // Turn 2 shares only the text prefix [1, 2, 3] with NO image: because
        // pinned capture at offset 3 clipped the later image's causal input out
        // of the block key, Turn 2 must restore all 3 prefix tokens.
        let turn_2 = vec![1, 2, 3, 10, 11, 12];
        assert_eq!(
            session.lookup_prefix(&turn_2, &[]).restored_token_count(),
            3
        );
    }
}
