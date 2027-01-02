//! Properties any Inkling 2 pack must have, checked on synthetic looped and
//! unlooped packs sharing a single MLX runtime initialization so `nextest`
//! does not pay 14 cold Metal VM startups and SafeTensors quantizations.

use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use model_primitives::synthetic_weights_test_support::initialize_test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;
use text_generation::decoder_state::family_decoder_state::FamilyDecoderState;

use super::synthetic_pack::{
    HIDDEN_SIZE, SLIDING_WINDOW_TOKENS, SyntheticShape, VOCABULARY_SIZE, write_synthetic_pack,
};
use super::{GraphEvaluation, LanguageModel};
use crate::request_memory::Inkling2RequestMemory;
use crate::vision::{PictureRowCursor, with_picture_rows};

pub(super) const SEQUENCE_TOKENS: usize = 21;
const COMPACT_STEP: f32 = 1.0 / 64.0;
const LARGEST_CHANNEL_GAP: f32 = 4.0 * COMPACT_STEP;
const MEAN_CHANNEL_GAP: f32 = 0.5 * COMPACT_STEP;
const SYNTHETIC_IMAGE_TOKEN: u32 = 3;
const PICTURE_RUN: std::ops::Range<usize> = 6..13;

pub(super) fn looped_shape() -> SyntheticShape {
    SyntheticShape {
        layer_count: 5,
        core: Some((2, 4, 2)),
        sliding_layers: vec![0, 2, 4],
        layers_per_residual_block: 2,
    }
}

pub(super) fn unlooped_shape() -> SyntheticShape {
    SyntheticShape {
        layer_count: 3,
        core: None,
        sliding_layers: vec![1],
        layers_per_residual_block: 3,
    }
}

fn loaded(runtime: &MlxRuntime, shape: &SyntheticShape, folder_name: &str) -> LanguageModel {
    let pack_directory = write_synthetic_pack(runtime, shape, folder_name);
    let model = LanguageModel::load(runtime, &pack_directory);
    let model = model.and_then(|model| model.materialize(runtime).map(|()| model));
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    model.expect("the synthetic pack loads")
}

fn sequence_token_ids() -> Vec<i32> {
    (0..SEQUENCE_TOKENS)
        .map(|token_index| ((token_index * 37 + 11) % (VOCABULARY_SIZE as usize - 6)) as i32)
        .collect()
}

fn output_rows(
    runtime: &MlxRuntime,
    model: &LanguageModel,
    request_memory: &mut Inkling2RequestMemory,
    token_ids: &[i32],
    piece_sizes: &[usize],
) -> Vec<f32> {
    let mut rows = Vec::new();
    let mut first_token = 0;
    for piece_size in piece_sizes {
        let piece = &token_ids[first_token..first_token + piece_size];
        first_token += piece_size;
        let graph_evaluation = if *piece_size == 1 {
            GraphEvaluation::Deferred
        } else {
            GraphEvaluation::AfterEachLayer
        };
        let embeddings = model.embed_tokens(runtime, piece).expect("tokens embed");
        let piece_rows = model
            .forward_chunk(
                runtime,
                &embeddings,
                request_memory,
                graph_evaluation,
                &mut PerformanceAttribution::disabled(),
            )
            .expect("the forward runs");
        let mut arrays_to_evaluate: Vec<&MlxArray> = vec![&piece_rows];
        request_memory.append_evaluation_arrays(&mut arrays_to_evaluate);
        runtime
            .evaluate_arrays(&arrays_to_evaluate)
            .expect("the piece evaluates");
        let wide_rows = runtime
            .astype(&piece_rows, mlx_bridge::MlxDtype::Float32)
            .expect("rows widen");
        rows.extend(wide_rows.to_vec_f32().expect("rows are readable"));
    }
    assert_eq!(first_token, token_ids.len());
    rows
}

pub(super) fn fresh_rows(
    runtime: &MlxRuntime,
    model: &LanguageModel,
    piece_sizes: &[usize],
) -> Vec<f32> {
    let mut request_memory = model.empty_request_memory(8).expect("memory builds");
    output_rows(
        runtime,
        model,
        &mut request_memory,
        &sequence_token_ids(),
        piece_sizes,
    )
}

fn channel_gaps(left_rows: &[f32], right_rows: &[f32]) -> (f32, f32) {
    assert_eq!(left_rows.len(), right_rows.len());
    let mut largest_gap = 0.0_f32;
    let mut gap_total = 0.0_f32;
    for (left, right) in left_rows.iter().zip(right_rows) {
        assert!(left.is_finite() && right.is_finite(), "rows must be finite");
        largest_gap = largest_gap.max((left - right).abs());
        gap_total += (left - right).abs();
    }
    (largest_gap, gap_total / left_rows.len() as f32)
}

pub(super) fn assert_same_rows(left_rows: &[f32], right_rows: &[f32], feeding: &str) {
    let (largest_gap, mean_gap) = channel_gaps(left_rows, right_rows);
    assert!(
        largest_gap < LARGEST_CHANNEL_GAP && mean_gap < MEAN_CHANNEL_GAP,
        "{feeding}: largest gap {largest_gap}, mean gap {mean_gap}"
    );
}

fn assert_feeding_and_history(runtime: &MlxRuntime, model: &LanguageModel, check_history: bool) {
    let whole = fresh_rows(runtime, model, &[SEQUENCE_TOKENS]);
    assert_eq!(whole.len(), SEQUENCE_TOKENS * HIDDEN_SIZE as usize);
    let in_chunks = fresh_rows(runtime, model, &[5, SEQUENCE_TOKENS - 5]);
    let token_by_token = fresh_rows(runtime, model, &[1; SEQUENCE_TOKENS]);
    assert_same_rows(&whole, &in_chunks, "two chunks");
    assert_same_rows(&whole, &token_by_token, "a token at a time");

    let mut prompt_then_reply = vec![SLIDING_WINDOW_TOKENS as usize - 1];
    prompt_then_reply.resize(SEQUENCE_TOKENS - SLIDING_WINDOW_TOKENS as usize + 2, 1);
    assert_same_rows(
        &whole,
        &fresh_rows(runtime, model, &prompt_then_reply),
        "prompt then reply",
    );

    if check_history {
        let mut other_start = sequence_token_ids();
        other_start[0] = (other_start[0] + 1) % 90;
        let mut other_memory = model.empty_request_memory(8).expect("memory builds");
        let other_rows = output_rows(
            runtime,
            model,
            &mut other_memory,
            &other_start,
            &[SEQUENCE_TOKENS],
        );
        let next_row = HIDDEN_SIZE as usize..2 * HIDDEN_SIZE as usize;
        let (largest_gap, mean_gap) = channel_gaps(&whole[next_row.clone()], &other_rows[next_row]);
        assert!(largest_gap > LARGEST_CHANNEL_GAP && mean_gap > MEAN_CHANNEL_GAP);
    }
}

fn assert_snapshot_and_restores(runtime: &MlxRuntime, model: &LanguageModel) {
    let token_ids = sequence_token_ids();
    let (prefix, suffix) = token_ids.split_at(12);
    let mut live_memory = model.empty_request_memory(8).expect("memory builds");
    output_rows(runtime, model, &mut live_memory, prefix, &[prefix.len()]);
    let mut snapshot = live_memory.snapshot().expect("snapshot copies");
    let continued = output_rows(runtime, model, &mut live_memory, suffix, &[suffix.len()]);
    let restored_snapshot = snapshot
        .as_any_mut()
        .downcast_mut::<Inkling2RequestMemory>()
        .expect("family snapshot");
    let from_snapshot = output_rows(runtime, model, restored_snapshot, suffix, &[1; 9]);
    assert_same_rows(&continued, &from_snapshot, "from snapshot");

    // Check both unfilled-window (`[4]`) and rolled-ring-order (`[9, 1, 1, 1]`) block restores.
    for (prefix_pieces, block_tokens) in [(&[4_usize][..], 4_usize), (&[9, 1, 1, 1][..], 4)] {
        let prefix_len: usize = prefix_pieces.iter().sum();
        let mut original = model.empty_request_memory(8).expect("memory");
        output_rows(
            runtime,
            model,
            &mut original,
            &token_ids[..prefix_len],
            prefix_pieces,
        );
        let mut blocks = Vec::new();
        for start in (0..prefix_len).step_by(block_tokens) {
            let end = (start + block_tokens).min(prefix_len);
            blocks.push(
                original
                    .sequence_tensors(runtime, start as i32..end as i32)
                    .unwrap(),
            );
        }
        let boundary = original.boundary_tensors(runtime).unwrap();
        let mut restored = model.empty_request_memory(8).expect("memory");
        restored
            .restore(runtime, &blocks, prefix_len as i32, &boundary)
            .unwrap();
        let rest = &token_ids[prefix_len..];
        let step_ones = vec![1; rest.len()];
        assert_eq!(
            output_rows(runtime, model, &mut original, rest, &step_ones),
            output_rows(runtime, model, &mut restored, rest, &step_ones)
        );
    }
}

fn synthetic_picture_rows(runtime: &MlxRuntime, seed: f32) -> MlxArray {
    let row_count = PICTURE_RUN.len();
    let values: Vec<f32> = (0..row_count * HIDDEN_SIZE as usize)
        .map(|index| ((index as f32 * 0.37 + seed).sin()) * 0.5)
        .collect();
    let rows = runtime
        .array_from_f32(&values, &[row_count as i32, HIDDEN_SIZE])
        .unwrap();
    runtime
        .astype(&rows, mlx_bridge::MlxDtype::BFloat16)
        .unwrap()
}

fn rows_with_a_picture(
    runtime: &MlxRuntime,
    model: &LanguageModel,
    picture_rows: &MlxArray,
    piece_sizes: &[usize],
) -> Vec<f32> {
    let mut token_ids = sequence_token_ids();
    for pos in PICTURE_RUN {
        token_ids[pos] = SYNTHETIC_IMAGE_TOKEN as i32;
    }
    let mut request_memory = model.empty_request_memory(8).expect("memory builds");
    let mut used_row_count = 0_usize;
    let mut rows = Vec::new();
    let mut first_token = 0;
    for piece_size in piece_sizes {
        let piece = &token_ids[first_token..first_token + piece_size];
        first_token += piece_size;
        let unsigned_piece: Vec<u32> = piece.iter().map(|&id| id as u32).collect();
        let embeddings = model.embed_tokens(runtime, piece).unwrap();
        let embeddings = with_picture_rows(
            runtime,
            &embeddings,
            &unsigned_piece,
            PictureRowCursor {
                picture_rows,
                used_row_count: &mut used_row_count,
                image_token_id: SYNTHETIC_IMAGE_TOKEN,
            },
        )
        .unwrap();
        let piece_rows = model
            .forward_chunk(
                runtime,
                &embeddings,
                &mut request_memory,
                GraphEvaluation::AfterEachLayer,
                &mut PerformanceAttribution::disabled(),
            )
            .unwrap();
        let mut arrays_to_evaluate: Vec<&MlxArray> = vec![&piece_rows];
        request_memory.append_evaluation_arrays(&mut arrays_to_evaluate);
        runtime.evaluate_arrays(&arrays_to_evaluate).unwrap();
        rows.extend(
            runtime
                .astype(&piece_rows, mlx_bridge::MlxDtype::Float32)
                .unwrap()
                .to_vec_f32()
                .unwrap(),
        );
    }
    assert_eq!(used_row_count, PICTURE_RUN.len());
    rows
}

fn assert_pictures_and_refusals(runtime: &MlxRuntime, model: &LanguageModel) {
    let pic_zero = synthetic_picture_rows(runtime, 0.0);
    let whole_pic = rows_with_a_picture(runtime, model, &pic_zero, &[SEQUENCE_TOKENS]);
    let split_pic = rows_with_a_picture(runtime, model, &pic_zero, &[9, SEQUENCE_TOKENS - 9]);
    assert_same_rows(&whole_pic, &split_pic, "chunk boundary inside picture");

    let other_pic = rows_with_a_picture(
        runtime,
        model,
        &synthetic_picture_rows(runtime, 1.0),
        &[SEQUENCE_TOKENS],
    );
    assert!(channel_gaps(&whole_pic, &other_pic).0 > LARGEST_CHANNEL_GAP);
    let prefix_width = PICTURE_RUN.start * HIDDEN_SIZE as usize;
    assert_eq!(whole_pic[..prefix_width], other_pic[..prefix_width]);

    // Refusals: wrong chunk width, mismatched restore token count, boundary before blocks, missing tensor.
    let narrow_rows = runtime.array_from_f32(&[0.0; 16], &[1, 2, 8]).unwrap();
    let mut memory = model.empty_request_memory(8).unwrap();
    assert!(
        model
            .forward_chunk(
                runtime,
                &narrow_rows,
                &mut memory,
                GraphEvaluation::Deferred,
                &mut PerformanceAttribution::disabled(),
            )
            .is_err()
    );

    let token_ids = sequence_token_ids();
    output_rows(runtime, model, &mut memory, &token_ids[..12], &[12]);
    let blocks = vec![memory.sequence_tensors(runtime, 0..12).unwrap()];
    let boundary = memory.boundary_tensors(runtime).unwrap();
    let mut empty_target = model.empty_request_memory(8).unwrap();
    assert!(empty_target.absorb_boundary(runtime, &boundary).is_err());
    assert!(
        empty_target
            .restore(runtime, &blocks, 11, &boundary)
            .is_err()
    );
    assert!(memory.sequence_tensors(runtime, 8..13).is_err());

    let pack_directory = write_synthetic_pack(runtime, &looped_shape(), "missing-tensor");
    let index_path = pack_directory.join("model.safetensors.index.json");
    let mut index: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&index_path).unwrap()).unwrap();
    index["weight_map"]
        .as_object_mut()
        .unwrap()
        .remove("model.language_model.layers.3.q_message_gate.down_proj.weight");
    std::fs::write(&index_path, index.to_string()).unwrap();
    let load_err = LanguageModel::load(runtime, &pack_directory).err();
    std::fs::remove_dir_all(&pack_directory).unwrap();
    assert!(load_err.unwrap().to_string().contains("q_message_gate"));
}

fn assert_linear_verify_rewind_and_tap_capture(runtime: &MlxRuntime, model: &LanguageModel) {
    let token_ids = sequence_token_ids();
    // Test both unfilled sliding window (prefix=4) and wrapped sliding window (prefix=12 > 8).
    for prefix_len in [4_usize, 12_usize] {
        let verify_len = 5_usize;
        for kept_len in [1_usize, 3_usize, verify_len] {
            let mut reference_memory = model.empty_request_memory(8).expect("memory");
            output_rows(
                runtime,
                model,
                &mut reference_memory,
                &token_ids[..prefix_len + kept_len],
                &[prefix_len, kept_len],
            );
            let follow_up = &token_ids[prefix_len + kept_len..prefix_len + kept_len + 3];
            let expected_after =
                output_rows(runtime, model, &mut reference_memory, follow_up, &[1, 1, 1]);

            let mut verify_memory = model.empty_request_memory(8).expect("memory");
            output_rows(
                runtime,
                model,
                &mut verify_memory,
                &token_ids[..prefix_len],
                &[prefix_len],
            );
            let verify_tokens = &token_ids[prefix_len..prefix_len + verify_len];
            let verify_embeddings = model.embed_tokens(runtime, verify_tokens).expect("embed");
            let visit_count = model.layer_visit_count() as i32;
            let tap_ids = [0_i32, visit_count - 1, visit_count];
            verify_memory.begin_linear_verify();
            let output = model
                .forward_chunk_with_taps(
                    runtime,
                    &verify_embeddings,
                    &mut verify_memory,
                    GraphEvaluation::Deferred,
                    &tap_ids,
                    &mut PerformanceAttribution::disabled(),
                )
                .expect("verify forward with taps");
            assert_eq!(output.hidden_state_taps.len(), tap_ids.len());
            for tap in &output.hidden_state_taps {
                assert_eq!(tap.shape(), vec![1, verify_len as i32, HIDDEN_SIZE]);
            }
            let commit = verify_memory
                .take_linear_verify_commit()
                .expect("take verify commit");
            let mut eval_roots: Vec<&MlxArray> = vec![&output.final_rows];
            eval_roots.extend(output.hidden_state_taps.iter());
            verify_memory.append_evaluation_arrays(&mut eval_roots);
            commit.append_evaluation_arrays(&mut eval_roots);
            runtime.evaluate_arrays(&eval_roots).expect("eval verify");
            verify_memory
                .commit_linear_verify(runtime, commit, kept_len as i32)
                .expect("commit kept prefix");

            let actual_after =
                output_rows(runtime, model, &mut verify_memory, follow_up, &[1, 1, 1]);
            assert_same_rows(
                &expected_after,
                &actual_after,
                &format!("linear verify rewind prefix={prefix_len} kept={kept_len}/{verify_len}"),
            );
        }
    }
}

#[test]
#[file_serial]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs MLX's GPU: gather_qmm global scale"
)]
fn should_preserve_inkling2_rows_across_chunking_pictures_snapshots_and_refusals() {
    let runtime = initialize_test_runtime();
    let looped_model = loaded(&runtime, &looped_shape(), "looped");
    assert_feeding_and_history(&runtime, &looped_model, true);
    assert_snapshot_and_restores(&runtime, &looped_model);
    assert_linear_verify_rewind_and_tap_capture(&runtime, &looped_model);
    assert_pictures_and_refusals(&runtime, &looped_model);

    let unlooped_model = loaded(&runtime, &unlooped_shape(), "unlooped");
    assert_feeding_and_history(&runtime, &unlooped_model, false);
}
