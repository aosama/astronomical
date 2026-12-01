//! Properties any Inkling 2 pack must have, checked on synthetic packs of
//! several shapes: however a sequence is fed to the model, the rows it
//! produces are the same.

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

/// Longer than the window, the relative extent and the position-scaling
/// floor of the synthetic packs.
pub(super) const SEQUENCE_TOKENS: usize = 21;
/// One step of the compact activation type (bfloat16) at the size the
/// synthetic packs' rows have, which is between two and four.
const COMPACT_STEP: f32 = 1.0 / 64.0;
/// How far two ways of feeding the same tokens may differ.
///
/// They would agree exactly but for how the GPU multiplies: MLX's float32
/// matrix product is accurate to about one part in a thousand when it
/// multiplies several rows and to float32 precision when it multiplies one
/// (measured with MLX 0.32.5, issue #2776; the CPU product is exact both
/// ways), and on some GPUs the rounding also depends on how many rows. The loop
/// messages pass through such products, so on a looped pack a reply token
/// and a prompt chunk round a third of their channels one step apart.
/// Measured: at most 1.5 steps on any channel and 0.2 of a step on
/// average, the same at every position. A wrong position, a lost window
/// row or a stale key moves whole rows by many steps.
const LARGEST_CHANNEL_GAP: f32 = 4.0 * COMPACT_STEP;
const MEAN_CHANNEL_GAP: f32 = 0.5 * COMPACT_STEP;

/// A core of two layers that opens a residual block, run twice between a
/// layer before it and one after it.
pub(super) fn looped_shape() -> SyntheticShape {
    SyntheticShape {
        layer_count: 5,
        core: Some((2, 4, 2)),
        sliding_layers: vec![0, 2, 4],
        layers_per_residual_block: 2,
    }
}

/// Three layers with no core, one of them sliding.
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
    let mut token_ids = Vec::with_capacity(SEQUENCE_TOKENS);
    for token_index in 0..SEQUENCE_TOKENS {
        token_ids.push(((token_index * 37 + 11) % (VOCABULARY_SIZE as usize - 6)) as i32);
    }
    token_ids
}

/// Feeds `token_ids` in pieces of the given sizes and returns every output
/// row, flattened.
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
    assert_eq!(
        first_token,
        token_ids.len(),
        "the pieces cover the sequence"
    );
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

/// The largest and the mean difference between two sets of rows.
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

/// `gather_qmm` with a global scale has no CPU form in MLX, so these
/// forwards run only where MLX has a GPU backend.
pub(super) fn skip_without_mlx_gpu(test_name: &str) -> bool {
    if cfg!(target_os = "macos") {
        return false;
    }
    println!(
        "skipped {test_name}: needs MLX's GPU backend; gather_qmm global scale has no CPU form"
    );
    true
}

fn assert_feeding_does_not_matter(shape: &SyntheticShape, folder_name: &str) {
    let runtime = initialize_test_runtime();
    let model = loaded(&runtime, shape, folder_name);
    let whole = fresh_rows(&runtime, &model, &[SEQUENCE_TOKENS]);
    assert_eq!(whole.len(), SEQUENCE_TOKENS * HIDDEN_SIZE as usize);
    // Two chunks split inside the first window, then a token at a time.
    let in_chunks = fresh_rows(&runtime, &model, &[5, SEQUENCE_TOKENS - 5]);
    let a_token_at_a_time = fresh_rows(&runtime, &model, &[1; SEQUENCE_TOKENS]);
    // On this development Mac chunks of several rows agree with the whole
    // sequence exactly. On other GPUs MLX tiles products by row count, and
    // the CI runner measured up to two steps apart, so chunks are held to
    // the same bound as reply tokens.
    assert_same_rows(&whole, &in_chunks, "two chunks");
    assert_same_rows(&whole, &a_token_at_a_time, "a token at a time");
    // A prompt chunk, then reply tokens that roll the window over.
    let mut prompt_then_reply = vec![SLIDING_WINDOW_TOKENS as usize - 1];
    prompt_then_reply.resize(SEQUENCE_TOKENS - SLIDING_WINDOW_TOKENS as usize + 2, 1);
    let mixed = fresh_rows(&runtime, &model, &prompt_then_reply);
    assert_same_rows(&whole, &mixed, "a prompt chunk, then reply tokens");
}

#[test]
#[file_serial]
fn should_give_the_same_rows_however_a_looped_pack_is_fed() {
    if skip_without_mlx_gpu("should_give_the_same_rows_however_a_looped_pack_is_fed") {
        return;
    }
    assert_feeding_does_not_matter(&looped_shape(), "looped");
}

#[test]
#[file_serial]
fn should_give_the_same_rows_however_a_pack_without_a_loop_is_fed() {
    if skip_without_mlx_gpu("should_give_the_same_rows_however_a_pack_without_a_loop_is_fed") {
        return;
    }
    assert_feeding_does_not_matter(&unlooped_shape(), "unlooped");
}

#[test]
#[file_serial]
fn should_give_the_same_rows_when_the_core_is_every_layer_and_runs_three_times() {
    if skip_without_mlx_gpu(
        "should_give_the_same_rows_when_the_core_is_every_layer_and_runs_three_times",
    ) {
        return;
    }
    let shape = SyntheticShape {
        layer_count: 3,
        core: Some((0, 3, 3)),
        sliding_layers: vec![0, 1],
        layers_per_residual_block: 1,
    };
    assert_feeding_does_not_matter(&shape, "core-only");
}

#[test]
#[file_serial]
fn should_depend_on_what_came_before() {
    if skip_without_mlx_gpu("should_depend_on_what_came_before") {
        return;
    }
    // Guards the tests above against passing for a model that ignores its
    // memory: the same last tokens after a different start give other rows.
    let runtime = initialize_test_runtime();
    let model = loaded(&runtime, &looped_shape(), "history");
    let token_ids = sequence_token_ids();
    let mut other_start = token_ids.clone();
    other_start[0] = (other_start[0] + 1) % 90;
    let mut memory = model.empty_request_memory(8).expect("memory builds");
    let rows = output_rows(
        &runtime,
        &model,
        &mut memory,
        &token_ids,
        &[SEQUENCE_TOKENS],
    );
    let mut other_memory = model.empty_request_memory(8).expect("memory builds");
    let other_rows = output_rows(
        &runtime,
        &model,
        &mut other_memory,
        &other_start,
        &[SEQUENCE_TOKENS],
    );
    // The row after the changed token reads it through attention and the
    // short convolutions, and moves by far more than rounding allows.
    let next_row = HIDDEN_SIZE as usize..2 * HIDDEN_SIZE as usize;
    let (largest_gap, mean_gap) = channel_gaps(&rows[next_row.clone()], &other_rows[next_row]);
    assert!(
        largest_gap > LARGEST_CHANNEL_GAP && mean_gap > MEAN_CHANNEL_GAP,
        "largest gap {largest_gap}, mean gap {mean_gap}"
    );
}

#[test]
#[file_serial]
fn should_continue_from_a_snapshot_as_from_the_memory_it_copied() {
    if skip_without_mlx_gpu("should_continue_from_a_snapshot_as_from_the_memory_it_copied") {
        return;
    }
    let runtime = initialize_test_runtime();
    let model = loaded(&runtime, &looped_shape(), "snapshot");
    let token_ids = sequence_token_ids();
    let (prefix, suffix) = token_ids.split_at(12);
    let mut request_memory = model.empty_request_memory(8).expect("memory builds");
    output_rows(
        &runtime,
        &model,
        &mut request_memory,
        prefix,
        &[prefix.len()],
    );
    let mut snapshot = request_memory.snapshot().expect("the memory copies");
    let continued = output_rows(
        &runtime,
        &model,
        &mut request_memory,
        suffix,
        &[suffix.len()],
    );
    let restored_memory = snapshot
        .as_any_mut()
        .downcast_mut::<Inkling2RequestMemory>()
        .expect("the snapshot is this family's");
    let from_snapshot = output_rows(&runtime, &model, restored_memory, suffix, &[1; 9]);
    assert_same_rows(&continued, &from_snapshot, "from a snapshot");
}

#[test]
#[file_serial]
fn should_refuse_a_chunk_of_the_wrong_width_and_a_pack_missing_a_tensor() {
    let runtime = initialize_test_runtime();
    let model = loaded(&runtime, &looped_shape(), "refusals");
    let narrow_rows = runtime
        .array_from_f32(&[0.0; 2 * 8], &[1, 2, 8])
        .expect("rows build");
    let mut request_memory = model.empty_request_memory(8).expect("memory builds");
    let refused = model.forward_chunk(
        &runtime,
        &narrow_rows,
        &mut request_memory,
        GraphEvaluation::Deferred,
        &mut PerformanceAttribution::disabled(),
    );
    assert!(refused.is_err());

    let pack_directory = write_synthetic_pack(&runtime, &looped_shape(), "missing-tensor");
    let index_path = pack_directory.join("model.safetensors.index.json");
    let mut index: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&index_path).expect("the index reads"))
            .expect("the index is JSON");
    index["weight_map"]
        .as_object_mut()
        .expect("a weight map")
        .remove("model.language_model.layers.3.q_message_gate.down_proj.weight");
    std::fs::write(&index_path, index.to_string()).expect("the index is rewritten");
    let failure = LanguageModel::load(&runtime, &pack_directory).err();
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    let failure = failure.expect("a core layer without its message gate is refused");
    assert!(failure.to_string().contains("q_message_gate"), "{failure}");
}

/// The token the synthetic picture's rows stand in for, and where its run
/// sits in the sequence: positions 6 to 12, so a chunk boundary at 9 cuts
/// the picture in two.
const SYNTHETIC_IMAGE_TOKEN: u32 = 3;
const PICTURE_RUN: std::ops::Range<usize> = 6..13;

fn sequence_with_a_picture() -> Vec<i32> {
    let mut token_ids = sequence_token_ids();
    for token_position in PICTURE_RUN {
        token_ids[token_position] = SYNTHETIC_IMAGE_TOKEN as i32;
    }
    token_ids
}

/// One row per image token, each channel a small value the seed shifts.
fn synthetic_picture_rows(runtime: &MlxRuntime, seed: f32) -> MlxArray {
    let row_count = PICTURE_RUN.len();
    let mut values = Vec::with_capacity(row_count * HIDDEN_SIZE as usize);
    for value_index in 0..row_count * HIDDEN_SIZE as usize {
        values.push(((value_index as f32 * 0.37 + seed).sin()) * 0.5);
    }
    let rows = runtime
        .array_from_f32(&values, &[row_count as i32, HIDDEN_SIZE])
        .expect("rows upload");
    runtime
        .astype(&rows, mlx_bridge::MlxDtype::BFloat16)
        .expect("rows narrow")
}

/// Feeds the sequence in pieces with the picture's rows put in place of its
/// image tokens, as serving does, and returns every output row.
fn rows_with_a_picture(
    runtime: &MlxRuntime,
    model: &LanguageModel,
    picture_rows: &MlxArray,
    piece_sizes: &[usize],
) -> Vec<f32> {
    let token_ids = sequence_with_a_picture();
    let mut request_memory = model.empty_request_memory(8).expect("memory builds");
    let mut used_row_count = 0_usize;
    let mut rows = Vec::new();
    let mut first_token = 0;
    for piece_size in piece_sizes {
        let piece = &token_ids[first_token..first_token + piece_size];
        first_token += piece_size;
        let unsigned_piece: Vec<u32> = piece.iter().map(|token_id| *token_id as u32).collect();
        let embeddings = model.embed_tokens(runtime, piece).expect("tokens embed");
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
        .expect("the picture rows go in");
        let piece_rows = model
            .forward_chunk(
                runtime,
                &embeddings,
                &mut request_memory,
                GraphEvaluation::AfterEachLayer,
                &mut PerformanceAttribution::disabled(),
            )
            .expect("the forward runs");
        let mut arrays_to_evaluate: Vec<&MlxArray> = vec![&piece_rows];
        request_memory.append_evaluation_arrays(&mut arrays_to_evaluate);
        runtime
            .evaluate_arrays(&arrays_to_evaluate)
            .expect("evaluates");
        let wide_rows = runtime
            .astype(&piece_rows, mlx_bridge::MlxDtype::Float32)
            .expect("rows widen");
        rows.extend(wide_rows.to_vec_f32().expect("rows are readable"));
    }
    assert_eq!(
        used_row_count,
        PICTURE_RUN.len(),
        "every picture row is used once"
    );
    rows
}

#[test]
#[file_serial]
fn should_give_the_same_rows_when_a_pictures_rows_straddle_prompt_chunks() {
    if skip_without_mlx_gpu("should_give_the_same_rows_when_a_pictures_rows_straddle_prompt_chunks")
    {
        return;
    }
    let runtime = initialize_test_runtime();
    let model = loaded(&runtime, &looped_shape(), "picture-straddle");
    let picture_rows = synthetic_picture_rows(&runtime, 0.0);
    let whole = rows_with_a_picture(&runtime, &model, &picture_rows, &[SEQUENCE_TOKENS]);
    let cut_through_the_picture =
        rows_with_a_picture(&runtime, &model, &picture_rows, &[9, SEQUENCE_TOKENS - 9]);
    assert_same_rows(
        &whole,
        &cut_through_the_picture,
        "a chunk boundary inside the picture",
    );
}

#[test]
#[file_serial]
fn should_give_other_rows_for_another_picture() {
    if skip_without_mlx_gpu("should_give_other_rows_for_another_picture") {
        return;
    }
    let runtime = initialize_test_runtime();
    let model = loaded(&runtime, &looped_shape(), "picture-differs");
    let first = rows_with_a_picture(
        &runtime,
        &model,
        &synthetic_picture_rows(&runtime, 0.0),
        &[SEQUENCE_TOKENS],
    );
    let second = rows_with_a_picture(
        &runtime,
        &model,
        &synthetic_picture_rows(&runtime, 1.0),
        &[SEQUENCE_TOKENS],
    );
    let (largest_gap, _) = channel_gaps(&first, &second);
    assert!(
        largest_gap > LARGEST_CHANNEL_GAP,
        "another picture must change the rows; largest gap {largest_gap}"
    );
    // Before the picture the two prompts are the same tokens.
    let rows_before_the_picture = PICTURE_RUN.start * HIDDEN_SIZE as usize;
    assert_eq!(
        first[..rows_before_the_picture],
        second[..rows_before_the_picture]
    );
}

/// Reads the sequence's first tokens in `prefix_pieces`, writes the memory
/// out in blocks of `block_tokens` and a boundary, restores it into an
/// empty memory, then reads the rest of the sequence a token at a time
/// into both. The restored memory must answer exactly as the original.
fn assert_a_restored_memory_continues_as_the_original(
    shape: &SyntheticShape,
    folder_name: &str,
    prefix_pieces: &[usize],
    block_tokens: usize,
) {
    let runtime = initialize_test_runtime();
    let model = loaded(&runtime, shape, folder_name);
    let token_ids = sequence_token_ids();
    let prefix_tokens: usize = prefix_pieces.iter().sum();
    let mut original = model.empty_request_memory(8).expect("memory builds");
    output_rows(
        &runtime,
        &model,
        &mut original,
        &token_ids[..prefix_tokens],
        prefix_pieces,
    );
    let mut sequence_blocks = Vec::new();
    for block_start in (0..prefix_tokens).step_by(block_tokens) {
        let block_end = (block_start + block_tokens).min(prefix_tokens);
        sequence_blocks.push(
            original
                .sequence_tensors(&runtime, block_start as i32..block_end as i32)
                .expect("a block is written out"),
        );
    }
    let boundary = original
        .boundary_tensors(&runtime)
        .expect("the boundary is written out");
    let mut restored = model.empty_request_memory(8).expect("memory builds");
    restored
        .restore(&runtime, &sequence_blocks, prefix_tokens as i32, &boundary)
        .expect("the memory is restored");
    let rest = &token_ids[prefix_tokens..];
    let one_at_a_time = vec![1; rest.len()];
    let original_rows = output_rows(&runtime, &model, &mut original, rest, &one_at_a_time);
    let restored_rows = output_rows(&runtime, &model, &mut restored, rest, &one_at_a_time);
    assert_eq!(
        original_rows, restored_rows,
        "{folder_name}: the restored memory must continue exactly as the original"
    );
}

#[test]
#[file_serial]
fn should_continue_exactly_after_a_restore_past_a_rolled_window() {
    if skip_without_mlx_gpu("should_continue_exactly_after_a_restore_past_a_rolled_window") {
        return;
    }
    // Sixteen tokens fill and roll the eight-token window; two blocks.
    assert_a_restored_memory_continues_as_the_original(
        &looped_shape(),
        "restore-rolled",
        &[5, 11],
        8,
    );
}

#[test]
#[file_serial]
fn should_continue_exactly_after_a_restore_inside_an_unfilled_window() {
    if skip_without_mlx_gpu("should_continue_exactly_after_a_restore_inside_an_unfilled_window") {
        return;
    }
    assert_a_restored_memory_continues_as_the_original(
        &looped_shape(),
        "restore-unfilled",
        &[4],
        4,
    );
}

#[test]
#[file_serial]
fn should_continue_exactly_after_a_restore_of_a_window_in_ring_order() {
    if skip_without_mlx_gpu("should_continue_exactly_after_a_restore_of_a_window_in_ring_order") {
        return;
    }
    // Reply tokens after a chunk leave the window in ring order, its next
    // write slot inside it.
    assert_a_restored_memory_continues_as_the_original(
        &looped_shape(),
        "restore-ring",
        &[9, 1, 1, 1],
        4,
    );
}

#[test]
#[file_serial]
fn should_continue_exactly_after_a_restore_of_a_pack_without_a_loop() {
    if skip_without_mlx_gpu("should_continue_exactly_after_a_restore_of_a_pack_without_a_loop") {
        return;
    }
    let shape = SyntheticShape {
        layer_count: 3,
        core: None,
        sliding_layers: vec![1],
        layers_per_residual_block: 3,
    };
    assert_a_restored_memory_continues_as_the_original(&shape, "restore-unlooped", &[12], 8);
}

#[test]
#[file_serial]
fn should_refuse_to_restore_from_a_boundary_of_another_token() {
    if skip_without_mlx_gpu("should_refuse_to_restore_from_a_boundary_of_another_token") {
        return;
    }
    let runtime = initialize_test_runtime();
    let model = loaded(&runtime, &looped_shape(), "restore-mismatch");
    let token_ids = sequence_token_ids();
    let mut original = model.empty_request_memory(8).expect("memory builds");
    output_rows(&runtime, &model, &mut original, &token_ids[..12], &[12]);
    let blocks = vec![original.sequence_tensors(&runtime, 0..12).expect("written")];
    let boundary = original.boundary_tensors(&runtime).expect("written");
    let mut restored = model.empty_request_memory(8).expect("memory builds");
    // The blocks hold twelve tokens; a restore that claims eleven is refused.
    assert!(restored.restore(&runtime, &blocks, 11, &boundary).is_err());
    assert!(original.sequence_tensors(&runtime, 8..13).is_err());
}

#[test]
#[file_serial]
fn should_refuse_a_boundary_put_back_before_its_blocks() {
    if skip_without_mlx_gpu("should_refuse_a_boundary_put_back_before_its_blocks") {
        return;
    }
    let runtime = initialize_test_runtime();
    let model = loaded(&runtime, &looped_shape(), "restore-order");
    let token_ids = sequence_token_ids();
    let mut original = model.empty_request_memory(8).expect("memory builds");
    output_rows(&runtime, &model, &mut original, &token_ids[..8], &[8]);
    let boundary = original.boundary_tensors(&runtime).expect("written");
    let mut restored = model.empty_request_memory(8).expect("memory builds");
    assert!(restored.absorb_boundary(&runtime, &boundary).is_err());
}
