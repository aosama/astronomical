//! GPU exactness contracts for the fused DFlash2 bilinear lattice kernels
//! (dense bf16/fp16/f32 and 8-bit group-64 affine quantized codebooks).

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{
    BILINEAR_LATTICE_Q8_BITS, BILINEAR_LATTICE_Q8_GROUP_SIZE, BilinearLatticeDenseInputs,
    BilinearLatticeQ8Codebook, BilinearLatticeQ8Inputs, DFlashBilinearLatticeKernels,
    dflash_bilinear_lattice_dense, dflash_bilinear_lattice_q8,
};

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(1024 * 1024 * 1024, 256 * 1024 * 1024)
            .expect("bilinear lattice test memory limits are valid"),
    )
    .expect("direct MLX runtime initializes")
}

fn bilinear_dot_product(
    predecessor_row: &[f32],
    projected_row: &[f32],
    successor_row: &[f32],
    rank: usize,
) -> f32 {
    let mut sum = 0.0_f32;
    for dimension in 0..rank {
        sum += (predecessor_row[dimension] * projected_row[dimension]) * successor_row[dimension];
    }
    sum
}

fn host_bilinear_reference(
    projected: &[f32],
    predecessor: &[f32],
    successor: &[f32],
    candidate_ids: &[u32],
    anchor_token_id: u32,
    shape: [usize; 3],
) -> (Vec<f32>, Vec<f32>) {
    let [slot_count, candidate_count, rank] = shape;
    let anchor_row =
        &predecessor[anchor_token_id as usize * rank..(anchor_token_id as usize + 1) * rank];
    let mut anchor_edges = Vec::with_capacity(candidate_count);
    for child in 0..candidate_count {
        let successor_row = &successor[candidate_ids[child] as usize * rank..];
        anchor_edges.push(bilinear_dot_product(
            anchor_row,
            &projected[..rank],
            successor_row,
            rank,
        ));
    }
    let mut slot_edges =
        Vec::with_capacity(slot_count.saturating_sub(1) * candidate_count * candidate_count);
    for slot in 1..slot_count {
        let projected_row = &projected[slot * rank..(slot + 1) * rank];
        for parent in 0..candidate_count {
            let parent_id = candidate_ids[(slot - 1) * candidate_count + parent] as usize;
            let predecessor_row = &predecessor[parent_id * rank..(parent_id + 1) * rank];
            for child in 0..candidate_count {
                let child_id = candidate_ids[slot * candidate_count + child] as usize;
                let successor_row = &successor[child_id * rank..(child_id + 1) * rank];
                slot_edges.push(bilinear_dot_product(
                    predecessor_row,
                    projected_row,
                    successor_row,
                    rank,
                ));
            }
        }
    }
    (anchor_edges, slot_edges)
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let max_diff = actual
        .iter()
        .zip(expected.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= tolerance,
        "{label}: max_diff={max_diff} exceeds tolerance={tolerance}"
    );
}

fn widen_to_vec_f32(runtime: &MlxRuntime, tensor: &MlxArray) -> Vec<f32> {
    runtime
        .astype(tensor, MlxDtype::Float32)
        .expect("widen")
        .to_vec_f32()
        .expect("read")
}

fn dequantize_in_f32(
    runtime: &MlxRuntime,
    packed: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
) -> Vec<f32> {
    let scales_f32 = runtime
        .astype(scales, MlxDtype::Float32)
        .expect("scales f32");
    let biases_f32 = runtime
        .astype(biases, MlxDtype::Float32)
        .expect("biases f32");
    runtime
        .dequantize_affine(
            packed,
            &scales_f32,
            &biases_f32,
            BILINEAR_LATTICE_Q8_GROUP_SIZE,
            BILINEAR_LATTICE_Q8_BITS,
        )
        .expect("dequantize in f32")
        .to_vec_f32()
        .expect("read")
}

struct BilinearTestFixture {
    projected: MlxArray,
    predecessor_codebook: MlxArray,
    successor_codebook: MlxArray,
    candidate_ids: MlxArray,
    anchor_array: MlxArray,
    projected_f32: Vec<f32>,
    candidate_vec: Vec<u32>,
    anchor_id: u32,
    shape: [i32; 3],
}

fn build_bilinear_fixture(
    runtime: &MlxRuntime,
    shape: [i32; 3],
    dtype: MlxDtype,
) -> BilinearTestFixture {
    let [slot_count, candidate_count, rank] = shape;
    let vocabulary_size = 512_i32;
    let key = runtime.random_key(42).expect("key builds");
    let projected = runtime
        .random_normal(&[slot_count, rank], dtype, 0.0, 1.0, &key)
        .expect("projected");
    let predecessor_codebook = runtime
        .random_normal(&[vocabulary_size, rank], dtype, 0.0, 0.5, &key)
        .expect("predecessor");
    let successor_codebook = runtime
        .random_normal(&[vocabulary_size, rank], dtype, 0.0, 0.5, &key)
        .expect("successor");
    // Includes duplicate candidate IDs across slots to test repeated gathers.
    let candidate_vec: Vec<u32> = (0..(slot_count * candidate_count))
        .map(|index| ((index * 37 + 11) % 64) as u32)
        .collect();
    let candidate_ids = runtime
        .array_from_u32(&candidate_vec, &[slot_count, candidate_count])
        .expect("candidate_ids");
    let anchor_id = 7_u32;
    let anchor_array = runtime.array_from_u32(&[anchor_id], &[1]).expect("anchor");
    let projected_f32 = widen_to_vec_f32(runtime, &projected);
    BilinearTestFixture {
        projected,
        predecessor_codebook,
        successor_codebook,
        candidate_ids,
        anchor_array,
        projected_f32,
        candidate_vec,
        anchor_id,
        shape,
    }
}

fn verify_dense_bilinear(
    runtime: &MlxRuntime,
    kernels: &DFlashBilinearLatticeKernels,
    fixture: &BilinearTestFixture,
) {
    let dense_outputs = dflash_bilinear_lattice_dense(
        runtime,
        kernels,
        BilinearLatticeDenseInputs {
            projected: &fixture.projected,
            predecessor_codebook: &fixture.predecessor_codebook,
            successor_codebook: &fixture.successor_codebook,
            candidate_ids: &fixture.candidate_ids,
            anchor_token_id: &fixture.anchor_array,
        },
    )
    .expect("dense kernel runs");
    assert_eq!(
        dense_outputs.slot_edges.shape(),
        [fixture.shape[0] - 1, fixture.shape[1], fixture.shape[1]]
    );
    let usize_shape = fixture.shape.map(|dimension| dimension as usize);
    let (expected_anchor, expected_slot) = host_bilinear_reference(
        &fixture.projected_f32,
        &widen_to_vec_f32(runtime, &fixture.predecessor_codebook),
        &widen_to_vec_f32(runtime, &fixture.successor_codebook),
        &fixture.candidate_vec,
        fixture.anchor_id,
        usize_shape,
    );
    assert_close(
        &dense_outputs.anchor_edges.to_vec_f32().expect("read"),
        &expected_anchor,
        1e-4,
        "dense anchor",
    );
    assert_close(
        &dense_outputs.slot_edges.to_vec_f32().expect("read"),
        &expected_slot,
        1e-4,
        "dense slot",
    );
}

fn verify_q8_bilinear(
    runtime: &MlxRuntime,
    kernels: &DFlashBilinearLatticeKernels,
    fixture: &BilinearTestFixture,
) {
    let (predecessor_packed, predecessor_scales, predecessor_biases) = runtime
        .quantize_affine(
            &fixture.predecessor_codebook,
            BILINEAR_LATTICE_Q8_GROUP_SIZE,
            BILINEAR_LATTICE_Q8_BITS,
        )
        .expect("quantize predecessor");
    let (successor_packed, successor_scales, successor_biases) = runtime
        .quantize_affine(
            &fixture.successor_codebook,
            BILINEAR_LATTICE_Q8_GROUP_SIZE,
            BILINEAR_LATTICE_Q8_BITS,
        )
        .expect("quantize successor");
    let quantized_outputs = dflash_bilinear_lattice_q8(
        runtime,
        kernels,
        BilinearLatticeQ8Inputs {
            projected: &fixture.projected,
            predecessor: BilinearLatticeQ8Codebook {
                packed_weight: &predecessor_packed,
                scales: &predecessor_scales,
                biases: &predecessor_biases,
            },
            successor: BilinearLatticeQ8Codebook {
                packed_weight: &successor_packed,
                scales: &successor_scales,
                biases: &successor_biases,
            },
            candidate_ids: &fixture.candidate_ids,
            anchor_token_id: &fixture.anchor_array,
            rank: fixture.shape[2],
        },
    )
    .expect("q8 kernel runs");
    assert_eq!(
        quantized_outputs.slot_edges.shape(),
        [fixture.shape[0] - 1, fixture.shape[1], fixture.shape[1]]
    );
    let usize_shape = fixture.shape.map(|dimension| dimension as usize);
    let (expected_anchor, expected_slot) = host_bilinear_reference(
        &fixture.projected_f32,
        &dequantize_in_f32(
            runtime,
            &predecessor_packed,
            &predecessor_scales,
            &predecessor_biases,
        ),
        &dequantize_in_f32(
            runtime,
            &successor_packed,
            &successor_scales,
            &successor_biases,
        ),
        &fixture.candidate_vec,
        fixture.anchor_id,
        usize_shape,
    );
    assert_close(
        &quantized_outputs.anchor_edges.to_vec_f32().expect("read"),
        &expected_anchor,
        1e-4,
        "q8 anchor",
    );
    assert_close(
        &quantized_outputs.slot_edges.to_vec_f32().expect("read"),
        &expected_slot,
        1e-4,
        "q8 slot",
    );
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_host_bilinear_scores_for_dense_and_q8_codebooks() {
    let runtime = test_runtime();
    let kernels = DFlashBilinearLatticeKernels::declare().expect("kernels declare");
    for shape in [
        [15, 16, 256],
        [3, 16, 256],
        [1, 16, 64],
        [2, 1, 64],
        [2, 32, 64],
    ] {
        let fixture = build_bilinear_fixture(&runtime, shape, MlxDtype::BFloat16);
        verify_dense_bilinear(&runtime, &kernels, &fixture);
        verify_q8_bilinear(&runtime, &kernels, &fixture);
    }
    // Boundary dtypes (Float16, Float32) and non-multiple-of-32 dense rank (37).
    for dtype in [MlxDtype::Float16, MlxDtype::Float32] {
        let fixture = build_bilinear_fixture(&runtime, [3, 8, 64], dtype);
        verify_dense_bilinear(&runtime, &kernels, &fixture);
        verify_q8_bilinear(&runtime, &kernels, &fixture);
    }
    let odd_rank_fixture = build_bilinear_fixture(&runtime, [3, 8, 37], MlxDtype::BFloat16);
    verify_dense_bilinear(&runtime, &kernels, &odd_rank_fixture);
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_zero_out_of_bounds_token_ids_without_faulting() {
    let runtime = test_runtime();
    let kernels = DFlashBilinearLatticeKernels::declare().expect("kernels declare");
    let projected = runtime
        .ones(&[2, 64], MlxDtype::BFloat16)
        .expect("projected");
    let codebook = runtime
        .ones(&[16, 64], MlxDtype::BFloat16)
        .expect("codebook");
    let out_of_range_ids = runtime
        .array_from_u32(&[99, 1, 2, 100], &[2, 2])
        .expect("ids");
    let out_of_range_anchor = runtime.array_from_u32(&[50], &[1]).expect("anchor");
    let dense_outputs = dflash_bilinear_lattice_dense(
        &runtime,
        &kernels,
        BilinearLatticeDenseInputs {
            projected: &projected,
            predecessor_codebook: &codebook,
            successor_codebook: &codebook,
            candidate_ids: &out_of_range_ids,
            anchor_token_id: &out_of_range_anchor,
        },
    )
    .expect("dense runs safely");
    assert_eq!(
        dense_outputs.anchor_edges.to_vec_f32().expect("read"),
        vec![0.0, 0.0]
    );
    let (packed, scales, biases) = runtime
        .quantize_affine(
            &codebook,
            BILINEAR_LATTICE_Q8_GROUP_SIZE,
            BILINEAR_LATTICE_Q8_BITS,
        )
        .expect("quantize");
    let q8_outputs = dflash_bilinear_lattice_q8(
        &runtime,
        &kernels,
        BilinearLatticeQ8Inputs {
            projected: &projected,
            predecessor: BilinearLatticeQ8Codebook {
                packed_weight: &packed,
                scales: &scales,
                biases: &biases,
            },
            successor: BilinearLatticeQ8Codebook {
                packed_weight: &packed,
                scales: &scales,
                biases: &biases,
            },
            candidate_ids: &out_of_range_ids,
            anchor_token_id: &out_of_range_anchor,
            rank: 64,
        },
    )
    .expect("q8 runs safely");
    assert_eq!(
        q8_outputs.anchor_edges.to_vec_f32().expect("read"),
        vec![0.0, 0.0]
    );
}

#[test]
#[file_serial]
fn should_refuse_invalid_bilinear_lattice_shapes_and_dtypes() {
    let runtime = test_runtime();
    let kernels = DFlashBilinearLatticeKernels::declare().expect("kernels declare");
    let projected = runtime
        .zeros(&[3, 60], MlxDtype::BFloat16)
        .expect("projected");
    let codebook = runtime
        .zeros(&[16, 60], MlxDtype::BFloat16)
        .expect("codebook");
    let bad_candidates = runtime
        .zeros(&[3, 33], MlxDtype::UInt32)
        .expect("candidates");
    let anchor = runtime.zeros(&[1], MlxDtype::UInt32).expect("anchor");
    assert!(
        dflash_bilinear_lattice_dense(
            &runtime,
            &kernels,
            BilinearLatticeDenseInputs {
                projected: &projected,
                predecessor_codebook: &codebook,
                successor_codebook: &codebook,
                candidate_ids: &bad_candidates,
                anchor_token_id: &anchor,
            },
        )
        .is_err()
    );
    let int_projected = runtime
        .zeros(&[2, 64], MlxDtype::Int32)
        .expect("int projected");
    let valid_codebook = runtime
        .zeros(&[16, 64], MlxDtype::BFloat16)
        .expect("codebook");
    let ok_candidates = runtime
        .zeros(&[2, 4], MlxDtype::UInt32)
        .expect("candidates");
    assert!(
        dflash_bilinear_lattice_dense(
            &runtime,
            &kernels,
            BilinearLatticeDenseInputs {
                projected: &int_projected,
                predecessor_codebook: &valid_codebook,
                successor_codebook: &valid_codebook,
                candidate_ids: &ok_candidates,
                anchor_token_id: &anchor,
            },
        )
        .is_err()
    );
    let q_packed_a = runtime
        .zeros(&[16, 16], MlxDtype::UInt32)
        .expect("packed a");
    let q_scales_a = runtime
        .zeros(&[16, 1], MlxDtype::BFloat16)
        .expect("scales a");
    let q_packed_b = runtime
        .zeros(&[32, 16], MlxDtype::UInt32)
        .expect("packed b");
    let q_scales_b = runtime
        .zeros(&[32, 1], MlxDtype::BFloat16)
        .expect("scales b");
    let ok_projected = runtime
        .zeros(&[2, 64], MlxDtype::BFloat16)
        .expect("ok projected");
    // Mismatched predecessor/successor vocabulary size is rejected.
    assert!(
        dflash_bilinear_lattice_q8(
            &runtime,
            &kernels,
            BilinearLatticeQ8Inputs {
                projected: &ok_projected,
                predecessor: BilinearLatticeQ8Codebook {
                    packed_weight: &q_packed_a,
                    scales: &q_scales_a,
                    biases: &q_scales_a,
                },
                successor: BilinearLatticeQ8Codebook {
                    packed_weight: &q_packed_b,
                    scales: &q_scales_b,
                    biases: &q_scales_b,
                },
                candidate_ids: &ok_candidates,
                anchor_token_id: &anchor,
                rank: 64,
            },
        )
        .is_err()
    );
}
