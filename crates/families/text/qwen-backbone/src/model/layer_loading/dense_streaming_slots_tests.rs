//! Direct-MLX unit contracts for [`DenseStreamingSlotPool`]: bit-exact
//! tensor reads across reusable slabs, zero-copy view aliasing on reload,
//! zero cross-stream waits and CPU primitives, clean slot release, and error
//! handling for invalid layouts or truncated files.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;

use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;
use text_generation::execution_error::TextExecutionError;

use super::{DenseLayerSlabLayout, DenseStreamingSlotPool};
use crate::model::dense_layer_reads::DenseLayerTensorRange;

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("valid test memory limits"),
    )
    .expect("direct MLX runtime should initialize")
}

fn bf16_bytes(value: f32) -> [u8; 2] {
    let bytes = value.to_le_bytes();
    [bytes[2], bytes[3]]
}

struct FixtureLayerSpec {
    bf16_values: Vec<f32>,
    u32_values: Vec<u32>,
}

fn write_three_layer_shard(
    directory: &std::path::Path,
    specs: &[FixtureLayerSpec],
) -> (File, Vec<DenseLayerSlabLayout>) {
    let shard_path = directory.join("dense_layers.bin");
    let mut file = File::create(&shard_path).expect("fixture shard should create");
    let mut file_cursor = 0_u64;
    let mut layouts = Vec::with_capacity(specs.len());
    for (layer_index, spec) in specs.iter().enumerate() {
        let mut ranges = Vec::new();
        // Intentionally odd-sized BF16 tensor (3 elements = 6 bytes) to test
        // 16-byte alignment padding between tensors inside the slab.
        let bf16_start = file_cursor;
        let mut bf16_raw = Vec::with_capacity(spec.bf16_values.len() * 2);
        for &val in &spec.bf16_values {
            bf16_raw.extend_from_slice(&bf16_bytes(val));
        }
        file.write_all(&bf16_raw).expect("write bf16");
        file_cursor += bf16_raw.len() as u64;
        ranges.push(DenseLayerTensorRange {
            canonical_name: format!("layer.{layer_index}.norm"),
            stored_dtype: "BF16".to_owned(),
            shape: vec![spec.bf16_values.len()],
            file_start_offset: bf16_start,
            file_end_offset: file_cursor,
        });

        let u32_start = file_cursor;
        let mut u32_raw = Vec::with_capacity(spec.u32_values.len() * 4);
        for &word in &spec.u32_values {
            u32_raw.extend_from_slice(&word.to_le_bytes());
        }
        file.write_all(&u32_raw).expect("write u32");
        file_cursor += u32_raw.len() as u64;
        ranges.push(DenseLayerTensorRange {
            canonical_name: format!("layer.{layer_index}.packed"),
            stored_dtype: "U32".to_owned(),
            shape: vec![2, spec.u32_values.len() / 2],
            file_start_offset: u32_start,
            file_end_offset: file_cursor,
        });

        let by_shard = BTreeMap::from([(0, ranges)]);
        layouts
            .push(DenseLayerSlabLayout::from_layer_ranges(&by_shard).expect("layout should build"));
    }
    drop(file);
    let read_file = File::open(&shard_path).expect("fixture shard should open");
    (read_file, layouts)
}

#[test]
#[file_serial]
fn should_stream_layers_through_reusable_slabs_with_zero_cross_stream_waits() {
    let runtime = test_runtime();
    let tempdir = tempfile::tempdir().expect("tempdir");
    let specs = vec![
        FixtureLayerSpec {
            bf16_values: vec![1.0, -2.0, 3.5],
            u32_values: vec![10, 20, 30, 40],
        },
        FixtureLayerSpec {
            bf16_values: vec![4.0, 5.5, -6.0],
            u32_values: vec![110, 120, 130, 140],
        },
        FixtureLayerSpec {
            bf16_values: vec![-7.5, 8.0, 9.25],
            u32_values: vec![210, 220, 230, 240],
        },
    ];
    let (shard_file, layouts) = write_three_layer_shard(tempdir.path(), &specs);
    // 6-byte BF16 rounds up to 16-byte offset before the 16-byte U32 tensor.
    assert_eq!(layouts[0].tensors[0].slab_byte_offset, 0);
    assert_eq!(layouts[0].tensors[1].slab_byte_offset, 16);
    assert_eq!(layouts[0].aligned_byte_count, 32);

    let shard_files = vec![Some(shard_file)];
    let mut pool = DenseStreamingSlotPool::new(layouts);
    assert_eq!(pool.held_slot_bytes(), 0, "slabs must allocate lazily");

    let counts_before = graph_host_step::evaluation_counts();
    // Stream 2 full passes of 3 layers through 2 reusable slots (so every
    // `(slot, layer)` pair is created, overwritten, and later reloaded).
    for _pass in 0..2 {
        for (layer_index, spec) in specs.iter().enumerate() {
            let (slot_index, tensors) = pool
                .load_layer_into_next_slot(&runtime, &shard_files, layer_index, 2)
                .expect("layer should load into reusable slab");
            let norm = tensors
                .get(&format!("layer.{layer_index}.norm"))
                .expect("norm tensor");
            let packed = tensors
                .get(&format!("layer.{layer_index}.packed"))
                .expect("packed tensor");
            let norm_f32 = runtime.astype(norm, MlxDtype::Float32).expect("widen norm");
            runtime
                .async_eval_arrays(&[&norm_f32, packed])
                .expect("async submit");
            pool.append_slot_in_flight_roots(slot_index, &[&norm_f32, packed])
                .expect("record roots");
            assert_eq!(
                norm_f32.to_vec_f32().expect("norm values"),
                spec.bf16_values
            );
            assert_eq!(packed.to_vec_u32().expect("packed words"), spec.u32_values);
        }
    }
    let counts_after = graph_host_step::evaluation_counts();
    assert_eq!(
        counts_after
            .cross_stream_waits
            .saturating_sub(counts_before.cross_stream_waits),
        0,
        "pre-mapped slab streaming must incur zero GPU-CPU cross-stream waits"
    );
    // On CPU-only MLX backends (Linux CPU nightly), regular graph ops such as
    // `astype`, `slice`, and `view` execute on the CPU stream by definition.
    // On GPU backends (Metal / CUDA), zero CPU primitives proves no MLX
    // SafeTensors CPU `Load` primitive was scheduled.
    if !runtime_integration::mlx_computes_on_cpu().expect("MLX backend query should succeed") {
        assert_eq!(
            counts_after
                .cpu_primitives
                .saturating_sub(counts_before.cpu_primitives),
            0,
            "pre-mapped slab streaming must run zero MLX CPU primitives"
        );
    }
    assert_eq!(pool.held_slot_bytes(), 64, "two 32-byte slabs held");

    pool.release_all_slots(&runtime);
    assert_eq!(pool.held_slot_bytes(), 0, "release must free all slabs");
}

#[test]
#[file_serial]
fn should_reject_invalid_dtype_out_of_range_layer_and_truncated_shard() {
    let bad_ranges = BTreeMap::from([(
        0,
        vec![DenseLayerTensorRange {
            canonical_name: "layer.0.bad".to_owned(),
            stored_dtype: "F64".to_owned(),
            shape: vec![2],
            file_start_offset: 0,
            file_end_offset: 16,
        }],
    )]);
    assert!(matches!(
        DenseLayerSlabLayout::from_layer_ranges(&bad_ranges),
        Err(TextExecutionError::InvalidTensor { .. })
    ));

    let runtime = test_runtime();
    let tempdir = tempfile::tempdir().expect("tempdir");
    let empty_shard_path = tempdir.path().join("truncated.bin");
    File::create(&empty_shard_path).expect("empty shard");
    let truncated_file = File::open(&empty_shard_path).expect("open empty shard");
    let valid_layout = DenseLayerSlabLayout::from_layer_ranges(&BTreeMap::from([(
        0,
        vec![DenseLayerTensorRange {
            canonical_name: "layer.0.w".to_owned(),
            stored_dtype: "U32".to_owned(),
            shape: vec![4],
            file_start_offset: 0,
            file_end_offset: 16,
        }],
    )]))
    .expect("valid layout");
    let mut pool = DenseStreamingSlotPool::new(vec![valid_layout]);

    let missing_layer_error = pool
        .load_layer_into_next_slot(&runtime, &[Some(truncated_file.try_clone().unwrap())], 1, 1)
        .expect_err("out-of-range layer index must fail");
    assert!(matches!(
        missing_layer_error,
        TextExecutionError::MissingDecoderLayerWeights { layer_index: 1 }
    ));

    let truncated_error = pool
        .load_layer_into_next_slot(&runtime, &[Some(truncated_file)], 0, 1)
        .expect_err("truncated shard read must fail");
    assert!(matches!(
        truncated_error,
        TextExecutionError::WeightSourceDescriptor { .. }
    ));
}

#[cfg(unix)]
#[test]
#[file_serial]
fn should_match_bit_for_bit_between_warm_mapped_copy_and_cold_preadv_fallback() {
    let runtime = test_runtime();
    let tempdir = tempfile::tempdir().expect("tempdir");
    let specs = vec![
        FixtureLayerSpec {
            bf16_values: vec![-3.25, 0.5, 11.0],
            u32_values: vec![1_001, 2_002, 3_003, 4_004],
        },
        FixtureLayerSpec {
            bf16_values: vec![7.5, -8.25, 0.125],
            u32_values: vec![5_005, 6_006, 7_007, 8_008],
        },
    ];
    let (shard_file, layouts) = write_three_layer_shard(tempdir.path(), &specs);
    let empty_layout = DenseLayerSlabLayout {
        tensors: Vec::new(),
        aligned_byte_count: 0,
    };
    assert!(
        !super::layer_is_resident_in_macos_file_cache(&[], &empty_layout),
        "empty layout must not report resident in macos_file_cache"
    );
    assert!(
        !super::layer_is_resident_in_macos_file_cache(&[None], &layouts[0]),
        "missing shard mapping must fall back to preadv"
    );

    let shard_files = vec![Some(shard_file)];
    let mut mapped_pool = DenseStreamingSlotPool::new(layouts.clone());
    // Boundary: desired_slot_count = 0 clamps to 1 reusable slab.
    let (_, mapped_tensors) = mapped_pool
        .load_layer_into_next_slot(&runtime, &shard_files, 1, 0)
        .expect("warm mapped copy should load");
    assert_eq!(
        mapped_pool.held_slot_bytes(),
        layouts[1].aligned_byte_count as u64
    );

    let reader = expert_record_reader::ExpertRecordReader::new(2).expect("reader starts");
    let mut preadv_slab = vec![0_u8; layouts[1].aligned_byte_count];
    let counts_before_preadv = graph_host_step::evaluation_counts();
    super::read_layout_into_slab_unix(
        &reader,
        &shard_files,
        &[None],
        &layouts[1],
        &mut preadv_slab,
    )
    .expect("cold preadv fallback should succeed");
    let preadv_counts = graph_host_step::evaluation_counts().since(counts_before_preadv);
    assert_eq!(preadv_counts.cross_stream_waits, 0);
    assert_eq!(preadv_counts.cpu_primitives, 0);

    let mut mapped_slab = vec![0_u8; layouts[1].aligned_byte_count];
    let mapped_shard =
        expert_record_reader::MappedReadOnlyFile::map(shard_files[0].as_ref().expect("shard file"))
            .expect("shard maps")
            .expect("non-empty shard mapping");
    super::copy_layout_from_mapped_shards_unix(
        &reader,
        &[Some(mapped_shard)],
        &layouts[1],
        &mut mapped_slab,
    )
    .expect("warm mapped copy should succeed");
    assert_eq!(
        mapped_slab, preadv_slab,
        "warm mapped parallel copy and cold preadv fallback must write identical slab bytes"
    );
    assert_eq!(
        mapped_tensors
            .get("layer.1.packed")
            .expect("packed tensor")
            .to_vec_u32()
            .expect("packed words"),
        specs[1].u32_values
    );
}
