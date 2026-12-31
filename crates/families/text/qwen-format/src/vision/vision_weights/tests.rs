use std::collections::HashMap;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use crate::quantizations::mlx_quantization::ModuleQuantizationProfile;

use super::Qwen3_5VisionWeights;
use crate::vision::vision_tensor_source::Qwen3_5VisionTensorSource;

pub fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the vision linear test memory limits should be valid"),
    )
    .expect("the direct MLX runtime should initialize")
}

const RELEASED_TENSOR_NAME: &str = "vision_tower.blocks.0.attn.proj.bias";
/// The stored spelling of the same tensor in a unified-naming shard, where the
/// tower is embedded beside the language weights.
const EMBEDDED_STORED_TENSOR_NAME: &str = "model.visual.blocks.0.attn.proj.bias";
const LANGUAGE_TENSOR_NAME: &str = "language_model.model.norm.weight";
/// Eight mebibytes of BF16: large enough that the memory drop on release
/// cannot be confused with allocator bookkeeping noise.
const RELEASED_TENSOR_ELEMENT_COUNT: usize = 4 * 1024 * 1024;
const RELEASED_TENSOR_PAYLOAD_BYTES: usize = RELEASED_TENSOR_ELEMENT_COUNT * 2;
const LANGUAGE_TENSOR_ELEMENT_COUNT: usize = 4096;
const BF16_ONE: [u8; 2] = [0x80, 0x3F];

/// Writes a SafeTensors file of BF16 ones, one tensor per `(name, element
/// count)` pair, laid out in the given order.
fn write_bf16_shard(shard_path: &std::path::Path, stored_tensors: &[(&str, usize)]) {
    use std::io::Write;
    let mut header = serde_json::Map::new();
    let mut payload_byte_count = 0_usize;
    for (stored_tensor_name, element_count) in stored_tensors {
        let tensor_start = payload_byte_count;
        payload_byte_count += element_count * 2;
        header.insert(
            (*stored_tensor_name).to_owned(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": [element_count],
                "data_offsets": [tensor_start, payload_byte_count],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header).expect("the header should serialize");
    let mut shard_file = std::fs::File::create(shard_path).expect("the shard should be created");
    shard_file
        .write_all(&(header_bytes.len() as u64).to_le_bytes())
        .and_then(|()| shard_file.write_all(&header_bytes))
        .and_then(|()| shard_file.write_all(&BF16_ONE.repeat(payload_byte_count / 2)))
        .expect("the shard should be written");
}

fn released_tensor_profiles() -> Vec<crate::TensorProfile> {
    vec![crate::TensorProfile {
        name: RELEASED_TENSOR_NAME.to_owned(),
        dtype: crate::TensorDtype::BFloat16,
        shape: vec![RELEASED_TENSOR_ELEMENT_COUNT],
        equivalent_published_shapes: Vec::new(),
    }]
}

/// Binds lazy vision weights through the production source and binder.
pub fn vision_weights_over(
    runtime: &MlxRuntime,
    tensor_source: Qwen3_5VisionTensorSource,
) -> Result<Qwen3_5VisionWeights, super::TextExecutionError> {
    let tensor_profiles = released_tensor_profiles();
    let (bound_tensors, total_payload_bytes) =
        super::bind_vision_tensors(runtime, &tensor_profiles, &tensor_source)?;
    Ok(Qwen3_5VisionWeights {
        bound_tensors,
        quantization_profiles: HashMap::new(),
        tensor_profiles,
        tensor_source,
        total_payload_bytes,
    })
}

/// A sidecar-style source: one file holding the tower under its canonical name.
pub fn sidecar_source(shard_path: &std::path::Path) -> Qwen3_5VisionTensorSource {
    Qwen3_5VisionTensorSource::new(
        vec![std::fs::File::open(shard_path).expect("the shard should open")],
        HashMap::from([(
            RELEASED_TENSOR_NAME.to_owned(),
            super::VisionTensorLocation {
                source_file_position: 0,
                stored_tensor_name: RELEASED_TENSOR_NAME.to_owned(),
            },
        )]),
    )
}

/// Writes the one-tensor sidecar file the release tests read.
pub fn write_released_tensor_sidecar(shard_path: &std::path::Path, element_count: usize) {
    write_bf16_shard(shard_path, &[(RELEASED_TENSOR_NAME, element_count)]);
}

/// MLX memory the process holds after returning reclaimable buffers, so a
/// release that only moved bytes into the `mlx_buffer_cache` does not count.
fn held_memory_bytes(runtime: &MlxRuntime) -> usize {
    runtime
        .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
        .expect("the mlx_buffer_cache should clear");
    let memory_snapshot = runtime
        .memory_snapshot()
        .expect("the MLX memory snapshot should be readable");
    memory_snapshot.active_memory_bytes() + memory_snapshot.mlx_buffer_cache_bytes()
}

fn evaluate_released_tensor(runtime: &MlxRuntime, vision_weights: &Qwen3_5VisionWeights) {
    runtime
        .evaluate_arrays(&[vision_weights
            .tensor(RELEASED_TENSOR_NAME)
            .expect("the vision tensor should be bound")])
        .expect("the vision tensor should evaluate");
}

fn bound_tensor_sum(runtime: &MlxRuntime, vision_weights: &Qwen3_5VisionWeights) -> f32 {
    let bound_tensor = vision_weights
        .tensor(RELEASED_TENSOR_NAME)
        .expect("the vision tensor should be bound");
    let float32_tensor = runtime
        .astype(bound_tensor, MlxDtype::Float32)
        .expect("the bound tensor should widen");
    runtime
        .sum(&float32_tensor, false)
        .expect("the bound tensor should sum")
        .to_vec_f32()
        .expect("the sum should be readable")[0]
}

/// Evaluates, releases, and returns the held bytes before and after.
fn held_bytes_around_one_release(
    runtime: &MlxRuntime,
    vision_weights: &mut Qwen3_5VisionWeights,
) -> (usize, usize) {
    evaluate_released_tensor(runtime, vision_weights);
    let held_bytes_while_resident = held_memory_bytes(runtime);
    vision_weights
        .rebind_lazily(runtime)
        .expect("the vision weights should rebind");
    (held_bytes_while_resident, held_memory_bytes(runtime))
}

fn assert_quantized_vision_linear_preserves_native_bias(runtime: &MlxRuntime) {
    let linear_module_name = "vision_tower.blocks.0.attn.proj";
    let bfloat16_from_f32 = |elements: &[f32], shape: &[i32]| {
        runtime
            .array_from_f32(elements, shape)
            .and_then(|float32_array| runtime.astype(&float32_array, MlxDtype::BFloat16))
            .expect("test float32 array should convert to bfloat16")
    };
    let bound_tensors = HashMap::from([
        (
            format!("{linear_module_name}.weight"),
            MlxArray::from_u32(&[0; 32], &[2, 16]).expect("packed output rows should upload"),
        ),
        (
            format!("{linear_module_name}.scales"),
            bfloat16_from_f32(&[1.0, 1.0], &[2, 1]),
        ),
        (
            format!("{linear_module_name}.biases"),
            bfloat16_from_f32(&[0.0, 0.0], &[2, 1]),
        ),
        (
            format!("{linear_module_name}.bias"),
            bfloat16_from_f32(&[2.0, 3.0], &[2]),
        ),
    ]);
    let vision_weights = Qwen3_5VisionWeights {
        bound_tensors,
        quantization_profiles: HashMap::from([(
            linear_module_name.to_owned(),
            ModuleQuantizationProfile::affine(8, 64),
        )]),
        tensor_profiles: Vec::new(),
        tensor_source: Qwen3_5VisionTensorSource::without_files(),
        total_payload_bytes: 0,
    };
    let input_states = runtime
        .array_from_f32(&vec![1.0; 64], &[1, 64])
        .expect("one vision input row should have 64 channels");
    let linear_output = vision_weights
        .linear(runtime, &input_states, linear_module_name)
        .expect("the vision affine projection should execute");
    let projected_elements = runtime
        .astype(&linear_output, MlxDtype::Float32)
        .expect("the output should convert to float32")
        .to_vec_f32()
        .expect("the projected elements should be readable");
    assert_eq!(linear_output.shape(), [1, 2]);
    assert_eq!(projected_elements, [2.0, 3.0]);
}

fn assert_embedded_tower_releases_while_language_shard_stays_loaded(
    runtime: &MlxRuntime,
    shard_directory_path: &std::path::Path,
) {
    let language_only_shard_path = shard_directory_path.join("model-00001-of-00002.safetensors");
    let shared_shard_path = shard_directory_path.join("model-00002-of-00002.safetensors");
    write_bf16_shard(
        &language_only_shard_path,
        &[(LANGUAGE_TENSOR_NAME, LANGUAGE_TENSOR_ELEMENT_COUNT)],
    );
    write_bf16_shard(
        &shared_shard_path,
        &[
            (LANGUAGE_TENSOR_NAME, LANGUAGE_TENSOR_ELEMENT_COUNT),
            (EMBEDDED_STORED_TENSOR_NAME, RELEASED_TENSOR_ELEMENT_COUNT),
        ],
    );
    // Keep the language loader's own map of the shared shard alive with an evaluated tensor.
    let language_shard_map = runtime
        .load_safetensors(
            std::fs::File::open(&shared_shard_path).expect("the shard should open"),
            None,
        )
        .expect("the language map should load");
    let language_tensor = language_shard_map
        .tensor(LANGUAGE_TENSOR_NAME)
        .expect("the language tensor should be present");
    runtime
        .evaluate_arrays(&[&language_tensor])
        .expect("the language tensor should evaluate");
    let tensor_source = Qwen3_5VisionTensorSource::keeping_referenced_files(
        vec![
            std::fs::File::open(&language_only_shard_path).expect("the shard should open"),
            std::fs::File::open(&shared_shard_path).expect("the shard should open"),
        ],
        HashMap::from([(
            RELEASED_TENSOR_NAME.to_owned(),
            super::VisionTensorLocation {
                source_file_position: 1,
                stored_tensor_name: EMBEDDED_STORED_TENSOR_NAME.to_owned(),
            },
        )]),
    );
    let mut vision_weights =
        vision_weights_over(runtime, tensor_source).expect("the embedded tower should bind");
    let (held_bytes_while_resident, held_bytes_after_release) =
        held_bytes_around_one_release(runtime, &mut vision_weights);
    assert_eq!(vision_weights.tensor_source.source_file_count(), 1);
    assert!(held_bytes_after_release + RELEASED_TENSOR_PAYLOAD_BYTES <= held_bytes_while_resident);
    assert_eq!(
        bound_tensor_sum(runtime, &vision_weights),
        RELEASED_TENSOR_ELEMENT_COUNT as f32
    );
    drop(language_shard_map);
}

#[test]
#[file_serial]
fn should_project_quantized_vision_linear_and_release_evaluated_tower_bytes_repeatedly() {
    let runtime = test_runtime();
    assert_quantized_vision_linear_preserves_native_bias(&runtime);

    let shard_directory = tempfile::tempdir().expect("a shard folder should exist");
    let sidecar_path = shard_directory.path().join("model-vision.safetensors");
    write_released_tensor_sidecar(&sidecar_path, RELEASED_TENSOR_ELEMENT_COUNT);
    let mut sidecar_weights = vision_weights_over(&runtime, sidecar_source(&sidecar_path))
        .expect("the sidecar vision tensor should bind");

    for release_pass in 0..2 {
        let (held_bytes_while_resident, held_bytes_after_release) =
            held_bytes_around_one_release(&runtime, &mut sidecar_weights);
        assert!(
            held_bytes_after_release + RELEASED_TENSOR_PAYLOAD_BYTES <= held_bytes_while_resident,
            "release pass {release_pass} must free tower bytes rather than parking them in mlx_buffer_cache"
        );
        assert_eq!(
            bound_tensor_sum(&runtime, &sidecar_weights),
            RELEASED_TENSOR_ELEMENT_COUNT as f32
        );
    }

    assert_embedded_tower_releases_while_language_shard_stays_loaded(
        &runtime,
        shard_directory.path(),
    );
}

#[test]
#[file_serial]
fn should_rebind_lazy_weights_without_reading_and_reject_invalid_or_resized_sources() {
    let runtime = test_runtime();
    let shard_directory = tempfile::tempdir().expect("a shard folder should exist");
    let shard_path = shard_directory.path().join("model-vision.safetensors");
    write_released_tensor_sidecar(&shard_path, RELEASED_TENSOR_ELEMENT_COUNT);

    let out_of_bounds_source = Qwen3_5VisionTensorSource::keeping_referenced_files(
        vec![std::fs::File::open(&shard_path).expect("the shard should open")],
        HashMap::from([(
            RELEASED_TENSOR_NAME.to_owned(),
            super::VisionTensorLocation {
                source_file_position: 3,
                stored_tensor_name: RELEASED_TENSOR_NAME.to_owned(),
            },
        )]),
    );
    let binding_error = vision_weights_over(&runtime, out_of_bounds_source)
        .expect_err("a tensor location outside the source files must not bind");
    assert!(matches!(
        binding_error,
        super::TextExecutionError::InvalidTensor { tensor_name, .. }
            if tensor_name == RELEASED_TENSOR_NAME
    ));

    let mut vision_weights = vision_weights_over(&runtime, sidecar_source(&shard_path))
        .expect("the vision tensor should bind");
    let held_bytes_before_lazy_rebind = held_memory_bytes(&runtime);
    vision_weights
        .rebind_lazily(&runtime)
        .expect("never-evaluated lazy vision weights should rebind");
    assert!(
        held_memory_bytes(&runtime) < held_bytes_before_lazy_rebind + RELEASED_TENSOR_PAYLOAD_BYTES,
        "rebinding lazy weights must not materialize the tower"
    );

    // Rewrite in place so the retained file descriptor observes a mismatched tensor shape.
    write_released_tensor_sidecar(&shard_path, RELEASED_TENSOR_ELEMENT_COUNT / 2);
    let rebind_error = vision_weights
        .rebind_lazily(&runtime)
        .expect_err("a resized tower shard must not rebind");
    assert!(matches!(
        rebind_error,
        super::TextExecutionError::InvalidTensor { .. }
    ));
    assert_eq!(
        vision_weights
            .tensor(RELEASED_TENSOR_NAME)
            .expect("the previously bound tensor must remain intact")
            .shape(),
        [RELEASED_TENSOR_ELEMENT_COUNT as i32]
    );
}
