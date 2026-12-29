use std::collections::BTreeMap;

use ::safetensors::Dtype;

use super::{ExpectedTensors, validate_component_tensors};
use crate::artifact::Flux2KleinArtifactError;
use crate::inventory::Flux2KleinTensorDescriptor;
use crate::mlx_4bit_build::shard_index::Mlx4BitShardIndex;
use crate::weight_layout::Flux2KleinComponent;
use artifact_validation::{RawSafetensorsInventory, RawSafetensorsTensorDescriptor};

const SHARD_FILE_NAME: &str = "0.safetensors";

fn stored(tensor_name: &str, dtype: Dtype, shape: &[usize]) -> RawSafetensorsTensorDescriptor {
    let element_count = shape.iter().product::<usize>() as u64;
    let bytes_per_element = match dtype {
        Dtype::U32 | Dtype::F32 => 4,
        _ => 2,
    };
    RawSafetensorsTensorDescriptor {
        tensor_name: tensor_name.to_owned(),
        dtype,
        shape: shape.to_vec(),
        data_start_offset_bytes: 0,
        data_end_offset_bytes: element_count * bytes_per_element,
        tensor_payload_bytes: element_count * bytes_per_element,
    }
}

/// A packed `[output_width, input_width]` projection named `stem`.
fn packed(
    stem: &str,
    output_width: usize,
    input_width: usize,
) -> Vec<RawSafetensorsTensorDescriptor> {
    vec![
        stored(
            &format!("{stem}.weight"),
            Dtype::U32,
            &[output_width, input_width / 8],
        ),
        stored(
            &format!("{stem}.scales"),
            Dtype::BF16,
            &[output_width, input_width / 64],
        ),
        stored(
            &format!("{stem}.biases"),
            Dtype::BF16,
            &[output_width, input_width / 64],
        ),
    ]
}

fn validate(
    component: Flux2KleinComponent,
    expected_tensors: &ExpectedTensors,
    stored_tensors: Vec<RawSafetensorsTensorDescriptor>,
) -> Result<Vec<Flux2KleinTensorDescriptor>, Flux2KleinArtifactError> {
    let weight_map = stored_tensors
        .iter()
        .map(|tensor| (tensor.tensor_name.clone(), SHARD_FILE_NAME.to_owned()))
        .collect::<BTreeMap<_, _>>();
    let shard_index = Mlx4BitShardIndex {
        weight_map,
        shard_file_names: vec![SHARD_FILE_NAME.to_owned()],
    };
    let shard_inventory = RawSafetensorsInventory {
        tensor_descriptors: stored_tensors,
        shard_payload_bytes: 0,
    };
    validate_component_tensors(
        component,
        expected_tensors,
        &shard_index,
        vec![(SHARD_FILE_NAME.to_owned(), shard_inventory)],
    )
}

fn expected(entries: &[(&str, Option<&[usize]>)]) -> ExpectedTensors {
    entries
        .iter()
        .map(|(name, shape)| ((*name).to_owned(), shape.map(<[usize]>::to_vec)))
        .collect()
}

#[test]
fn should_describe_quantized_and_dense_component_tensors_in_diffusers_contracts() {
    let transformer_descriptors = validate(
        Flux2KleinComponent::Transformer,
        &expected(&[(
            "transformer_blocks.0.attn.to_out.0.weight",
            Some(&[3_072, 3_072]),
        )]),
        packed("transformer_blocks.0.attn.to_out", 3_072, 3_072),
    )
    .expect("a correctly packed transformer projection should validate");
    assert_eq!(transformer_descriptors.len(), 1);
    let transformer_projection = &transformer_descriptors[0];
    assert_eq!(
        transformer_projection.tensor_name(),
        "transformer_blocks.0.attn.to_out.0.weight"
    );
    assert_eq!(transformer_projection.shape(), [3_072, 3_072]);
    assert_eq!(transformer_projection.dtype(), Dtype::U32);
    assert_eq!(
        transformer_projection.payload_bytes(),
        3_072 * 384 * 4 + 2 * 3_072 * 48 * 2
    );
    assert_eq!(
        transformer_projection.source_file_name(),
        "transformer/0.safetensors"
    );

    let mut text_tensors = packed("layers.0.mlp.down_proj", 2_560, 9_728);
    text_tensors.push(stored("norm.weight", Dtype::BF16, &[2_560]));
    text_tensors.push(stored("rotary_emb.inv_freq", Dtype::F32, &[64]));
    let text_descriptors = validate(
        Flux2KleinComponent::TextEncoder,
        &expected(&[
            ("model.layers.0.mlp.down_proj.weight", None),
            ("model.norm.weight", Some(&[2_560])),
        ]),
        text_tensors,
    )
    .expect("packed text projection and ignored rotary frequencies should validate");
    assert_eq!(text_descriptors.len(), 2);
    assert_eq!(text_descriptors[0].dtype(), Dtype::U32);
    assert_eq!(text_descriptors[0].shape(), [2_560, 9_728]);
    assert_eq!(
        text_descriptors[0].payload_bytes(),
        2_560 * 1_216 * 4 + 2 * 2_560 * 152 * 2
    );

    let mut vae_tensors = packed("decoder.mid_block.attentions.0.to_q", 512, 512);
    vae_tensors.push(stored(
        "decoder.conv_in.weight",
        Dtype::BF16,
        &[512, 3, 3, 32],
    ));
    let vae_descriptors = validate(
        Flux2KleinComponent::Vae,
        &expected(&[
            ("decoder.conv_in.weight", None),
            ("decoder.mid_block.attentions.0.to_q.weight", None),
        ]),
        vae_tensors,
    )
    .expect("VAE kernel and quantized attention projection should validate");
    assert_eq!(vae_descriptors[0].shape(), [512, 32, 3, 3]);
    assert_eq!(vae_descriptors[1].dtype(), Dtype::BF16);
    assert_eq!(vae_descriptors[1].payload_bytes(), 512 * 512 * 2);
}

#[test]
fn should_refuse_missing_unsupported_or_malformed_component_tensors() {
    assert!(matches!(
        validate(
            Flux2KleinComponent::Vae,
            &expected(&[("bn.running_mean", None)]),
            vec![
                stored("bn.running_mean", Dtype::BF16, &[128]),
                stored("rotary_emb.inv_freq", Dtype::F32, &[64]),
            ],
        ),
        Err(Flux2KleinArtifactError::UnsupportedTensor { .. })
    ));

    assert!(matches!(
        validate(
            Flux2KleinComponent::Transformer,
            &expected(&[("proj_out.weight", None)]),
            vec![
                stored("proj_out.weight", Dtype::BF16, &[128, 3_072]),
                stored("lm_head.weight", Dtype::BF16, &[8, 8]),
            ],
        ),
        Err(Flux2KleinArtifactError::UnsupportedTensor { tensor_name, .. })
            if tensor_name == "lm_head.weight"
    ));

    assert!(matches!(
        validate(
            Flux2KleinComponent::Transformer,
            &expected(&[("proj_out.weight", None), ("x_embedder.weight", None)]),
            vec![stored("proj_out.weight", Dtype::BF16, &[128, 3_072])],
        ),
        Err(Flux2KleinArtifactError::MissingTensor { tensor_name, .. })
            if tensor_name == "x_embedder.weight"
    ));

    assert!(matches!(
        validate(
            Flux2KleinComponent::Vae,
            &expected(&[("bn.running_var", None)]),
            vec![stored("bn.running_var", Dtype::F32, &[128])],
        ),
        Err(Flux2KleinArtifactError::TensorDtype { .. })
    ));

    assert!(matches!(
        validate(
            Flux2KleinComponent::Transformer,
            &expected(&[("proj_out.weight", Some(&[128, 3_072]))]),
            packed("proj_out", 128, 2_048),
        ),
        Err(Flux2KleinArtifactError::TensorShape { .. })
    ));
}

#[test]
fn should_refuse_broken_quantized_packing_and_shard_index_disagreements() {
    let mut without_biases = packed("proj_out", 128, 3_072);
    without_biases.retain(|tensor| !tensor.tensor_name.ends_with(".biases"));
    for broken_packing in [
        without_biases,
        vec![
            stored("proj_out.weight", Dtype::U32, &[128, 384]),
            stored("proj_out.scales", Dtype::BF16, &[128, 96]),
            stored("proj_out.biases", Dtype::BF16, &[128, 96]),
        ],
        vec![
            stored("proj_out.weight", Dtype::U32, &[128, 0]),
            stored("proj_out.scales", Dtype::BF16, &[128, 0]),
            stored("proj_out.biases", Dtype::BF16, &[128, 0]),
        ],
    ] {
        assert!(matches!(
            validate(
                Flux2KleinComponent::Transformer,
                &expected(&[("proj_out.weight", None)]),
                broken_packing,
            ),
            Err(Flux2KleinArtifactError::QuantizedTensorPacking { .. })
        ));
    }

    let expected_proj_out = expected(&[("proj_out.weight", None)]);
    let single_shard = || {
        (
            SHARD_FILE_NAME.to_owned(),
            RawSafetensorsInventory {
                tensor_descriptors: vec![stored("proj_out.weight", Dtype::BF16, &[128, 3_072])],
                shard_payload_bytes: 0,
            },
        )
    };
    let wrong_shard_index = Mlx4BitShardIndex {
        weight_map: BTreeMap::from([("proj_out.weight".to_owned(), "1.safetensors".to_owned())]),
        shard_file_names: vec!["1.safetensors".to_owned()],
    };
    let duplicate_shard_index = Mlx4BitShardIndex {
        weight_map: BTreeMap::from([("proj_out.weight".to_owned(), SHARD_FILE_NAME.to_owned())]),
        shard_file_names: vec![SHARD_FILE_NAME.to_owned()],
    };
    for (shard_index, shard_inventories) in [
        (wrong_shard_index, vec![single_shard()]),
        (duplicate_shard_index, vec![single_shard(), single_shard()]),
    ] {
        assert!(matches!(
            validate_component_tensors(
                Flux2KleinComponent::Transformer,
                &expected_proj_out,
                &shard_index,
                shard_inventories,
            ),
            Err(Flux2KleinArtifactError::ShardIndexDisagreement { .. })
        ));
    }
}
