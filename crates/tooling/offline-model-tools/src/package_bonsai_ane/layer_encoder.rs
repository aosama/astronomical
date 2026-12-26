//! Encodes Ternary-Bonsai-2-2B layers and the vocabulary head into shared
//! lookup tables and compiles Core ML multifunction stateful `.mlmodelc` files.

use std::path::Path;

use model_discovery::families::bonsai_ane::{
    BonsaiAneLayerKind, function_name_for_width_and_tier, verify_function_name_for_width_and_tier,
};
use neural_engine::core_ml::compile_model_to;
use neural_engine::documents::decoder_layer::attention_layer::AttentionLayerWeights;
use neural_engine::documents::decoder_layer::attention_mixer::AttentionMixerWeights;
use neural_engine::documents::decoder_layer::banked_attention::OnlineMergeMode;
use neural_engine::documents::decoder_layer::decoder_mlp::DecoderMlpWeights;
use neural_engine::documents::decoder_layer::deltanet_layer::{
    DeltaNetLayerWeights, LayerStageOutputs,
};
use neural_engine::documents::decoder_layer::deltanet_mixer::DeltaNetMixerWeights;
use neural_engine::documents::decoder_layer::layer_shape::{
    AttentionMixerShape, DecoderLayerShape, DeltaNetMixerShape,
};
use neural_engine::documents::decoder_layer::stacked_decoder::{
    StackedAttentionLayer, StackedDecoderLayer, StackedDeltaNetLayer,
};
use neural_engine::documents::decoder_layer::stateful_decoder::{
    ChunkFunctionWithOptions, StatefulChunkOptions, stateful_multifunction_chunk_with_options,
};
use neural_engine::documents::gated_delta_layout::GatedDeltaHeads;
use neural_engine::documents::package_layout::write_named_ml_package;
use neural_engine::documents::vocabulary_head::{
    VocabularyHeadFunctionSpec, VocabularyHeadWeights, vocabulary_head_graph,
    vocabulary_head_multifunction_package,
};
use neural_engine::weights::shared_lookup_tables::SharedLookupTables;

use super::arguments::LutEncodingSpec;
use super::checkpoint_reader::{
    BLOCK_INPUT_COLUMNS, SourceCheckpoint, SourceModelConfig, TernaryProjection,
};

const CONTRACTION_PART_WIDTH: usize = 2048;
const ROWS_PER_LOOKUP_TABLE: usize = 8;
pub(crate) const RECURRENCE_CHUNK_TOKENS: usize = 64;
pub(crate) const LEXICON_SLICE_COUNT: usize = 16;

pub(crate) struct EncodedMlp {
    post_mixer_norm_gain: Vec<f32>,
    gate_and_up: Vec<SharedLookupTables>,
    down: Vec<SharedLookupTables>,
    hidden_signs: Vec<f32>,
    intermediate_signs: Vec<f32>,
    pub(crate) merged_weight_count: usize,
}

impl EncodedMlp {
    fn weights(&self) -> DecoderMlpWeights<'_> {
        DecoderMlpWeights {
            post_mixer_norm_gain: &self.post_mixer_norm_gain,
            gate_and_up: &self.gate_and_up,
            down: &self.down,
            hidden_signs: &self.hidden_signs,
            intermediate_signs: &self.intermediate_signs,
        }
    }
}

pub(crate) enum EncodedLayer {
    DeltaNet(Box<EncodedDeltaNetLayer>),
    Attention(Box<EncodedAttentionLayer>),
}

pub(crate) struct EncodedDeltaNetLayer {
    input_norm_gain: Vec<f32>,
    query_key_value_and_gate: Vec<SharedLookupTables>,
    update_logit_weight: Vec<f32>,
    decay_input_weight: Vec<f32>,
    decay_rate_logarithm: Vec<f32>,
    decay_interval_bias: Vec<f32>,
    convolution_weight: Vec<f32>,
    head_norm_gain: Vec<f32>,
    output_projection: Vec<SharedLookupTables>,
    hidden_signs: Vec<f32>,
    value_signs: Vec<f32>,
    mlp: EncodedMlp,
    pub(crate) merged_weight_count: usize,
}

pub(crate) struct EncodedAttentionLayer {
    input_norm_gain: Vec<f32>,
    query_key_value: Vec<SharedLookupTables>,
    query_norm_gain: Vec<f32>,
    key_norm_gain: Vec<f32>,
    output_projection: Vec<SharedLookupTables>,
    hidden_signs: Vec<f32>,
    attended_signs: Vec<f32>,
    mlp: EncodedMlp,
    pub(crate) merged_weight_count: usize,
}

impl EncodedLayer {
    pub(crate) fn merged_weight_count(&self) -> usize {
        match self {
            Self::DeltaNet(layer) => layer.merged_weight_count,
            Self::Attention(layer) => layer.merged_weight_count,
        }
    }
}

pub(crate) fn read_encoded_layer(
    checkpoint: &mut SourceCheckpoint,
    layer_index: usize,
    kind: BonsaiAneLayerKind,
    encoding: LutEncodingSpec,
) -> Result<EncodedLayer, String> {
    match kind {
        BonsaiAneLayerKind::Deltanet => Ok(EncodedLayer::DeltaNet(Box::new(read_deltanet_layer(
            checkpoint,
            layer_index,
            encoding,
        )?))),
        BonsaiAneLayerKind::Attention => Ok(EncodedLayer::Attention(Box::new(
            read_attention_layer(checkpoint, layer_index, encoding)?,
        ))),
    }
}

fn read_mlp(
    checkpoint: &mut SourceCheckpoint,
    layer_index: usize,
    encoding: LutEncodingSpec,
) -> Result<EncodedMlp, String> {
    let gate = checkpoint.projection(layer_index, "mlp.gate_proj")?;
    let up = checkpoint.projection(layer_index, "mlp.up_proj")?;
    let down = checkpoint.projection(layer_index, "mlp.down_proj")?;
    if gate.signs != up.signs {
        return Err(format!("layer {layer_index} MLP gate/up signs disagree"));
    }
    let (gate_and_up, gate_up_merges) = lookup_table_parts(&[&gate, &up], encoding)?;
    let (down_parts, down_merges) = lookup_table_parts(&[&down], encoding)?;
    Ok(EncodedMlp {
        post_mixer_norm_gain: checkpoint
            .layer_values(layer_index, "post_attention_layernorm.weight")?,
        gate_and_up,
        down: down_parts,
        hidden_signs: gate.signs,
        intermediate_signs: down.signs,
        merged_weight_count: gate_up_merges + down_merges,
    })
}

struct DeltaNetDenseParameters {
    input_norm_gain: Vec<f32>,
    update_logit_weight: Vec<f32>,
    decay_input_weight: Vec<f32>,
    decay_rate_logarithm: Vec<f32>,
    decay_interval_bias: Vec<f32>,
    convolution_weight: Vec<f32>,
    head_norm_gain: Vec<f32>,
}

fn read_deltanet_dense_parameters(
    checkpoint: &mut SourceCheckpoint,
    layer_index: usize,
) -> Result<DeltaNetDenseParameters, String> {
    Ok(DeltaNetDenseParameters {
        input_norm_gain: checkpoint.layer_values(layer_index, "input_layernorm.weight")?,
        update_logit_weight: checkpoint
            .layer_values(layer_index, "linear_attn.in_proj_b.weight")?,
        decay_input_weight: checkpoint.layer_values(layer_index, "linear_attn.in_proj_a.weight")?,
        decay_rate_logarithm: checkpoint.layer_values(layer_index, "linear_attn.A_log")?,
        decay_interval_bias: checkpoint.layer_values(layer_index, "linear_attn.dt_bias")?,
        convolution_weight: checkpoint.layer_values(layer_index, "linear_attn.conv1d.weight")?,
        head_norm_gain: checkpoint.layer_values(layer_index, "linear_attn.norm.weight")?,
    })
}

fn read_deltanet_layer(
    checkpoint: &mut SourceCheckpoint,
    layer_index: usize,
    encoding: LutEncodingSpec,
) -> Result<EncodedDeltaNetLayer, String> {
    let qkv = checkpoint.projection(layer_index, "linear_attn.in_proj_qkv")?;
    let gate = checkpoint.projection(layer_index, "linear_attn.in_proj_z")?;
    let out_proj = checkpoint.projection(layer_index, "linear_attn.out_proj")?;
    let mlp = read_mlp(checkpoint, layer_index, encoding)?;
    if qkv.signs != gate.signs || qkv.signs != mlp.hidden_signs {
        return Err(format!("layer {layer_index} DeltaNet input signs disagree"));
    }
    let (qkv_and_gate, qkv_merges) = lookup_table_parts(&[&qkv, &gate], encoding)?;
    let (out_parts, out_merges) = lookup_table_parts(&[&out_proj], encoding)?;
    let dense = read_deltanet_dense_parameters(checkpoint, layer_index)?;
    Ok(EncodedDeltaNetLayer {
        input_norm_gain: dense.input_norm_gain,
        query_key_value_and_gate: qkv_and_gate,
        update_logit_weight: dense.update_logit_weight,
        decay_input_weight: dense.decay_input_weight,
        decay_rate_logarithm: dense.decay_rate_logarithm,
        decay_interval_bias: dense.decay_interval_bias,
        convolution_weight: dense.convolution_weight,
        head_norm_gain: dense.head_norm_gain,
        output_projection: out_parts,
        hidden_signs: qkv.signs,
        value_signs: out_proj.signs,
        merged_weight_count: qkv_merges + out_merges + mlp.merged_weight_count,
        mlp,
    })
}

fn read_attention_layer(
    checkpoint: &mut SourceCheckpoint,
    layer_index: usize,
    encoding: LutEncodingSpec,
) -> Result<EncodedAttentionLayer, String> {
    let q_proj = checkpoint.projection(layer_index, "self_attn.q_proj")?;
    let k_proj = checkpoint.projection(layer_index, "self_attn.k_proj")?;
    let v_proj = checkpoint.projection(layer_index, "self_attn.v_proj")?;
    let o_proj = checkpoint.projection(layer_index, "self_attn.o_proj")?;
    let mlp = read_mlp(checkpoint, layer_index, encoding)?;
    if q_proj.signs != k_proj.signs || q_proj.signs != v_proj.signs {
        return Err(format!(
            "layer {layer_index} Attention input signs disagree"
        ));
    }
    let (qkv_parts, qkv_merges) = lookup_table_parts(&[&q_proj, &k_proj, &v_proj], encoding)?;
    let (o_parts, o_merges) = lookup_table_parts(&[&o_proj], encoding)?;
    Ok(EncodedAttentionLayer {
        input_norm_gain: checkpoint.layer_values(layer_index, "input_layernorm.weight")?,
        query_key_value: qkv_parts,
        query_norm_gain: checkpoint.layer_values(layer_index, "self_attn.q_norm.weight")?,
        key_norm_gain: checkpoint.layer_values(layer_index, "self_attn.k_norm.weight")?,
        output_projection: o_parts,
        hidden_signs: q_proj.signs,
        attended_signs: o_proj.signs,
        merged_weight_count: qkv_merges + o_merges + mlp.merged_weight_count,
        mlp,
    })
}

/// Builds and compiles one multifunction stateful chunk `.mlmodelc` from
/// `encoded_layers` across every width in `function_widths`.
pub(crate) fn deltanet_mixer_shape(model_config: &SourceModelConfig) -> DeltaNetMixerShape {
    DeltaNetMixerShape {
        heads: GatedDeltaHeads {
            head_count: model_config.deltanet_head_count,
            key_dimension: model_config.deltanet_key_dimension,
            value_dimension: model_config.deltanet_value_dimension,
        },
        key_head_count: model_config.deltanet_key_head_count,
        convolution_kernel_width: model_config.deltanet_conv_kernel_width,
        recurrence_chunk_token_count: RECURRENCE_CHUNK_TOKENS,
    }
}

pub(crate) fn attention_mixer_shape(
    model_config: &SourceModelConfig,
    context_slots: usize,
) -> AttentionMixerShape {
    AttentionMixerShape {
        query_head_count: model_config.attention_query_heads,
        key_value_head_count: model_config.attention_key_value_heads,
        head_dimension: model_config.attention_head_dimension,
        rotary_dimension: model_config.attention_rotary_dimension,
        context_token_count: context_slots,
    }
}

pub(crate) fn decoder_layer_shape(
    model_config: &SourceModelConfig,
    token_count: usize,
) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_channels: model_config.hidden_channels,
        intermediate_channels: model_config.intermediate_channels,
        token_count,
        rms_norm_epsilon: model_config.rms_norm_epsilon,
        rotation_block_size: model_config.rotation_block_size,
    }
}

/// Builds a multifunction stateful `.mlpackage` for one chunk of decoder layers
/// across every `(context_tier, function_width)` pair sharing one deduplicated
/// `weights/weight.bin`, and compiles it directly into `compiled_output_path`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_stateful_chunk(
    model_config: &SourceModelConfig,
    bank_slots: usize,
    context_tiers: &[usize],
    function_widths: &[usize],
    use_matmul_hadamard: bool,
    draft_tap_layer_mask: u32,
    verify_block_size: Option<usize>,
    encoded_layers: &[EncodedLayer],
    chunk_stem: &str,
    staging_directory: &Path,
    compiled_output_path: &Path,
) -> Result<(), String> {
    let deltanet_shape = deltanet_mixer_shape(model_config);
    let attention_shape = attention_mixer_shape(model_config, bank_slots);
    let stacked_layers = build_stacked_layers(encoded_layers, deltanet_shape, attention_shape);
    let function_entries = build_tiered_function_entries(
        bank_slots,
        context_tiers,
        function_widths,
        use_matmul_hadamard,
        draft_tap_layer_mask,
        verify_block_size,
    );
    let mut specs = Vec::with_capacity(function_entries.len());
    for (name, token_count, options) in &function_entries {
        specs.push(ChunkFunctionWithOptions {
            name: name.as_str(),
            token_count: *token_count,
            options: *options,
        });
    }
    let base_layer_shape = decoder_layer_shape(model_config, 1);
    let (_, contents) = stateful_multifunction_chunk_with_options(
        base_layer_shape,
        &specs,
        "reply_1",
        &stacked_layers,
    )
    .map_err(|error| format!("failed to build MIL chunk {chunk_stem}: {error}"))?;
    let package_path = write_named_ml_package(staging_directory, chunk_stem, &contents)
        .map_err(|error| format!("failed to write staged package {chunk_stem}: {error}"))?;
    compile_model_to(&package_path, compiled_output_path)
        .map_err(|error| format!("Core ML failed to compile {chunk_stem}: {error}"))?;
    Ok(())
}

fn build_tiered_function_entries(
    bank_slots: usize,
    context_tiers: &[usize],
    function_widths: &[usize],
    use_matmul_hadamard: bool,
    draft_tap_layer_mask: u32,
    verify_block_size: Option<usize>,
) -> Vec<(String, usize, StatefulChunkOptions)> {
    let per_tier = function_widths.len() + usize::from(verify_block_size.is_some());
    let mut entries = Vec::with_capacity(context_tiers.len() * per_tier);
    for &tier_slots in context_tiers {
        let archive_bank_count = (tier_slots / bank_slots).saturating_sub(1);
        // Base tier keeps standard single-bank softmax for peak <= 8K speed;
        // multi-bank tiers use LogSumExp online FlashAttention, which beat
        // DirectExp by +3.3-3.8 tok/s on Apple Silicon 12-layer chunks.
        let online_merge_mode = (archive_bank_count > 0).then_some(OnlineMergeMode::LogSumExp);
        let options = StatefulChunkOptions {
            use_matmul_hadamard,
            archive_bank_count,
            declared_archive_bank_count: archive_bank_count,
            online_merge_mode,
            draft_tap_layer_mask,
            ..StatefulChunkOptions::default()
        };
        for &token_count in function_widths {
            entries.push((
                function_name_for_width_and_tier(token_count, tier_slots, bank_slots),
                token_count,
                options,
            ));
        }
        if let Some(verify_width) = verify_block_size {
            let verify_options = StatefulChunkOptions {
                defer_deltanet_state_commit: true,
                ..options
            };
            entries.push((
                verify_function_name_for_width_and_tier(verify_width, tier_slots, bank_slots),
                verify_width,
                verify_options,
            ));
        }
    }
    entries
}

fn build_stacked_layers<'layers>(
    encoded_layers: &'layers [EncodedLayer],
    deltanet_shape: DeltaNetMixerShape,
    attention_shape: AttentionMixerShape,
) -> Vec<StackedDecoderLayer<'layers>> {
    let mut stacked_layers = Vec::with_capacity(encoded_layers.len());
    for layer in encoded_layers {
        stacked_layers.push(match layer {
            EncodedLayer::DeltaNet(deltanet) => {
                StackedDecoderLayer::DeltaNet(StackedDeltaNetLayer {
                    mixer_shape: deltanet_shape,
                    weights: DeltaNetLayerWeights {
                        input_norm_gain: &deltanet.input_norm_gain,
                        mixer: DeltaNetMixerWeights {
                            query_key_value_and_gate: &deltanet.query_key_value_and_gate,
                            update_logit_weight: &deltanet.update_logit_weight,
                            decay_input_weight: &deltanet.decay_input_weight,
                            decay_rate_logarithm: &deltanet.decay_rate_logarithm,
                            decay_interval_bias: &deltanet.decay_interval_bias,
                            convolution_weight: &deltanet.convolution_weight,
                            head_norm_gain: &deltanet.head_norm_gain,
                            output_projection: &deltanet.output_projection,
                            hidden_signs: &deltanet.hidden_signs,
                            value_signs: &deltanet.value_signs,
                        },
                        mlp: deltanet.mlp.weights(),
                    },
                    stage_outputs: LayerStageOutputs::LayerOnly,
                    publish_recurrence_output: false,
                })
            }
            EncodedLayer::Attention(attention) => {
                StackedDecoderLayer::Attention(StackedAttentionLayer {
                    mixer_shape: attention_shape,
                    weights: AttentionLayerWeights {
                        input_norm_gain: &attention.input_norm_gain,
                        mixer: AttentionMixerWeights {
                            query_key_value: &attention.query_key_value,
                            query_norm_gain: &attention.query_norm_gain,
                            key_norm_gain: &attention.key_norm_gain,
                            output_projection: &attention.output_projection,
                            hidden_signs: &attention.hidden_signs,
                            attended_signs: &attention.attended_signs,
                        },
                        mlp: attention.mlp.weights(),
                    },
                })
            }
        });
    }
    stacked_layers
}

/// Encodes the vocabulary projection (`embed_tokens` when tied, `lm_head` when
/// untied) into 16 slices with `<= 2048`-column contraction parts and compiles
/// `output_head.mlmodelc`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_output_head(
    model_config: &SourceModelConfig,
    lexicon: &TernaryProjection,
    final_norm_gain: &[f32],
    encoding: LutEncodingSpec,
    drafter_block_size: Option<usize>,
    staging_directory: &Path,
    compiled_output_path: &Path,
) -> Result<usize, String> {
    let slice_tokens = lexicon.row_count / LEXICON_SLICE_COUNT;
    let mut lexicon_slices = Vec::with_capacity(LEXICON_SLICE_COUNT);
    let mut merged_weight_count = 0_usize;
    for slice_index in 0..LEXICON_SLICE_COUNT {
        let slice_weights = lexicon.fp16_weights_of_rows(slice_index * slice_tokens, slice_tokens);
        let (slice_parts, slice_merges) = encode_contraction_parts(
            &slice_weights,
            slice_tokens,
            lexicon.input_channels,
            encoding,
        )
        .map_err(|error| format!("failed to encode output head slice {slice_index}: {error}"))?;
        merged_weight_count += slice_merges;
        lexicon_slices.push(slice_parts);
    }
    let layer_shape = decoder_layer_shape(model_config, 1);
    let weights = VocabularyHeadWeights {
        final_norm_gain,
        hidden_signs: &lexicon.signs,
        lexicon_slices: &lexicon_slices,
    };
    let contents = if let Some(block_size) = drafter_block_size {
        let verify_name = format!("verify_{block_size}");
        let draft_name = format!("draft_{}", block_size - 1);
        let specs = [
            VocabularyHeadFunctionSpec {
                name: "main",
                token_count: 1,
                apply_final_norm: true,
            },
            VocabularyHeadFunctionSpec {
                name: &verify_name,
                token_count: block_size,
                apply_final_norm: true,
            },
            VocabularyHeadFunctionSpec {
                name: &draft_name,
                token_count: block_size - 1,
                apply_final_norm: false,
            },
        ];
        vocabulary_head_multifunction_package(layer_shape, &weights, &specs, "main", false)
            .map_err(|error| {
                format!("failed to build multifunction output_head MIL package: {error}")
            })?
            .1
    } else {
        let graph = vocabulary_head_graph(layer_shape, &weights)
            .map_err(|error| format!("failed to build output head MIL graph: {error}"))?;
        graph
            .finish()
            .map_err(|error| format!("failed to finish output head MIL graph: {error}"))?
            .1
    };
    let package_path = write_named_ml_package(staging_directory, "output_head", &contents)
        .map_err(|error| format!("failed to write staged output_head package: {error}"))?;
    compile_model_to(&package_path, compiled_output_path)
        .map_err(|error| format!("Core ML failed to compile output_head: {error}"))?;
    Ok(merged_weight_count)
}

fn lookup_table_parts(
    projections: &[&TernaryProjection],
    encoding: LutEncodingSpec,
) -> Result<(Vec<SharedLookupTables>, usize), String> {
    let input_channels = projections[0].input_channels;
    let mut stacked_rows = Vec::new();
    let mut row_count = 0_usize;
    for projection in projections {
        if projection.input_channels != input_channels {
            return Err("stacked projections have mismatched input_channels".to_owned());
        }
        stacked_rows.extend(projection.fp16_weights());
        row_count += projection.row_count;
    }
    encode_contraction_parts(&stacked_rows, row_count, input_channels, encoding)
}

fn encode_contraction_parts(
    row_major_fp16: &[u16],
    row_count: usize,
    input_channels: usize,
    encoding: LutEncodingSpec,
) -> Result<(Vec<SharedLookupTables>, usize), String> {
    let mut parts = Vec::new();
    let mut merged_weight_count = 0_usize;
    for first_column in (0..input_channels).step_by(CONTRACTION_PART_WIDTH) {
        let part_width = CONTRACTION_PART_WIDTH.min(input_channels - first_column);
        let mut part_rows = Vec::with_capacity(row_count * part_width);
        for row in row_major_fp16.chunks_exact(input_channels) {
            part_rows.extend_from_slice(&row[first_column..first_column + part_width]);
        }
        let part_tables = if encoding.factored_scales {
            SharedLookupTables::from_fp16_weights_with_factored_scales(
                &part_rows,
                row_count,
                part_width,
                ROWS_PER_LOOKUP_TABLE,
                BLOCK_INPUT_COLUMNS,
                encoding.bits,
            )
        } else {
            SharedLookupTables::from_fp16_weights_with_bits(
                &part_rows,
                row_count,
                part_width,
                ROWS_PER_LOOKUP_TABLE,
                encoding.bits,
            )
        }
        .map_err(|error| format!("failed to encode lookup table part: {error}"))?;
        merged_weight_count += part_tables.merged_weight_count;
        parts.push(part_tables);
    }
    Ok((parts, merged_weight_count))
}
