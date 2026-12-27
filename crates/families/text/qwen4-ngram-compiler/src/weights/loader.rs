//! Loads Qwen4's resident language tensors into MLX while leaving the 128 N-gram shards on SSD.

use std::collections::HashMap;
use std::time::Instant;

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype, MlxStream, load_safetensors};
use qwen4_ngram_store::config::{ModuleQuantization, Qwen4CheckpointConfig};
use qwen4_ngram_store::safetensors_index::SafetensorsShardMap;

use crate::error::Qwen4NgramCompilerError;
use crate::weights::layer_weights::{
    AttentionBlockWeights, DecoderLayerWeights, FullAttentionWeights, HyperConnectionWeights,
    LinearAttentionWeights, MoeLayerWeights, PleLayerWeights, Qwen4LanguageWeights,
};
use crate::weights::projections::{LinearProjection, StackedExpertsProjection};

/// Loads and binds all resident Qwen4 language weights, emitting progress & ETA every ~5 seconds.
pub fn load_qwen4_language_weights(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    shard_map: &SafetensorsShardMap,
    mut on_progress: impl FnMut(&str),
) -> Result<Qwen4LanguageWeights, Qwen4NgramCompilerError> {
    let mut tensor_pool = load_non_ngram_shard_tensors(shard_map, &mut on_progress)?;
    let embed_tokens = take_linear_projection(
        &mut tensor_pool,
        config,
        "language_model.model.embed_tokens",
    )?;
    let layers = bind_all_decoder_layers(context, config, &mut tensor_pool, &mut on_progress)?;
    let final_mixer = bind_hyper_connection(
        context,
        config,
        &mut tensor_pool,
        "language_model.model.hyper_connection_mixer",
        false,
    )?;
    let lm_head = if config.has_tied_embeddings {
        embed_tokens.retain_clone()?
    } else {
        take_linear_projection(&mut tensor_pool, config, "language_model.lm_head")?
    };
    let (linear_query_norm_scale, linear_key_norm_scale) = build_gdn_qk_scales(context, config)?;
    Ok(Qwen4LanguageWeights {
        embed_tokens,
        layers,
        final_mixer,
        lm_head,
        linear_query_norm_scale,
        linear_key_norm_scale,
    })
}

fn bind_all_decoder_layers(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    tensor_pool: &mut HashMap<String, MlxArray>,
    on_progress: &mut impl FnMut(&str),
) -> Result<Vec<DecoderLayerWeights>, Qwen4NgramCompilerError> {
    let total_layers = config.layer_count as usize;
    let mut layers = Vec::with_capacity(total_layers);
    let bind_start = Instant::now();
    let mut last_report = Instant::now();
    for layer_index in 0..total_layers {
        layers.push(bind_single_decoder_layer(
            context,
            config,
            tensor_pool,
            layer_index,
        )?);
        if last_report.elapsed().as_secs() >= 5 {
            let done = layer_index + 1;
            let elapsed = bind_start.elapsed().as_secs_f32();
            let eta = (elapsed / done as f32) * ((total_layers - done) as f32);
            on_progress(&format!(
                "[bind {:.0}%] Bound {done}/{total_layers} Qwen4 decoder layers (ETA {eta:.1}s)",
                (done as f32 / total_layers as f32) * 100.0
            ));
            last_report = Instant::now();
        }
    }
    Ok(layers)
}

fn load_non_ngram_shard_tensors(
    shard_map: &SafetensorsShardMap,
    on_progress: &mut impl FnMut(&str),
) -> Result<HashMap<String, MlxArray>, Qwen4NgramCompilerError> {
    let cpu_stream = MlxStream::default_cpu()?;
    let shard_files = shard_map.language_shard_file_names();
    let mut pool = HashMap::new();
    let started_at = Instant::now();
    for (file_index, file_name) in shard_files.iter().enumerate() {
        let full_path = shard_map.model_directory().join(file_name);
        let path_str = full_path.to_string_lossy();
        let (arrays_map, _meta) = load_safetensors(&path_str, &cpu_stream)?;
        let mut iter = arrays_map.iter()?;
        while let Some((tensor_name, array)) = iter.next_entry()? {
            if tensor_name.contains(".ple.ple_embedding.ngram_embedding.shards.")
                || tensor_name.contains(".self_attn.indexer.")
            {
                continue;
            }
            pool.insert(tensor_name, array);
        }
        let completed = file_index + 1;
        let elapsed = started_at.elapsed().as_secs_f32();
        let eta = (elapsed / completed as f32) * ((shard_files.len() - completed) as f32);
        on_progress(&format!(
            "[shards {:.0}%] Mapped shard {completed}/{} ({file_name}, elapsed {elapsed:.1}s, ETA {eta:.1}s)",
            (completed as f32 / shard_files.len() as f32) * 100.0,
            shard_files.len()
        ));
    }
    Ok(pool)
}

fn bind_single_decoder_layer(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    pool: &mut HashMap<String, MlxArray>,
    layer_index: usize,
) -> Result<DecoderLayerWeights, Qwen4NgramCompilerError> {
    let prefix = format!("language_model.model.layers.{layer_index}");
    let attn_hyper_connection = bind_hyper_connection(
        context,
        config,
        pool,
        &format!("{prefix}.attn_hyper_connection"),
        true,
    )?;
    let attention = if config.full_attention_layer_flags[layer_index] {
        AttentionBlockWeights::Full(bind_full_attention(context, config, pool, &prefix)?)
    } else {
        AttentionBlockWeights::Linear(bind_linear_attention(context, config, pool, &prefix)?)
    };
    let mlp_hyper_connection = bind_hyper_connection(
        context,
        config,
        pool,
        &format!("{prefix}.mlp_hyper_connection"),
        true,
    )?;
    let moe = bind_moe_layer(config, pool, &prefix)?;
    let ple = if layer_index == config.ngram_layer_index {
        Some(bind_ple_layer(context, config, pool, &prefix)?)
    } else {
        None
    };
    Ok(DecoderLayerWeights {
        attn_hyper_connection,
        attention,
        mlp_hyper_connection,
        moe,
        ple,
    })
}

fn bind_hyper_connection(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    pool: &mut HashMap<String, MlxArray>,
    prefix: &str,
    has_write_back: bool,
) -> Result<HyperConnectionWeights, Qwen4NgramCompilerError> {
    let norm_scale = take_centered_norm(context, pool, &format!("{prefix}.hc_norm.weight"))?;
    let mix_down =
        take_linear_projection(pool, config, &format!("{prefix}.input_mix_weight_down"))?;
    let mix_up = take_linear_projection(pool, config, &format!("{prefix}.input_mix_weight_up"))?;
    let write_back = if has_write_back {
        Some(take_linear_projection(
            pool,
            config,
            &format!("{prefix}.block_inject_weight"),
        )?)
    } else {
        None
    };
    Ok(HyperConnectionWeights {
        norm_scale,
        mix_down,
        mix_up,
        write_back,
    })
}

fn bind_ple_layer(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    pool: &mut HashMap<String, MlxArray>,
    layer_prefix: &str,
) -> Result<PleLayerWeights, Qwen4NgramCompilerError> {
    let ple_prefix = format!("{layer_prefix}.ple");
    let raw_conv = take_raw_tensor(pool, &format!("{ple_prefix}.conv1d.weight"))?;
    let conv_weight = normalize_conv1d_layout(context, &raw_conv)?;
    Ok(PleLayerWeights {
        key_projection: take_linear_projection(pool, config, &format!("{ple_prefix}.key_proj"))?,
        value_projection: take_linear_projection(
            pool,
            config,
            &format!("{ple_prefix}.value_proj"),
        )?,
        key_norm_scale: take_centered_norm(
            context,
            pool,
            &format!("{ple_prefix}.norm_key.weight"),
        )?,
        query_norm_scale: take_centered_norm(
            context,
            pool,
            &format!("{ple_prefix}.norm_query.weight"),
        )?,
        conv_norm_scale: take_centered_norm(
            context,
            pool,
            &format!("{ple_prefix}.norm_conv.weight"),
        )?,
        conv_weight,
    })
}

fn bind_linear_attention(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    pool: &mut HashMap<String, MlxArray>,
    layer_prefix: &str,
) -> Result<LinearAttentionWeights, Qwen4NgramCompilerError> {
    let lin = format!("{layer_prefix}.linear_attn");
    let raw_conv = take_raw_tensor(pool, &format!("{lin}.conv1d.weight"))?;
    Ok(LinearAttentionWeights {
        in_proj_qkv: take_linear_projection(pool, config, &format!("{lin}.in_proj_qkv"))?,
        in_proj_z: take_linear_projection(pool, config, &format!("{lin}.in_proj_z"))?,
        in_proj_b: take_linear_projection(pool, config, &format!("{lin}.in_proj_b"))?,
        in_proj_a: take_linear_projection(pool, config, &format!("{lin}.in_proj_a"))?,
        conv1d_weight: normalize_conv1d_layout(context, &raw_conv)?,
        dt_bias: take_raw_tensor(pool, &format!("{lin}.dt_bias"))?,
        a_log: take_raw_tensor(pool, &format!("{lin}.A_log"))?,
        output_norm_weight: take_raw_tensor(pool, &format!("{lin}.norm.weight"))?,
        out_proj: take_linear_projection(pool, config, &format!("{lin}.out_proj"))?,
    })
}

fn bind_full_attention(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    pool: &mut HashMap<String, MlxArray>,
    layer_prefix: &str,
) -> Result<FullAttentionWeights, Qwen4NgramCompilerError> {
    let attn = format!("{layer_prefix}.self_attn");
    Ok(FullAttentionWeights {
        q_proj: take_linear_projection(pool, config, &format!("{attn}.q_proj"))?,
        k_proj: take_linear_projection(pool, config, &format!("{attn}.k_proj"))?,
        v_proj: take_linear_projection(pool, config, &format!("{attn}.v_proj"))?,
        o_proj: take_linear_projection(pool, config, &format!("{attn}.o_proj"))?,
        q_norm_scale: take_centered_norm(context, pool, &format!("{attn}.q_norm.weight"))?,
        k_norm_scale: take_centered_norm(context, pool, &format!("{attn}.k_norm.weight"))?,
    })
}

fn bind_moe_layer(
    config: &Qwen4CheckpointConfig,
    pool: &mut HashMap<String, MlxArray>,
    layer_prefix: &str,
) -> Result<MoeLayerWeights, Qwen4NgramCompilerError> {
    let mlp = format!("{layer_prefix}.mlp");
    Ok(MoeLayerWeights {
        router_gate: take_linear_projection(pool, config, &format!("{mlp}.gate"))?,
        expert_gate_proj: take_stacked_experts(
            pool,
            config,
            &format!("{mlp}.switch_mlp.gate_proj"),
        )?,
        expert_up_proj: take_stacked_experts(pool, config, &format!("{mlp}.switch_mlp.up_proj"))?,
        expert_down_proj: take_stacked_experts(
            pool,
            config,
            &format!("{mlp}.switch_mlp.down_proj"),
        )?,
        shared_gate_proj: take_linear_projection(
            pool,
            config,
            &format!("{mlp}.shared_expert.gate_proj"),
        )?,
        shared_up_proj: take_linear_projection(
            pool,
            config,
            &format!("{mlp}.shared_expert.up_proj"),
        )?,
        shared_down_proj: take_linear_projection(
            pool,
            config,
            &format!("{mlp}.shared_expert.down_proj"),
        )?,
        shared_expert_gate: take_linear_projection(
            pool,
            config,
            &format!("{mlp}.shared_expert_gate"),
        )?,
    })
}

fn take_linear_projection(
    pool: &mut HashMap<String, MlxArray>,
    config: &Qwen4CheckpointConfig,
    module_name: &str,
) -> Result<LinearProjection, Qwen4NgramCompilerError> {
    let scales_key = format!("{module_name}.scales");
    if pool.contains_key(&scales_key) {
        let (bits, group_size) = match config.quantization_for_module(module_name) {
            ModuleQuantization::Affine { bits, group_size } => (bits as i32, group_size as i32),
            ModuleQuantization::Unquantized => (4, 64),
        };
        return Ok(LinearProjection::Affine {
            packed_weight: take_raw_tensor(pool, &format!("{module_name}.weight"))?,
            scales: take_raw_tensor(pool, &scales_key)?,
            biases: take_raw_tensor(pool, &format!("{module_name}.biases"))?,
            group_size,
            bits,
        });
    }
    Ok(LinearProjection::Dense {
        weight: take_raw_tensor(pool, &format!("{module_name}.weight"))?,
    })
}

fn take_stacked_experts(
    pool: &mut HashMap<String, MlxArray>,
    config: &Qwen4CheckpointConfig,
    module_name: &str,
) -> Result<StackedExpertsProjection, Qwen4NgramCompilerError> {
    let (bits, group_size) = match config.quantization_for_module(module_name) {
        ModuleQuantization::Affine { bits, group_size } => (bits as i32, group_size as i32),
        ModuleQuantization::Unquantized => (4, 64),
    };
    Ok(StackedExpertsProjection {
        packed_weight: take_raw_tensor(pool, &format!("{module_name}.weight"))?,
        scales: take_raw_tensor(pool, &format!("{module_name}.scales"))?,
        biases: take_raw_tensor(pool, &format!("{module_name}.biases"))?,
        group_size,
        bits,
    })
}

fn take_centered_norm(
    context: &MlxBindingsContext,
    pool: &mut HashMap<String, MlxArray>,
    tensor_name: &str,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let raw = take_raw_tensor(pool, tensor_name)?;
    debug_assert!(tensor_name.ends_with(".weight"));
    let widened = context.astype(&raw, MlxDtype::Float32)?;
    let one_scalar = MlxArray::from_f32(&[1.0_f32], &[])?;
    Ok(context.add(&widened, &one_scalar)?)
}

fn normalize_conv1d_layout(
    context: &MlxBindingsContext,
    conv_weight: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let shape = conv_weight.shape();
    if shape.len() == 3 && shape[1] == 1 && shape[2] > 1 {
        return Ok(context.transpose_axes(conv_weight, &[0, 2, 1])?);
    }
    Ok(conv_weight.retain()?)
}

fn build_gdn_qk_scales(
    context: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let dim = config.linear_key_head_dimension as usize;
    let dim_f32 = dim as f32;
    let q_scale = MlxArray::from_f32(&vec![dim_f32.recip(); dim], &[dim as i32])?;
    let k_scale = MlxArray::from_f32(&vec![dim_f32.sqrt().recip(); dim], &[dim as i32])?;
    Ok((
        context.astype(&q_scale, MlxDtype::BFloat16)?,
        context.astype(&k_scale, MlxDtype::BFloat16)?,
    ))
}

fn take_raw_tensor(
    pool: &mut HashMap<String, MlxArray>,
    tensor_name: &str,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    pool.remove(tensor_name)
        .ok_or_else(|| Qwen4NgramCompilerError::MissingWeight {
            tensor_name: tensor_name.to_owned(),
        })
}
