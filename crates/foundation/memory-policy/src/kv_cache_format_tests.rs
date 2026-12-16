use super::{
    AstroDecoderStateCacheKvFormat, AstroDecoderStateCacheKvMode, KvFormatPolicyInputs,
    KvFormatSelectionReason, select_astro_decoder_state_cache_kv_format,
};

const BYTES_PER_GB: u64 = 1_073_741_824;

#[test]
fn should_compute_exact_4_byte_aligned_packed_strides_and_compression_ratios() {
    // D = 256 (Qwen3.8-27B / Qwen4-35B-A3B full attention):
    // Unquantized BF16: 512 B K + 512 B V = 1,024 B/head/token
    assert_eq!(
        AstroDecoderStateCacheKvFormat::Unquantized.packed_key_bytes_per_head(256, 2),
        Some(512)
    );
    assert_eq!(
        AstroDecoderStateCacheKvFormat::Unquantized.packed_value_bytes_per_head(256, 2),
        Some(512)
    );
    // INT8 (group=64): 256 + 4*2 = 264 B each -> 528 B/head/token (48.4% smaller)
    assert_eq!(
        AstroDecoderStateCacheKvFormat::Int8.packed_key_bytes_per_head(256, 2),
        Some(264)
    );
    assert_eq!(
        AstroDecoderStateCacheKvFormat::Int8.packed_value_bytes_per_head(256, 2),
        Some(264)
    );
    // K8V5 (group=32): 272 B K + 192 B V = 464 B/head/token (54.7% smaller)
    assert_eq!(
        AstroDecoderStateCacheKvFormat::K8V5.packed_key_bytes_per_head(256, 2),
        Some(272)
    );
    assert_eq!(
        AstroDecoderStateCacheKvFormat::K8V5.packed_value_bytes_per_head(256, 2),
        Some(192)
    );
    // KV4 (group=16): 128 + 16 + 4 = 148 B each -> 296 B/head/token (71.1% smaller)
    assert_eq!(
        AstroDecoderStateCacheKvFormat::Kv4.packed_key_bytes_per_head(256, 2),
        Some(148)
    );
    assert_eq!(
        AstroDecoderStateCacheKvFormat::Kv4.packed_value_bytes_per_head(256, 2),
        Some(148)
    );
    // Verify 4-byte alignment across D = 64, 128, 256.
    for format in [
        AstroDecoderStateCacheKvFormat::Int8,
        AstroDecoderStateCacheKvFormat::K8V5,
        AstroDecoderStateCacheKvFormat::Kv4,
    ] {
        for head_dim in [64_usize, 128, 256] {
            let key_bytes = format.packed_key_bytes_per_head(head_dim, 2).expect("key");
            let val_bytes = format
                .packed_value_bytes_per_head(head_dim, 2)
                .expect("value");
            assert_eq!(
                key_bytes % 4,
                0,
                "{format:?} D={head_dim} key_bytes={key_bytes}"
            );
            assert_eq!(
                val_bytes % 4,
                0,
                "{format:?} D={head_dim} val_bytes={val_bytes}"
            );
        }
    }
}

#[test]
fn should_reject_unsupported_head_dimensions_and_round_trip_tags() {
    assert!(!AstroDecoderStateCacheKvFormat::Int8.supports_head_dimension(0));
    assert!(!AstroDecoderStateCacheKvFormat::Int8.supports_head_dimension(96));
    assert!(!AstroDecoderStateCacheKvFormat::Int8.supports_head_dimension(192));
    assert!(!AstroDecoderStateCacheKvFormat::Int8.supports_head_dimension(512));
    assert!(!AstroDecoderStateCacheKvFormat::K8V5.supports_head_dimension(192));
    assert!(!AstroDecoderStateCacheKvFormat::Kv4.supports_head_dimension(512));
    assert_eq!(
        AstroDecoderStateCacheKvFormat::Int8.packed_key_bytes_per_head(256, 0),
        None
    );

    for format in [
        AstroDecoderStateCacheKvFormat::Unquantized,
        AstroDecoderStateCacheKvFormat::Int8,
        AstroDecoderStateCacheKvFormat::K8V5,
        AstroDecoderStateCacheKvFormat::Kv4,
    ] {
        assert_eq!(
            AstroDecoderStateCacheKvFormat::from_format_tag(format.format_tag()),
            Some(format)
        );
    }
    assert_eq!(
        AstroDecoderStateCacheKvFormat::from_format_tag("k8v4"),
        None
    );
    for mode in [
        AstroDecoderStateCacheKvMode::Auto,
        AstroDecoderStateCacheKvMode::Unquantized,
        AstroDecoderStateCacheKvMode::Int8,
        AstroDecoderStateCacheKvMode::K8V5,
        AstroDecoderStateCacheKvMode::Kv4,
    ] {
        assert_eq!(
            AstroDecoderStateCacheKvMode::from_config_name(mode.config_name()),
            Some(mode)
        );
    }
    assert_eq!(
        AstroDecoderStateCacheKvMode::from_config_name("bogus"),
        None
    );
}

#[test]
fn should_select_kv_format_by_headroom_and_keep_kv4_strictly_opt_in() {
    // Short context stays Unquantized even on tight ceilings.
    let short_decision = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Auto,
        full_attention_layer_count: 16,
        kv_head_count: 4,
        head_dim: 256,
        native_scalar_bytes: 2,
        target_context_tokens: 8_192,
        available_headroom_bytes: 2 * BYTES_PER_GB,
        streamable_weight_bytes: 0,
    });
    assert_eq!(
        short_decision.format,
        AstroDecoderStateCacheKvFormat::Unquantized
    );
    assert_eq!(
        short_decision.reason,
        KvFormatSelectionReason::AutoAmpleHeadroom
    );
    assert_eq!(short_decision.bytes_per_token, 65_536);

    // 64K context on dense 27B (64 KB/token = 4 GB unquantized) with 12 GB
    // headroom -> exceeds 25% (3 GB) unquantized budget, fits 35% (4.2 GB)
    // INT8 budget (2.06 GB) -> selects INT8.
    let medium_pressure = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Auto,
        full_attention_layer_count: 16,
        kv_head_count: 4,
        head_dim: 256,
        native_scalar_bytes: 2,
        target_context_tokens: 65_536,
        available_headroom_bytes: 12 * BYTES_PER_GB,
        streamable_weight_bytes: 0,
    });
    assert_eq!(medium_pressure.format, AstroDecoderStateCacheKvFormat::Int8);
    assert_eq!(
        medium_pressure.reason,
        KvFormatSelectionReason::AutoContextPressureInt8
    );

    // 256K context with 12 GB headroom -> INT8 (8.25 GB) exceeds 35% (4.2 GB)
    // -> steps down to K8V5, NEVER auto-selecting KV4.
    let high_pressure = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Auto,
        full_attention_layer_count: 16,
        kv_head_count: 4,
        head_dim: 256,
        native_scalar_bytes: 2,
        target_context_tokens: 262_144,
        available_headroom_bytes: 12 * BYTES_PER_GB,
        streamable_weight_bytes: 0,
    });
    assert_eq!(high_pressure.format, AstroDecoderStateCacheKvFormat::K8V5);
    assert_eq!(
        high_pressure.reason,
        KvFormatSelectionReason::AutoHighContextPressureK8V5
    );

    // Explicit opt-in KV4 is honored for supported head_dim, falls back for unsupported.
    let explicit_kv4 = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Kv4,
        ..high_pressure_inputs(256)
    });
    assert_eq!(explicit_kv4.format, AstroDecoderStateCacheKvFormat::Kv4);
    assert_eq!(
        explicit_kv4.reason,
        KvFormatSelectionReason::ExplicitConfiguration
    );

    let fallback = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Kv4,
        ..high_pressure_inputs(192)
    });
    assert_eq!(fallback.format, AstroDecoderStateCacheKvFormat::Unquantized);
    assert_eq!(
        fallback.reason,
        KvFormatSelectionReason::UnsupportedHeadDimensionFallback
    );
}

#[test]
fn should_keep_auto_unquantized_for_resident_models_and_quantize_streaming_or_tight_ceilings() {
    use super::AUTO_DEFAULT_WORKING_CONTEXT_TOKENS;

    // Resident dense 27B (15 GB weights on 24 GB ceiling = 9 GB headroom):
    // 16K working context = 1 GB <= 25% (2.25 GB) -> Unquantized.
    let resident_dense = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Auto,
        full_attention_layer_count: 16,
        kv_head_count: 4,
        head_dim: 256,
        native_scalar_bytes: 2,
        target_context_tokens: AUTO_DEFAULT_WORKING_CONTEXT_TOKENS,
        available_headroom_bytes: 9 * BYTES_PER_GB,
        streamable_weight_bytes: 0,
    });
    assert_eq!(
        resident_dense.format,
        AstroDecoderStateCacheKvFormat::Unquantized
    );
    assert_eq!(
        resident_dense.reason,
        KvFormatSelectionReason::AutoAmpleHeadroom
    );

    // Tight dense ceiling (3 GB headroom: 25% = 0.75 GB < 1 GB unquantized,
    // 35% = 1.05 GB >= 0.52 GB INT8) -> Auto steps down to INT8.
    let tight_dense = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Auto,
        full_attention_layer_count: 16,
        kv_head_count: 4,
        head_dim: 256,
        native_scalar_bytes: 2,
        target_context_tokens: AUTO_DEFAULT_WORKING_CONTEXT_TOKENS,
        available_headroom_bytes: 3 * BYTES_PER_GB,
        streamable_weight_bytes: 0,
    });
    assert_eq!(tight_dense.format, AstroDecoderStateCacheKvFormat::Int8);
    assert_eq!(
        tight_dense.reason,
        KvFormatSelectionReason::AutoContextPressureInt8
    );

    // Resident MoE 35B-A3B (2.5 GB core + 18.5 GB experts on 24 GB ceiling =
    // 21.5 GB headroom, 3.0 GB post-expert headroom): 16K working context =
    // 0.3125 GB <= 25% (0.75 GB) -> Unquantized.
    let resident_moe = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Auto,
        full_attention_layer_count: 10,
        kv_head_count: 2,
        head_dim: 256,
        native_scalar_bytes: 2,
        target_context_tokens: AUTO_DEFAULT_WORKING_CONTEXT_TOKENS,
        available_headroom_bytes: 21 * BYTES_PER_GB + BYTES_PER_GB / 2,
        streamable_weight_bytes: 18 * BYTES_PER_GB + BYTES_PER_GB / 2,
    });
    assert_eq!(
        resident_moe.format,
        AstroDecoderStateCacheKvFormat::Unquantized
    );
    assert_eq!(
        resident_moe.reason,
        KvFormatSelectionReason::AutoAmpleHeadroom
    );

    // SSD-streaming MoE 35B-A3B on 16 GB ceiling (streamable experts exceed
    // headroom -> effective headroom = 0): Auto selects K8V5 so KV savings
    // protect hot `astro_expert_cache` slots.
    let streaming_moe = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Auto,
        full_attention_layer_count: 10,
        kv_head_count: 2,
        head_dim: 256,
        native_scalar_bytes: 2,
        target_context_tokens: AUTO_DEFAULT_WORKING_CONTEXT_TOKENS,
        available_headroom_bytes: 13 * BYTES_PER_GB,
        streamable_weight_bytes: 18 * BYTES_PER_GB + BYTES_PER_GB / 2,
    });
    assert_eq!(streaming_moe.format, AstroDecoderStateCacheKvFormat::K8V5);
    assert_eq!(
        streaming_moe.reason,
        KvFormatSelectionReason::AutoHighContextPressureK8V5
    );
}

#[test]
fn should_stay_unquantized_below_minimum_context_or_without_supported_layers() {
    use super::AUTO_QUANTIZED_KV_MINIMUM_CONTEXT_TOKENS;

    let below_min_context = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        target_context_tokens: AUTO_QUANTIZED_KV_MINIMUM_CONTEXT_TOKENS - 1,
        available_headroom_bytes: 18 * BYTES_PER_GB,
        streamable_weight_bytes: 18 * BYTES_PER_GB,
        ..high_pressure_inputs(256)
    });
    assert_eq!(
        below_min_context.format,
        AstroDecoderStateCacheKvFormat::Unquantized
    );

    let zero_layers = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        full_attention_layer_count: 0,
        available_headroom_bytes: 0,
        ..high_pressure_inputs(256)
    });
    assert_eq!(
        zero_layers.format,
        AstroDecoderStateCacheKvFormat::Unquantized
    );

    let unsupported_head = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        available_headroom_bytes: 0,
        ..high_pressure_inputs(192)
    });
    assert_eq!(
        unsupported_head.format,
        AstroDecoderStateCacheKvFormat::Unquantized
    );
}

const fn high_pressure_inputs(head_dim: usize) -> KvFormatPolicyInputs {
    KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Auto,
        full_attention_layer_count: 10,
        kv_head_count: 2,
        head_dim,
        native_scalar_bytes: 2,
        target_context_tokens: 262_144,
        available_headroom_bytes: 8 * BYTES_PER_GB,
        streamable_weight_bytes: 0,
    }
}
