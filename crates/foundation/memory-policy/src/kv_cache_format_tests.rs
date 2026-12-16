use super::{
    AstroDecoderStateCacheKvFormat, AstroDecoderStateCacheKvMode, KvFormatPolicyInputs,
    KvFormatSelectionReason, select_astro_decoder_state_cache_kv_format,
};

const GIB: u64 = 1_073_741_824;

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
        available_headroom_bytes: 2 * GIB,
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

    // 64K context on dense 27B (64 KiB/token = 4 GiB unquantized) with 12 GiB
    // headroom -> exceeds 25% (3 GiB) unquantized budget, fits 35% (4.2 GiB)
    // INT8 budget (2.06 GiB) -> selects INT8.
    let medium_pressure = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Auto,
        full_attention_layer_count: 16,
        kv_head_count: 4,
        head_dim: 256,
        native_scalar_bytes: 2,
        target_context_tokens: 65_536,
        available_headroom_bytes: 12 * GIB,
        streamable_weight_bytes: 0,
    });
    assert_eq!(medium_pressure.format, AstroDecoderStateCacheKvFormat::Int8);
    assert_eq!(
        medium_pressure.reason,
        KvFormatSelectionReason::AutoContextPressureInt8
    );

    // 256K context with 12 GiB headroom -> INT8 (8.25 GiB) exceeds 35% (4.2 GiB)
    // -> steps down to K8V5, NEVER auto-selecting KV4.
    let high_pressure = select_astro_decoder_state_cache_kv_format(KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Auto,
        full_attention_layer_count: 16,
        kv_head_count: 4,
        head_dim: 256,
        native_scalar_bytes: 2,
        target_context_tokens: 262_144,
        available_headroom_bytes: 12 * GIB,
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

const fn high_pressure_inputs(head_dim: usize) -> KvFormatPolicyInputs {
    KvFormatPolicyInputs {
        configured_mode: AstroDecoderStateCacheKvMode::Auto,
        full_attention_layer_count: 10,
        kv_head_count: 2,
        head_dim,
        native_scalar_bytes: 2,
        target_context_tokens: 262_144,
        available_headroom_bytes: 8 * GIB,
        streamable_weight_bytes: 0,
    }
}
