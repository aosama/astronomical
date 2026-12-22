use super::{
    WHISPER_TARGET_SAMPLE_RATE_HERTZ, WavDecodingError, decode_wav_to_mono_f32,
    resample_mono_to_16khz,
};

fn build_wav(
    format_tag: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    pcm_bytes: &[u8],
) -> Vec<u8> {
    let bytes_per_sample = bits_per_sample / 8;
    let block_align = channels * bytes_per_sample;
    let byte_rate = sample_rate * u32::from(block_align);
    let riff_size = (36 + pcm_bytes.len()) as u32;
    let mut wav = Vec::with_capacity(44 + pcm_bytes.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&format_tag.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bits_per_sample.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(pcm_bytes.len() as u32).to_le_bytes());
    wav.extend_from_slice(pcm_bytes);
    wav
}

#[test]
fn should_decode_16bit_mono_and_stereo_wav_and_downmix_channels() {
    let mut stereo_pcm = Vec::new();
    // Frame 0: left=+16384 (0.5), right=-16384 (-0.5) -> mono 0.0
    stereo_pcm.extend_from_slice(&16_384i16.to_le_bytes());
    stereo_pcm.extend_from_slice(&(-16_384i16).to_le_bytes());
    // Frame 1: left=+16384 (0.5), right=+16384 (0.5) -> mono 0.5
    stereo_pcm.extend_from_slice(&16_384i16.to_le_bytes());
    stereo_pcm.extend_from_slice(&16_384i16.to_le_bytes());
    let wav = build_wav(1, 2, 16_000, 16, &stereo_pcm);

    let decoded = decode_wav_to_mono_f32(&wav).expect("decode stereo 16-bit WAV");
    assert_eq!(decoded.sample_rate_hertz, 16_000);
    assert_eq!(decoded.samples.len(), 2);
    assert!(decoded.samples[0].abs() < 1e-6);
    assert!((decoded.samples[1] - 0.5).abs() < 1e-4);
}

#[test]
fn should_decode_ieee_float32_wav_and_skip_extra_metadata_chunks() {
    let mut float_data = Vec::new();
    float_data.extend_from_slice(&0.25f32.to_le_bytes());
    float_data.extend_from_slice(&(-0.75f32).to_le_bytes());
    // Build WAV with a JUNK chunk of odd length (3 bytes -> padded to 4) before data.
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&0u32.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"JUNK");
    wav.extend_from_slice(&3u32.to_le_bytes());
    wav.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0x00]);
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&3u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&48_000u32.to_le_bytes());
    wav.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&32u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(float_data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&float_data);

    let decoded = decode_wav_to_mono_f32(&wav).expect("decode float32 WAV with JUNK");
    assert_eq!(decoded.sample_rate_hertz, 48_000);
    assert_eq!(decoded.samples, vec![0.25, -0.75]);
}

#[test]
fn should_reject_truncated_non_wave_unsupported_and_empty_audio() {
    assert_eq!(
        decode_wav_to_mono_f32(&[0u8; 4]),
        Err(WavDecodingError::TruncatedHeader)
    );
    assert_eq!(
        decode_wav_to_mono_f32(b"OggS0123456789abcdef"),
        Err(WavDecodingError::NotWaveContainer)
    );
    let unsupported_adpcm = build_wav(2, 1, 16_000, 4, &[0u8; 16]);
    assert_eq!(
        decode_wav_to_mono_f32(&unsupported_adpcm),
        Err(WavDecodingError::UnsupportedSampleFormat {
            format_tag: 2,
            bits_per_sample: 4,
        })
    );
    let empty_wav = build_wav(1, 1, 16_000, 16, &[]);
    assert_eq!(
        decode_wav_to_mono_f32(&empty_wav),
        Err(WavDecodingError::EmptyAudioData)
    );
}

#[test]
fn should_resample_48khz_sine_wave_to_16khz_preserving_frequency() {
    let source_rate = 48_000u32;
    let tone_hertz = 440.0f64;
    let source_samples: Vec<f32> = (0..4_800)
        .map(|sample_index| {
            let seconds = (sample_index as f64) / f64::from(source_rate);
            (2.0 * std::f64::consts::PI * tone_hertz * seconds).sin() as f32
        })
        .collect();
    let resampled = resample_mono_to_16khz(&source_samples, source_rate);
    assert_eq!(resampled.len(), 1_600);
    // Check interior samples away from boundary window effects.
    let mut max_error = 0.0f32;
    for (sample_index, &sample) in resampled.iter().enumerate().take(1_560).skip(40) {
        let seconds = (sample_index as f64) / f64::from(WHISPER_TARGET_SAMPLE_RATE_HERTZ);
        let expected = (2.0 * std::f64::consts::PI * tone_hertz * seconds).sin() as f32;
        max_error = max_error.max((sample - expected).abs());
    }
    assert!(
        max_error < 0.01,
        "resampled 440 Hz tone drifted by {max_error}"
    );
    // Identity fast-path for 16 kHz.
    let identity = resample_mono_to_16khz(&resampled, WHISPER_TARGET_SAMPLE_RATE_HERTZ);
    assert_eq!(identity, resampled);
}

fn build_extensible_wav(
    subformat_tag: u16,
    guid_tail: [u8; 14],
    channels: u16,
    bits_per_sample: u16,
    block_align: u16,
    cb_size: u16,
    data: &[u8],
) -> Vec<u8> {
    let mut fmt_chunk = Vec::with_capacity(40);
    fmt_chunk.extend_from_slice(&0xFFFEu16.to_le_bytes());
    fmt_chunk.extend_from_slice(&channels.to_le_bytes());
    fmt_chunk.extend_from_slice(&16_000u32.to_le_bytes());
    fmt_chunk.extend_from_slice(&(16_000u32 * u32::from(block_align)).to_le_bytes());
    fmt_chunk.extend_from_slice(&block_align.to_le_bytes());
    fmt_chunk.extend_from_slice(&bits_per_sample.to_le_bytes());
    fmt_chunk.extend_from_slice(&cb_size.to_le_bytes());
    fmt_chunk.extend_from_slice(&bits_per_sample.to_le_bytes());
    fmt_chunk.extend_from_slice(&0u32.to_le_bytes());
    fmt_chunk.extend_from_slice(&subformat_tag.to_le_bytes());
    fmt_chunk.extend_from_slice(&guid_tail);

    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((12 + fmt_chunk.len() + 8 + data.len()) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&(fmt_chunk.len() as u32).to_le_bytes());
    wav.extend_from_slice(&fmt_chunk);
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(data);
    wav
}

#[test]
fn should_validate_wave_format_extensible_guid_and_block_align() {
    let valid_guid_tail = [
        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];
    let sample_bytes = 16_384i16.to_le_bytes();
    let valid_extensible = build_extensible_wav(1, valid_guid_tail, 1, 16, 2, 22, &sample_bytes);
    let decoded = decode_wav_to_mono_f32(&valid_extensible).expect("decode valid extensible WAV");
    assert_eq!(decoded.samples.len(), 1);
    assert!((decoded.samples[0] - 0.5).abs() < 1e-4);

    // Negative: non-standard GUID tail with PCM prefix bytes must be rejected.
    let mut custom_guid_tail = valid_guid_tail;
    custom_guid_tail[13] = 0xFF;
    let bad_guid = build_extensible_wav(1, custom_guid_tail, 1, 16, 2, 22, &sample_bytes);
    assert_eq!(
        decode_wav_to_mono_f32(&bad_guid),
        Err(WavDecodingError::UnsupportedSampleFormat {
            format_tag: 0xFFFE,
            bits_per_sample: 16,
        })
    );

    // Negative: truncated extensible cbSize must be rejected.
    let truncated_cb = build_extensible_wav(1, valid_guid_tail, 1, 16, 2, 10, &sample_bytes);
    assert_eq!(
        decode_wav_to_mono_f32(&truncated_cb),
        Err(WavDecodingError::TruncatedFormatChunk)
    );

    // Negative: mismatched block_align must be rejected.
    let bad_align = build_extensible_wav(1, valid_guid_tail, 1, 16, 4, 22, &sample_bytes);
    assert_eq!(
        decode_wav_to_mono_f32(&bad_align),
        Err(WavDecodingError::InvalidBlockAlign {
            block_align: 4,
            expected_block_align: 2,
        })
    );
}

#[test]
fn should_support_general_target_sample_rates_and_reject_zero_rates() {
    assert!(super::resample_mono_audio(&[0.5, -0.5], 0, 16_000).is_empty());
    assert!(super::resample_mono_audio(&[0.5, -0.5], 16_000, 0).is_empty());
    let upsampled = super::resample_mono_audio(&[0.0, 0.5, 0.0, -0.5], 8_000, 16_000);
    assert_eq!(upsampled.len(), 8);
}

#[test]
fn should_decode_u8_i24_i32_and_non_finite_float_and_reject_pathological_sample_rates() {
    // Positive: 8-bit unsigned PCM (128 = 0.0, 192 = +0.5).
    let pcm_u8 = build_wav(1, 1, 16_000, 8, &[128, 192]);
    let decoded_u8 = decode_wav_to_mono_f32(&pcm_u8).expect("decode 8-bit PCM");
    assert!((decoded_u8.samples[0]).abs() < 1e-6);
    assert!((decoded_u8.samples[1] - 0.5).abs() < 1e-4);

    // Positive: 24-bit signed PCM including negative sign extension (-4_194_304 = -0.5).
    let neg_half_i24 = (-4_194_304i32).to_le_bytes();
    let pcm_i24 = build_wav(1, 1, 16_000, 24, &neg_half_i24[..3]);
    let decoded_i24 = decode_wav_to_mono_f32(&pcm_i24).expect("decode 24-bit PCM");
    assert!((decoded_i24.samples[0] + 0.5).abs() < 1e-4);

    // Positive: 32-bit signed PCM.
    let pcm_i32 = build_wav(1, 1, 16_000, 32, &1_073_741_824i32.to_le_bytes());
    let decoded_i32 = decode_wav_to_mono_f32(&pcm_i32).expect("decode 32-bit PCM");
    assert!((decoded_i32.samples[0] - 0.5).abs() < 1e-4);

    // Edge: NaN and Inf IEEE float samples normalize safely to 0.0.
    let mut non_finite_bytes = Vec::new();
    non_finite_bytes.extend_from_slice(&f32::NAN.to_le_bytes());
    non_finite_bytes.extend_from_slice(&f32::INFINITY.to_le_bytes());
    let non_finite_wav = build_wav(3, 1, 16_000, 32, &non_finite_bytes);
    let decoded_non_finite =
        decode_wav_to_mono_f32(&non_finite_wav).expect("decode non-finite float32");
    assert_eq!(decoded_non_finite.samples, vec![0.0, 0.0]);

    // Negative & boundary: reject sub-4kHz rates (prevents unbounded upsampling OOM) and accept 4 kHz.
    let one_hz_wav = build_wav(1, 1, 1, 16, &[0, 0]);
    assert_eq!(
        decode_wav_to_mono_f32(&one_hz_wav),
        Err(WavDecodingError::InvalidAudioGeometry {
            channel_count: 1,
            sample_rate_hertz: 1,
        })
    );
    let below_min_wav = build_wav(1, 1, 3_999, 16, &[0, 0]);
    assert_eq!(
        decode_wav_to_mono_f32(&below_min_wav),
        Err(WavDecodingError::InvalidAudioGeometry {
            channel_count: 1,
            sample_rate_hertz: 3_999,
        })
    );
    let min_rate_wav = build_wav(1, 1, 4_000, 16, &[0, 0]);
    assert!(decode_wav_to_mono_f32(&min_rate_wav).is_ok());
}
