use super::{
    WHISPER_TARGET_SAMPLE_RATE_HERTZ, WavDecodingError, decode_wav_to_mono_f32,
    resample_mono_to_16khz,
};

fn build_wav(
    format_tag: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    data: &[u8],
) -> Vec<u8> {
    let bytes_per_sample = bits_per_sample / 8;
    let block_align = channels * bytes_per_sample;
    let byte_rate = sample_rate * u32::from(block_align);
    let riff_size = (36 + data.len()) as u32;
    let mut wav = Vec::with_capacity(44 + data.len());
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
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(data);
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
