//! Pure-Rust RIFF WAV audio decoder and 16 kHz mono resampler.
//!
//! Whisper expects 16 kHz mono floating-point audio normalized to `[-1.0, 1.0]`.
//! Decoding WAV directly in Rust avoids external native audio libraries and keeps
//! both macOS App Store packaging and Linux builds self-contained.

use thiserror::Error;

/// Whisper's native input sample rate in hertz.
pub const WHISPER_TARGET_SAMPLE_RATE_HERTZ: u32 = 16_000;

const RIFF_HEADER_BYTES: usize = 12;
const CHUNK_HEADER_BYTES: usize = 8;
const MINIMUM_FMT_CHUNK_BYTES: usize = 16;
const WAV_FORMAT_PCM: u16 = 1;
const WAV_FORMAT_IEEE_FLOAT: u16 = 3;
const WAV_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const MINIMUM_EXTENSIBLE_FMT_CHUNK_BYTES: usize = 40;
const MINIMUM_EXTENSIBLE_CB_SIZE: u16 = 22;
const EXTENSIBLE_SUBFORMAT_OFFSET: usize = 24;
/// Standard Microsoft `KSDATAFORMAT_SUBTYPE_*` GUID tail (bytes 2..16 of the 16-byte GUID).
const EXTENSIBLE_KSDATAFORMAT_GUID_TAIL: [u8; 14] = [
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
/// Reject pathological sample rates so resampling cannot allocate unbounded
/// memory when upsampling or downsampling.
const MINIMUM_SAMPLE_RATE_HERTZ: u32 = 4_000;
const MAXIMUM_SAMPLE_RATE_HERTZ: u32 = 384_000;
/// Cap direct resampler output at 1 hour of 16 kHz audio (~230 MB f32) as a
/// defense-in-depth guard against extreme upsampling ratios.
const MAXIMUM_RESAMPLED_SAMPLES: usize = 16_000 * 3_600;
const RESAMPLER_KERNEL_HALF_WIDTH: usize = 12;
const RESAMPLER_KERNEL_LUT_STEPS: usize = 4_096;

/// Mono floating-point audio decoded from a WAV container, before resampling.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedMonoAudio {
    pub samples: Vec<f32>,
    pub sample_rate_hertz: u32,
    pub duration_seconds: f64,
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum WavDecodingError {
    #[error("audio payload is too short to be a RIFF WAV file")]
    TruncatedHeader,
    #[error("audio payload is not a RIFF WAVE file; send a WAV recording")]
    NotWaveContainer,
    #[error("WAV file is missing a format (`fmt `) chunk")]
    MissingFormatChunk,
    #[error("WAV file is missing a sample (`data`) chunk")]
    MissingDataChunk,
    #[error("WAV format chunk is truncated")]
    TruncatedFormatChunk,
    #[error("unsupported WAV sample encoding (format tag {format_tag}, {bits_per_sample}-bit)")]
    UnsupportedSampleFormat {
        format_tag: u16,
        bits_per_sample: u16,
    },
    #[error(
        "WAV file has invalid channel count ({channel_count}) or sample rate ({sample_rate_hertz} Hz)"
    )]
    InvalidAudioGeometry {
        channel_count: u16,
        sample_rate_hertz: u32,
    },
    #[error(
        "WAV file has inconsistent block alignment ({block_align} bytes; expected {expected_block_align} bytes)"
    )]
    InvalidBlockAlign {
        block_align: u16,
        expected_block_align: u16,
    },
    #[error("WAV file contains no audio samples")]
    EmptyAudioData,
}

#[derive(Clone, Copy, Debug)]
struct WavFormatHeader {
    sample_encoding: SampleEncoding,
    channel_count: u16,
    sample_rate_hertz: u32,
}

#[derive(Clone, Copy, Debug)]
enum SampleEncoding {
    PcmU8,
    PcmI16,
    PcmI24,
    PcmI32,
    Float32,
}

impl SampleEncoding {
    const fn bytes_per_sample(self) -> usize {
        match self {
            Self::PcmU8 => 1,
            Self::PcmI16 => 2,
            Self::PcmI24 => 3,
            Self::PcmI32 | Self::Float32 => 4,
        }
    }
}

/// Decodes a RIFF WAVE file into normalized mono `f32` samples in `[-1.0, 1.0]`.
pub fn decode_wav_to_mono_f32(wav_bytes: &[u8]) -> Result<DecodedMonoAudio, WavDecodingError> {
    if wav_bytes.len() < RIFF_HEADER_BYTES {
        return Err(WavDecodingError::TruncatedHeader);
    }
    if &wav_bytes[0..4] != b"RIFF" || &wav_bytes[8..12] != b"WAVE" {
        return Err(WavDecodingError::NotWaveContainer);
    }

    let mut parsed_format: Option<WavFormatHeader> = None;
    let mut data_payload: Option<&[u8]> = None;
    let mut cursor = RIFF_HEADER_BYTES;
    while wav_bytes.len().saturating_sub(cursor) >= CHUNK_HEADER_BYTES {
        let chunk_id = &wav_bytes[cursor..cursor + 4];
        let chunk_size = read_u32_le(wav_bytes, cursor + 4) as usize;
        let payload_start = cursor + CHUNK_HEADER_BYTES;
        let payload_end = payload_start
            .saturating_add(chunk_size)
            .min(wav_bytes.len());
        let chunk_payload = &wav_bytes[payload_start..payload_end];
        if chunk_id == b"fmt " {
            parsed_format = Some(parse_format_chunk(chunk_payload)?);
        } else if chunk_id == b"data" {
            data_payload = Some(chunk_payload);
        }
        // RIFF chunks are word-aligned (padded by 1 byte when chunk_size is odd).
        let padded_size = chunk_size.saturating_add(chunk_size & 1);
        cursor = payload_start.saturating_add(padded_size);
    }

    let format = parsed_format.ok_or(WavDecodingError::MissingFormatChunk)?;
    let raw_samples = data_payload.ok_or(WavDecodingError::MissingDataChunk)?;
    let mono_samples = decode_interleaved_to_mono(raw_samples, format)?;
    let duration_seconds = mono_samples.len() as f64 / f64::from(format.sample_rate_hertz);
    Ok(DecodedMonoAudio {
        samples: mono_samples,
        sample_rate_hertz: format.sample_rate_hertz,
        duration_seconds,
    })
}

fn parse_format_chunk(chunk_payload: &[u8]) -> Result<WavFormatHeader, WavDecodingError> {
    if chunk_payload.len() < MINIMUM_FMT_CHUNK_BYTES {
        return Err(WavDecodingError::TruncatedFormatChunk);
    }
    let raw_format_tag = read_u16_le(chunk_payload, 0);
    let channel_count = read_u16_le(chunk_payload, 2);
    let sample_rate_hertz = read_u32_le(chunk_payload, 4);
    let block_align = read_u16_le(chunk_payload, 12);
    let bits_per_sample = read_u16_le(chunk_payload, 14);
    if channel_count == 0
        || !(MINIMUM_SAMPLE_RATE_HERTZ..=MAXIMUM_SAMPLE_RATE_HERTZ).contains(&sample_rate_hertz)
    {
        return Err(WavDecodingError::InvalidAudioGeometry {
            channel_count,
            sample_rate_hertz,
        });
    }
    let effective_format_tag =
        resolve_effective_format_tag(chunk_payload, raw_format_tag, bits_per_sample)?;
    let sample_encoding = match (effective_format_tag, bits_per_sample) {
        (WAV_FORMAT_PCM, 8) => SampleEncoding::PcmU8,
        (WAV_FORMAT_PCM, 16) => SampleEncoding::PcmI16,
        (WAV_FORMAT_PCM, 24) => SampleEncoding::PcmI24,
        (WAV_FORMAT_PCM, 32) => SampleEncoding::PcmI32,
        (WAV_FORMAT_IEEE_FLOAT, 32) => SampleEncoding::Float32,
        _ => {
            return Err(WavDecodingError::UnsupportedSampleFormat {
                format_tag: effective_format_tag,
                bits_per_sample,
            });
        }
    };
    let expected_block_align = channel_count
        .checked_mul(sample_encoding.bytes_per_sample() as u16)
        .ok_or(WavDecodingError::InvalidAudioGeometry {
            channel_count,
            sample_rate_hertz,
        })?;
    if block_align != expected_block_align {
        return Err(WavDecodingError::InvalidBlockAlign {
            block_align,
            expected_block_align,
        });
    }
    Ok(WavFormatHeader {
        sample_encoding,
        channel_count,
        sample_rate_hertz,
    })
}

fn resolve_effective_format_tag(
    chunk_payload: &[u8],
    raw_format_tag: u16,
    bits_per_sample: u16,
) -> Result<u16, WavDecodingError> {
    if raw_format_tag != WAV_FORMAT_EXTENSIBLE {
        return Ok(raw_format_tag);
    }
    if chunk_payload.len() < MINIMUM_EXTENSIBLE_FMT_CHUNK_BYTES {
        return Err(WavDecodingError::TruncatedFormatChunk);
    }
    let extension_size = read_u16_le(chunk_payload, 16);
    if extension_size < MINIMUM_EXTENSIBLE_CB_SIZE {
        return Err(WavDecodingError::TruncatedFormatChunk);
    }
    // Verify the remaining 14 bytes of the 16-byte SubFormat GUID match the
    // standard KSDATAFORMAT_SUBTYPE_* template so non-PCM/non-float custom
    // GUIDs sharing the first two bytes are rejected.
    let guid_tail =
        &chunk_payload[EXTENSIBLE_SUBFORMAT_OFFSET + 2..MINIMUM_EXTENSIBLE_FMT_CHUNK_BYTES];
    if guid_tail != EXTENSIBLE_KSDATAFORMAT_GUID_TAIL {
        return Err(WavDecodingError::UnsupportedSampleFormat {
            format_tag: raw_format_tag,
            bits_per_sample,
        });
    }
    Ok(read_u16_le(chunk_payload, EXTENSIBLE_SUBFORMAT_OFFSET))
}

fn decode_interleaved_to_mono(
    raw_samples: &[u8],
    format: WavFormatHeader,
) -> Result<Vec<f32>, WavDecodingError> {
    let bytes_per_sample = format.sample_encoding.bytes_per_sample();
    let channels = usize::from(format.channel_count);
    let bytes_per_frame = bytes_per_sample * channels;
    let frame_count = raw_samples.len() / bytes_per_frame;
    if frame_count == 0 {
        return Err(WavDecodingError::EmptyAudioData);
    }
    let inverse_channels = 1.0 / (channels as f32);
    let mut mono_samples = Vec::with_capacity(frame_count);
    for frame_index in 0..frame_count {
        let frame_offset = frame_index * bytes_per_frame;
        let mut channel_sum = 0.0f32;
        for channel_index in 0..channels {
            let sample_offset = frame_offset + channel_index * bytes_per_sample;
            channel_sum += decode_single_sample(
                &raw_samples[sample_offset..sample_offset + bytes_per_sample],
                format.sample_encoding,
            );
        }
        mono_samples.push((channel_sum * inverse_channels).clamp(-1.0, 1.0));
    }
    Ok(mono_samples)
}

fn decode_single_sample(sample_bytes: &[u8], encoding: SampleEncoding) -> f32 {
    match encoding {
        SampleEncoding::PcmU8 => (f32::from(sample_bytes[0]) - 128.0) / 128.0,
        SampleEncoding::PcmI16 => {
            f32::from(i16::from_le_bytes([sample_bytes[0], sample_bytes[1]])) / 32_768.0
        }
        SampleEncoding::PcmI24 => {
            let sign_byte = if sample_bytes[2] & 0x80 != 0 {
                0xFF
            } else {
                0x00
            };
            let extended =
                i32::from_le_bytes([sample_bytes[0], sample_bytes[1], sample_bytes[2], sign_byte]);
            (extended as f32) / 8_388_608.0
        }
        SampleEncoding::PcmI32 => {
            let raw_sample = i32::from_le_bytes([
                sample_bytes[0],
                sample_bytes[1],
                sample_bytes[2],
                sample_bytes[3],
            ]);
            (raw_sample as f32) / 2_147_483_648.0
        }
        SampleEncoding::Float32 => {
            let raw_sample = f32::from_le_bytes([
                sample_bytes[0],
                sample_bytes[1],
                sample_bytes[2],
                sample_bytes[3],
            ]);
            if raw_sample.is_finite() {
                raw_sample
            } else {
                0.0
            }
        }
    }
}

/// Resamples mono audio to Whisper's 16 kHz rate.
#[must_use]
pub fn resample_mono_to_16khz(samples: &[f32], source_sample_rate_hertz: u32) -> Vec<f32> {
    resample_mono_audio(
        samples,
        source_sample_rate_hertz,
        WHISPER_TARGET_SAMPLE_RATE_HERTZ,
    )
}

/// Resamples mono audio from `source_sample_rate_hertz` to
/// `target_sample_rate_hertz` using a Hann-windowed sinc filter so high
/// frequencies do not alias into lower speech bands when downsampling.
#[must_use]
pub fn resample_mono_audio(
    samples: &[f32],
    source_sample_rate_hertz: u32,
    target_sample_rate_hertz: u32,
) -> Vec<f32> {
    if samples.is_empty() || source_sample_rate_hertz == 0 || target_sample_rate_hertz == 0 {
        return Vec::new();
    }
    if source_sample_rate_hertz == target_sample_rate_hertz {
        return samples.to_vec();
    }
    let kernel_lut = resampler_kernel_lut();
    let rate_ratio = f64::from(target_sample_rate_hertz) / f64::from(source_sample_rate_hertz);
    let output_length = (((samples.len() as f64) * rate_ratio).round().max(1.0) as usize)
        .min(MAXIMUM_RESAMPLED_SAMPLES);
    let cutoff = rate_ratio.min(1.0);
    let support_radius = (RESAMPLER_KERNEL_HALF_WIDTH as f64) / cutoff;
    let inverse_support_radius = 1.0 / support_radius;
    let mut resampled = Vec::with_capacity(output_length);
    for output_index in 0..output_length {
        let source_position = (output_index as f64) / rate_ratio;
        let sample_value = evaluate_resampler_taps(
            samples,
            source_position,
            support_radius,
            inverse_support_radius,
            kernel_lut,
        );
        resampled.push(sample_value.clamp(-1.0, 1.0));
    }
    resampled
}

/// Evaluates the Hann-windowed sinc convolution at `source_position` using the
/// precomputed kernel LUT so resampling avoids millions of inner-loop `sin`/`cos`
/// calls on multi-minute recordings.
fn evaluate_resampler_taps(
    samples: &[f32],
    source_position: f64,
    support_radius: f64,
    inverse_support_radius: f64,
    kernel_lut: &[f32; RESAMPLER_KERNEL_LUT_STEPS + 1],
) -> f32 {
    let first_tap = ((source_position - support_radius).ceil() as i64).max(0) as usize;
    let last_tap =
        ((source_position + support_radius).floor() as i64).min((samples.len() as i64) - 1);
    if last_tap < first_tap as i64 {
        return 0.0;
    }
    let lut_scale = RESAMPLER_KERNEL_LUT_STEPS as f64;
    let mut weighted_sum = 0.0f64;
    let mut weight_total = 0.0f64;
    for (tap_index, &sample) in samples
        .iter()
        .enumerate()
        .take((last_tap as usize) + 1)
        .skip(first_tap)
    {
        let normalized_distance =
            (source_position - (tap_index as f64)).abs() * inverse_support_radius;
        if normalized_distance >= 1.0 {
            continue;
        }
        let scaled_position = normalized_distance * lut_scale;
        let lut_index = (scaled_position as usize).min(RESAMPLER_KERNEL_LUT_STEPS - 1);
        let fraction = scaled_position - (lut_index as f64);
        let lower_weight = f64::from(kernel_lut[lut_index]);
        let upper_weight = f64::from(kernel_lut[lut_index + 1]);
        let tap_weight = lower_weight + (upper_weight - lower_weight) * fraction;
        weighted_sum += f64::from(sample) * tap_weight;
        weight_total += tap_weight;
    }
    if weight_total > 0.0 {
        (weighted_sum / weight_total) as f32
    } else {
        0.0
    }
}

/// Precomputed symmetric Hann-windowed sinc kernel over `u in [0.0, 1.0]` where
/// `u = |distance| / support_radius`. Because `distance * cutoff` simplifies to
/// `u * RESAMPLER_KERNEL_HALF_WIDTH`, one table serves every sample-rate ratio.
fn resampler_kernel_lut() -> &'static [f32; RESAMPLER_KERNEL_LUT_STEPS + 1] {
    static KERNEL_LUT: std::sync::OnceLock<[f32; RESAMPLER_KERNEL_LUT_STEPS + 1]> =
        std::sync::OnceLock::new();
    KERNEL_LUT.get_or_init(|| {
        let mut table = [0.0f32; RESAMPLER_KERNEL_LUT_STEPS + 1];
        for (step_index, entry) in table.iter_mut().enumerate() {
            let normalized_distance = (step_index as f64) / (RESAMPLER_KERNEL_LUT_STEPS as f64);
            let hann = 0.5 * (1.0 + (std::f64::consts::PI * normalized_distance).cos());
            let sinc_argument =
                std::f64::consts::PI * normalized_distance * (RESAMPLER_KERNEL_HALF_WIDTH as f64);
            let sinc = if sinc_argument.abs() < 1e-12 {
                1.0
            } else {
                sinc_argument.sin() / sinc_argument
            };
            *entry = (hann * sinc) as f32;
        }
        table
    })
}

fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[cfg(test)]
#[path = "wav_decoder_tests.rs"]
mod tests;
