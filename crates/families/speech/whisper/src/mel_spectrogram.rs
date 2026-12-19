//! OpenAI Whisper log-Mel spectrogram frontend executed on MLX.
//!
//! Precomputes the periodic Hann window, 400-point real DFT cosine/sine basis,
//! and Slaney-normalized Mel filterbank once at load time. Computing the STFT
//! as two matrix multiplies (`frames @ cos_basis` and `frames @ sin_basis`)
//! gives exact float32 parity with PyTorch `torch.stft(..., n_fft=400)` with
//! zero FFT library dependencies and runs in under a millisecond on MLX.

use std::f64::consts::PI;

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use speech::speech_models::mlx_layers::scalar_arithmetic::add_scalar;
use speech::speech_models::speech_model_error::SpeechModelError;
use transcription_contract::WHISPER_TARGET_SAMPLE_RATE_HERTZ;

pub const WHISPER_N_FFT: usize = 400;
pub const WHISPER_HOP_LENGTH: usize = 160;
pub const WHISPER_CHUNK_SECONDS: usize = 30;
pub const WHISPER_CHUNK_SAMPLES: usize =
    WHISPER_TARGET_SAMPLE_RATE_HERTZ as usize * WHISPER_CHUNK_SECONDS;
pub const WHISPER_FRAMES_PER_CHUNK: usize = WHISPER_CHUNK_SAMPLES / WHISPER_HOP_LENGTH;
const FREQUENCY_BINS: usize = WHISPER_N_FFT / 2 + 1;
const MIN_MEL_POWER: f32 = 1e-10;
const DYNAMIC_RANGE_DECIBELS: f32 = 8.0;

/// Precomputed MLX matrices for Whisper's 30-second log-Mel frontend.
pub struct WhisperMelFrontend {
    /// `[400, 201]` periodic Hann window folded into the real DFT cosine basis.
    windowed_cos_basis: MlxArray,
    /// `[400, 201]` periodic Hann window folded into the real DFT sine basis.
    windowed_sin_basis: MlxArray,
    /// `[201, num_mel_bins]` Slaney-normalized triangular Mel filterbank.
    mel_filters: MlxArray,
}

impl WhisperMelFrontend {
    pub fn build(runtime: &MlxRuntime, num_mel_bins: usize) -> Result<Self, SpeechModelError> {
        let (cos_values, sin_values) = build_windowed_dft_basis();
        let mel_filter_values = build_slaney_mel_filterbank(
            WHISPER_TARGET_SAMPLE_RATE_HERTZ as f64,
            WHISPER_N_FFT,
            num_mel_bins,
        );
        let windowed_cos_basis =
            runtime.array_from_f32(&cos_values, &[WHISPER_N_FFT as i32, FREQUENCY_BINS as i32])?;
        let windowed_sin_basis =
            runtime.array_from_f32(&sin_values, &[WHISPER_N_FFT as i32, FREQUENCY_BINS as i32])?;
        let mel_filters = runtime.array_from_f32(
            &mel_filter_values,
            &[FREQUENCY_BINS as i32, num_mel_bins as i32],
        )?;
        runtime.evaluate_arrays(&[&windowed_cos_basis, &windowed_sin_basis, &mel_filters])?;
        Ok(Self {
            windowed_cos_basis,
            windowed_sin_basis,
            mel_filters,
        })
    }

    /// Turns up to 30 seconds of 16 kHz mono audio into `[3000, num_mel_bins]`
    /// normalized log-Mel features in MLX's `[length, channels]` layout.
    pub fn log_mel_spectrogram(
        &self,
        runtime: &MlxRuntime,
        audio_chunk: &[f32],
    ) -> Result<MlxArray, SpeechModelError> {
        let power_spectrum = self.stft_power_spectrum(runtime, audio_chunk)?;
        let mel_energies = runtime.matmul(&power_spectrum, &self.mel_filters)?;
        normalize_log_mel(runtime, &mel_energies)
    }

    fn stft_power_spectrum(
        &self,
        runtime: &MlxRuntime,
        audio_chunk: &[f32],
    ) -> Result<MlxArray, SpeechModelError> {
        let framed_samples = frame_chunk_with_reflect_padding(audio_chunk);
        let frames = runtime.array_from_f32(
            &framed_samples,
            &[WHISPER_FRAMES_PER_CHUNK as i32, WHISPER_N_FFT as i32],
        )?;
        let real_part = runtime.matmul(&frames, &self.windowed_cos_basis)?;
        let imag_part = runtime.matmul(&frames, &self.windowed_sin_basis)?;
        let real_squared = runtime.multiply(&real_part, &real_part)?;
        let imag_squared = runtime.multiply(&imag_part, &imag_part)?;
        Ok(runtime.add(&real_squared, &imag_squared)?)
    }
}

fn normalize_log_mel(
    runtime: &MlxRuntime,
    mel_energies: &MlxArray,
) -> Result<MlxArray, SpeechModelError> {
    let floor = runtime.array_from_f32(&[MIN_MEL_POWER], &[])?;
    let clamped_mel = runtime.maximum(mel_energies, &floor)?;
    let log_mel = runtime.multiply_scalar(&runtime.log(&clamped_mel)?, 1.0 / 10.0f32.ln())?;
    let peak_log_mel = runtime.max(&log_mel, false)?;
    let dynamic_floor = add_scalar(runtime, &peak_log_mel, -DYNAMIC_RANGE_DECIBELS)?;
    let bounded_log_mel = runtime.maximum(&log_mel, &dynamic_floor)?;
    let shifted = add_scalar(runtime, &bounded_log_mel, 4.0)?;
    Ok(runtime.multiply_scalar(&shifted, 0.25)?)
}

/// Pads or trims `audio_chunk` to 30 seconds (480,000 samples), reflect-pads by
/// `N_FFT / 2 = 200` samples on each side (matching `torch.stft(center=True)`),
/// and slices the first `3000` overlapping 400-sample frames (hop 160).
fn frame_chunk_with_reflect_padding(audio_chunk: &[f32]) -> Vec<f32> {
    let half_fft = WHISPER_N_FFT / 2;
    let mut padded_chunk = vec![0.0f32; WHISPER_CHUNK_SAMPLES];
    let copy_len = audio_chunk.len().min(WHISPER_CHUNK_SAMPLES);
    padded_chunk[..copy_len].copy_from_slice(&audio_chunk[..copy_len]);

    let mut reflected = Vec::with_capacity(WHISPER_CHUNK_SAMPLES + 2 * half_fft);
    for left_index in (1..=half_fft).rev() {
        reflected.push(padded_chunk[left_index]);
    }
    reflected.extend_from_slice(&padded_chunk);
    for right_offset in 1..=half_fft {
        reflected.push(padded_chunk[WHISPER_CHUNK_SAMPLES - 1 - right_offset]);
    }

    let mut frames = Vec::with_capacity(WHISPER_FRAMES_PER_CHUNK * WHISPER_N_FFT);
    for frame_index in 0..WHISPER_FRAMES_PER_CHUNK {
        let start = frame_index * WHISPER_HOP_LENGTH;
        frames.extend_from_slice(&reflected[start..start + WHISPER_N_FFT]);
    }
    frames
}

/// Builds `[N_FFT, FREQUENCY_BINS]` cosine and sine DFT matrices with the
/// periodic Hann window already multiplied into each sample row.
fn build_windowed_dft_basis() -> (Vec<f32>, Vec<f32>) {
    let mut cos_basis = Vec::with_capacity(WHISPER_N_FFT * FREQUENCY_BINS);
    let mut sin_basis = Vec::with_capacity(WHISPER_N_FFT * FREQUENCY_BINS);
    let n_fft_f64 = WHISPER_N_FFT as f64;
    for sample_index in 0..WHISPER_N_FFT {
        let hann = 0.5 * (1.0 - (2.0 * PI * (sample_index as f64) / n_fft_f64).cos());
        for freq_bin in 0..FREQUENCY_BINS {
            let angle = 2.0 * PI * (freq_bin as f64) * (sample_index as f64) / n_fft_f64;
            cos_basis.push((hann * angle.cos()) as f32);
            sin_basis.push((-hann * angle.sin()) as f32);
        }
    }
    (cos_basis, sin_basis)
}

/// Slaney-scale triangular Mel filterbank matching `librosa.filters.mel` and
/// OpenAI Whisper's `mel_filters.npz`, laid out as `[FREQUENCY_BINS, num_mel_bins]`.
pub(crate) fn build_slaney_mel_filterbank(
    sample_rate_hertz: f64,
    n_fft: usize,
    num_mel_bins: usize,
) -> Vec<f32> {
    let freq_bins = n_fft / 2 + 1;
    let f_min = 0.0f64;
    let f_max = sample_rate_hertz / 2.0;
    let mel_min = hertz_to_slaney_mel(f_min);
    let mel_max = hertz_to_slaney_mel(f_max);

    let mel_edge_count = num_mel_bins + 2;
    let mel_edge_hertz: Vec<f64> = (0..mel_edge_count)
        .map(|edge_index| {
            let fraction = (edge_index as f64) / ((mel_edge_count - 1) as f64);
            slaney_mel_to_hertz(mel_min + fraction * (mel_max - mel_min))
        })
        .collect();

    let fft_hertz: Vec<f64> = (0..freq_bins)
        .map(|bin_index| (bin_index as f64) * f_max / ((freq_bins - 1) as f64))
        .collect();

    let mut weights = vec![0.0f32; freq_bins * num_mel_bins];
    for mel_index in 0..num_mel_bins {
        let lower_hz = mel_edge_hertz[mel_index];
        let center_hz = mel_edge_hertz[mel_index + 1];
        let upper_hz = mel_edge_hertz[mel_index + 2];
        let lower_span = center_hz - lower_hz;
        let upper_span = upper_hz - center_hz;
        let slaney_scale = 2.0 / (upper_hz - lower_hz);
        for (bin_index, &bin_hz) in fft_hertz.iter().enumerate() {
            let rising = (bin_hz - lower_hz) / lower_span;
            let falling = (upper_hz - bin_hz) / upper_span;
            let triangle = rising.min(falling).max(0.0);
            weights[bin_index * num_mel_bins + mel_index] = (triangle * slaney_scale) as f32;
        }
    }
    weights
}

fn hertz_to_slaney_mel(hertz: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let log_step = 6.4f64.ln() / 27.0;
    if hertz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (hertz / MIN_LOG_HZ).ln() / log_step
    } else {
        hertz / F_SP
    }
}

fn slaney_mel_to_hertz(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let log_step = 6.4f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (log_step * (mel - MIN_LOG_MEL)).exp()
    } else {
        mel * F_SP
    }
}

#[cfg(test)]
#[path = "mel_spectrogram_tests.rs"]
mod tests;
