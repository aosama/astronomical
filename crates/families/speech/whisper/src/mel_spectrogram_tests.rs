use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;
use transcription_contract::WHISPER_TARGET_SAMPLE_RATE_HERTZ;

use super::{
    WHISPER_FRAMES_PER_CHUNK, WHISPER_N_FFT, WhisperMelFrontend, build_slaney_mel_filterbank,
};

#[test]
fn should_build_non_negative_slaney_mel_filterbanks_for_80_and_128_bins() {
    for num_mel_bins in [80usize, 128usize] {
        let filterbank = build_slaney_mel_filterbank(
            WHISPER_TARGET_SAMPLE_RATE_HERTZ as f64,
            WHISPER_N_FFT,
            num_mel_bins,
        );
        assert_eq!(filterbank.len(), (WHISPER_N_FFT / 2 + 1) * num_mel_bins);
        assert!(
            filterbank
                .iter()
                .all(|weight| weight.is_finite() && *weight >= 0.0)
        );
        // Every mel filter band must capture non-zero energy.
        for mel_index in 0..num_mel_bins {
            let band_sum: f32 = (0..(WHISPER_N_FFT / 2 + 1))
                .map(|bin_index| filterbank[bin_index * num_mel_bins + mel_index])
                .sum();
            assert!(band_sum > 0.0, "mel band {mel_index} had zero total weight");
        }
    }
}

#[test]
#[file_serial]
fn should_compute_normalized_log_mel_features_for_silence_and_sine_tone() {
    let limits = MlxMemoryLimits::new(512 * 1024 * 1024, 128 * 1024 * 1024).expect("limits");
    let runtime = MlxRuntime::initialize(limits).expect("initialize MLX runtime");
    let frontend = WhisperMelFrontend::build(&runtime, 80).expect("build mel frontend");

    // Edge case: silent chunk produces finite features of exact shape [3000, 80].
    let silence_mel = frontend
        .log_mel_spectrogram(&runtime, &[0.0f32; 1600])
        .expect("silence log mel");
    assert_eq!(silence_mel.shape(), &[WHISPER_FRAMES_PER_CHUNK as i32, 80]);

    // Positive case: 1000 Hz tone peaks in the mid-frequency mel band (~bin 25-35).
    let tone_samples: Vec<f32> = (0..16_000)
        .map(|sample_index| {
            let seconds = (sample_index as f64) / f64::from(WHISPER_TARGET_SAMPLE_RATE_HERTZ);
            (2.0 * std::f64::consts::PI * 1000.0 * seconds).sin() as f32
        })
        .collect();
    let tone_mel = frontend
        .log_mel_spectrogram(&runtime, &tone_samples)
        .expect("tone log mel");
    runtime.evaluate_arrays(&[&tone_mel]).expect("evaluate mel");
    let values = runtime
        .array_to_vec_f32(&tone_mel)
        .expect("read mel values");
    assert!(values.iter().all(|value| value.is_finite()));
    // Frame 50 is safely inside the 1-second 1000 Hz tone.
    let frame_50 = &values[50 * 80..51 * 80];
    let peak_bin = frame_50
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(bin, _)| bin)
        .expect("non-empty frame");
    assert!(
        (20..=40).contains(&peak_bin),
        "1000 Hz tone peaked at unexpected mel bin {peak_bin}"
    );
}
