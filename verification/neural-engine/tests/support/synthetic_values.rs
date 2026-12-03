//! Deterministic synthetic inputs for the graph probes, so every run of a probe
//! sees the same values and a changed figure means a changed program.

use neural_engine::weights::half_precision::f32_to_f16_bits;

/// xorshift64*: a uniform sample in `[0, 1)` from a 64-bit state.
pub(crate) fn next_unit_sample(generator_state: &mut u64) -> f32 {
    *generator_state ^= *generator_state >> 12;
    *generator_state ^= *generator_state << 25;
    *generator_state ^= *generator_state >> 27;
    let scrambled = generator_state.wrapping_mul(0x2545_f491_4f6c_dd1d);
    (scrambled >> 40) as f32 / (1_u64 << 24) as f32
}

/// `count` fp16 values uniform in `[−spread, spread]`, seeded by `seed`.
pub(crate) fn synthetic_fp16_values(count: usize, spread: f32, seed: u64) -> Vec<u16> {
    // A zero state would stay zero forever, so the low bit is forced on.
    let mut generator_state = seed.wrapping_mul(0x9e37_79b9) | 1;
    let mut fp16_values = Vec::with_capacity(count);
    for _ in 0..count {
        let unit_sample = next_unit_sample(&mut generator_state);
        fp16_values.push(f32_to_f16_bits(spread * (2.0 * unit_sample - 1.0)));
    }
    fp16_values
}
