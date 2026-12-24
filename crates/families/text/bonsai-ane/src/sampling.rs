//! Converts `engine_core` text sampling strategies into `neural_engine`
//! locked-surface sampling parameters and request PRNG seeds.

use std::time::{SystemTime, UNIX_EPOCH};

use neural_engine::decoder_run::locked_surface_sampling::SamplingParameters;
use text_generation::TextSamplingStrategy;

pub(crate) fn sampling_from_strategy(strategy: TextSamplingStrategy) -> (SamplingParameters, u64) {
    match strategy {
        TextSamplingStrategy::HighestLogit => (SamplingParameters::greedy(), 0),
        TextSamplingStrategy::TopKTopP {
            temperature_thousandths,
            top_k,
            top_p_thousandths,
            seed,
        } => {
            let resolved_seed = seed.unwrap_or_else(default_time_seed);
            (
                SamplingParameters {
                    temperature: f32::from(temperature_thousandths) / 1_000.0,
                    top_p: f32::from(top_p_thousandths) / 1_000.0,
                    top_k: usize::from(top_k),
                },
                resolved_seed,
            )
        }
    }
}

fn default_time_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |elapsed| elapsed.as_nanos() as u64)
}
