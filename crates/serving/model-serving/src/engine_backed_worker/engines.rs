//! Engine bundle contracts, worker construction, model swaps, load
//! announcements, co-resident audio helpers, and Neural Engine preparation relay.

pub(in crate::engine_backed_worker) mod construction;
pub(in crate::engine_backed_worker) mod coresident_audio_helpers;
pub(in crate::engine_backed_worker) mod load_announcement;
pub(in crate::engine_backed_worker) mod model_swap;
pub(in crate::engine_backed_worker) mod neural_engine_preparation_relay;
pub(in crate::engine_backed_worker) mod parked_zero_gpu_runtime;
pub(in crate::engine_backed_worker) mod speech_model_swap;
pub(in crate::engine_backed_worker) mod worker_engines;
pub(in crate::engine_backed_worker) mod zero_gpu_background_preloader;
