pub(super) use std::{net::SocketAddr, time::Duration};

pub(super) use astronomical_daemon::{
    GenerationPerformanceLog, WorkerHandle, build_application_with_discovered_models,
};
pub(super) use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::oneshot,
    time::{Instant, MissedTickBehavior, interval, sleep},
};

pub(super) use super::super::astro_ssd_prompt_cache_stats_worker_launcher::create_astro_ssd_prompt_cache_stats_worker_configuration;
pub(super) use crate::support::discovered_model_artifact;

use super::scenario;

pub(super) const READY_ATTEMPT_LIMIT: u8 = 70;
pub(super) const PROGRESS_INTERVAL_SECONDS: u64 = 5;
pub(super) const STATUS_POLL_INTERVAL_MILLIS: u64 = 2_000;

pub(super) const FIVE_THOUSAND_WORD_ROMEO_AND_JULIET_PROMPT: &str =
    include_str!("../../fixtures/model_metrics_5000_romeo_and_juliet_words.txt");

pub(in super::super) fn model_id() -> &'static str {
    crate::support::optiq_ornith_dflash2_model_id()
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "loads Ornith and exercises the astro SSD prompt cache end-to-end with a 5K-word Romeo and Juliet prompt"]
async fn should_observe_an_astro_ssd_prompt_cache_miss_then_an_astro_ssd_prompt_cache_hit_with_5k_romeo_and_juliet_words()
 {
    scenario::run_astro_ssd_prompt_cache_stats_e2e_with_timeout(scenario::five_thousand_word_case())
        .await;
}
