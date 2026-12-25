//! Non-blocking background specialization for wider pure-ANE prefill buckets
//! (`prompt_128`, ...) and DFlash2 speculative programs (`drafter.mlmodelc`,
//! `output_head:{verify_<W>,draft_<W-1>}`, and per-chunk `verify_<W>` buckets,
//! issues #3513, #3515).
//!
//! Synchronous model startup loads `embed_tokens.bin`, `output_head:main`,
//! `reply_1`, and the smallest multi-token prefill width (`prompt_32`), keeping
//! cold loads ~41% faster on 4-chunk bundles and keeping 2-chunk 2B bundles
//! within macOS's ~3.5–4.0 GB `aned` cache ceiling. Wider prefill buckets warm
//! up first on this sequential background thread (publishing immediately so
//! long-prompt prefill accelerates as soon as `prompt_128` is ready), followed
//! by DFlash2 speculative programs.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use neural_engine::decoder_run::dflash_drafter_runner::DFlashDrafterRunner;
use neural_engine::decoder_run::stateful_decoder_stack::{
    LazyChunkBucketSpec, LazyOutputHeadFunctionSpec, StatefulDecoderStack,
    load_lazy_chunk_bucket_spec, load_lazy_output_head_function_spec,
};
use neural_engine::documents::dflash_drafter::DFlashDrafterShape;

use crate::dflash_speculation::BonsaiAneDrafterState;

struct SpeculativeWarmupJob {
    decoder_buckets: Vec<(usize, Vec<LazyChunkBucketSpec>)>,
    dflash: DFlashWarmupTargets,
}

#[derive(Default)]
struct DFlashWarmupTargets {
    drafter_target: Option<(PathBuf, DFlashDrafterShape)>,
    verify_head_spec: Option<LazyOutputHeadFunctionSpec>,
    draft_head_spec: Option<LazyOutputHeadFunctionSpec>,
    verify_buckets: Vec<(usize, Vec<LazyChunkBucketSpec>)>,
}

impl DFlashWarmupTargets {
    fn is_empty(&self) -> bool {
        self.drafter_target.is_none()
            && self.verify_head_spec.is_none()
            && self.draft_head_spec.is_none()
            && self.verify_buckets.is_empty()
    }
}

#[derive(Default)]
struct CompletedSpeculativeWarmup {
    decoder_buckets: Vec<(usize, Vec<CoreMlGraphProgram>)>,
    drafter_runner: Option<DFlashDrafterRunner>,
    verify_head: Option<CoreMlGraphProgram>,
    draft_head: Option<CoreMlGraphProgram>,
    verify_buckets: Vec<(usize, Vec<CoreMlGraphProgram>)>,
}

/// Manages quiet background specialization of wider prefill buckets and DFlash2
/// speculative programs for one loaded pure-ANE model, cancelling cleanly on unload.
pub struct BackgroundSpeculativeWarmup {
    cancel_flag: Arc<AtomicBool>,
    sender: Sender<CompletedSpeculativeWarmup>,
    receiver: Receiver<CompletedSpeculativeWarmup>,
    drafter_scheduled: bool,
    heads_scheduled: bool,
    scheduled_tiers: BTreeSet<usize>,
    workers: Vec<JoinHandle<()>>,
}

impl Default for BackgroundSpeculativeWarmup {
    fn default() -> Self {
        Self::new()
    }
}

impl BackgroundSpeculativeWarmup {
    #[must_use]
    pub fn new() -> Self {
        let (sender, receiver) = mpsc::channel();
        Self {
            cancel_flag: Arc::new(AtomicBool::new(false)),
            sender,
            receiver,
            drafter_scheduled: false,
            heads_scheduled: false,
            scheduled_tiers: BTreeSet::new(),
            workers: Vec::new(),
        }
    }

    /// Schedules non-blocking background compilation for any unloaded wider
    /// prefill buckets and optional DFlash2 speculative programs needed by
    /// `tier_slots`. Duplicate calls for the same tier are ignored.
    pub fn schedule_for_tier(
        &mut self,
        stack: &StatefulDecoderStack,
        drafter: Option<&BonsaiAneDrafterState>,
        tier_slots: usize,
    ) {
        let is_new_tier = self.scheduled_tiers.insert(tier_slots);
        let decoder_buckets = if is_new_tier {
            collect_unloaded_prefill_buckets_for_tier(stack, tier_slots)
        } else {
            Vec::new()
        };
        let dflash = self.collect_dflash2_targets(stack, drafter, tier_slots, is_new_tier);
        if decoder_buckets.is_empty() && dflash.is_empty() {
            return;
        }
        self.spawn_worker(SpeculativeWarmupJob {
            decoder_buckets,
            dflash,
        });
    }

    fn collect_dflash2_targets(
        &mut self,
        stack: &StatefulDecoderStack,
        drafter: Option<&BonsaiAneDrafterState>,
        tier_slots: usize,
        is_new_tier: bool,
    ) -> DFlashWarmupTargets {
        let Some(drafter) = drafter else {
            return DFlashWarmupTargets::default();
        };
        let drafter_target = if !self.drafter_scheduled && !drafter.is_runner_loaded() {
            self.drafter_scheduled = true;
            Some(drafter.runner_load_target())
        } else {
            None
        };
        let (verify_head_spec, draft_head_spec) = if !self.heads_scheduled {
            let specs = stack.unloaded_speculative_head_specs();
            if specs.0.is_some() || specs.1.is_some() {
                self.heads_scheduled = true;
            }
            specs
        } else {
            (None, None)
        };
        let verify_buckets = if is_new_tier {
            stack
                .unloaded_verify_bucket_specs_for_tiers(
                    &[tier_slots],
                    drafter.manifest().block_size,
                )
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        DFlashWarmupTargets {
            drafter_target,
            verify_head_spec,
            draft_head_spec,
            verify_buckets,
        }
    }

    /// Non-blocking poll that installs any finished background decoder prefill
    /// buckets and DFlash2 speculative programs onto `stack` and `drafter`.
    pub fn poll_and_install(
        &mut self,
        stack: &mut StatefulDecoderStack,
        mut drafter: Option<&mut BonsaiAneDrafterState>,
    ) {
        while let Ok(completed_warmup) = self.receiver.try_recv() {
            install_completed_warmup(stack, drafter.as_deref_mut(), completed_warmup);
        }
        self.workers.retain(|handle| !handle.is_finished());
    }

    fn spawn_worker(&mut self, job: SpeculativeWarmupJob) {
        let cancel_flag = Arc::clone(&self.cancel_flag);
        let sender = self.sender.clone();
        if let Ok(handle) = thread::Builder::new()
            .name("bonsai-ane-dflash2-warmup".to_owned())
            .spawn(move || run_warmup_job(job, &cancel_flag, &sender))
        {
            self.workers.push(handle);
        }
    }
}

impl Drop for BackgroundSpeculativeWarmup {
    fn drop(&mut self) {
        self.cancel_flag.store(true, Ordering::Release);
    }
}

fn collect_unloaded_prefill_buckets_for_tier(
    stack: &StatefulDecoderStack,
    tier_slots: usize,
) -> Vec<(usize, Vec<LazyChunkBucketSpec>)> {
    let tier_widths: Vec<(usize, usize)> = stack
        .supported_widths()
        .iter()
        .copied()
        .filter(|&width| width > 1)
        .map(|width| (tier_slots, width))
        .collect();
    stack
        .unloaded_bucket_specs_for_tier_widths(&tier_widths)
        .unwrap_or_default()
}

fn install_completed_warmup(
    stack: &mut StatefulDecoderStack,
    drafter: Option<&mut BonsaiAneDrafterState>,
    completed_warmup: CompletedSpeculativeWarmup,
) {
    let installed_decoder_buckets = completed_warmup.decoder_buckets.len();
    let installed_drafter = completed_warmup.drafter_runner.is_some();
    let installed_heads =
        completed_warmup.verify_head.is_some() || completed_warmup.draft_head.is_some();
    let installed_verify_buckets = completed_warmup.verify_buckets.len();
    for (bucket_index, programs) in completed_warmup.decoder_buckets {
        if let Err(err) = stack.install_loaded_bucket(bucket_index, programs) {
            tracing::warn!(%err, bucket_index, "failed to install warmed decoder prefill bucket");
        }
    }
    if let (Some(drafter_state), Some(runner)) = (drafter, completed_warmup.drafter_runner)
        && let Err(err) = drafter_state.install_loaded_runner(runner)
    {
        tracing::warn!(%err, "failed to install warmed DFlash2 drafter runner");
    }
    if installed_heads {
        stack.install_loaded_speculative_heads(
            completed_warmup.verify_head,
            completed_warmup.draft_head,
        );
    }
    for (verify_bucket_index, programs) in completed_warmup.verify_buckets {
        if let Err(err) = stack.install_loaded_verify_bucket(verify_bucket_index, programs) {
            tracing::warn!(%err, verify_bucket_index, "failed to install warmed verify bucket");
        }
    }
    tracing::info!(
        installed_decoder_buckets,
        installed_drafter,
        installed_heads,
        installed_verify_buckets,
        "installed background-warmed pure-ANE programs"
    );
}

fn run_warmup_job(
    job: SpeculativeWarmupJob,
    cancel: &AtomicBool,
    sender: &Sender<CompletedSpeculativeWarmup>,
) {
    let started_at = Instant::now();
    tracing::info!(
        decoder_bucket_count = job.decoder_buckets.len(),
        has_drafter = job.dflash.drafter_target.is_some(),
        has_verify_head = job.dflash.verify_head_spec.is_some(),
        has_draft_head = job.dflash.draft_head_spec.is_some(),
        verify_bucket_count = job.dflash.verify_buckets.len(),
        "starting background pure-ANE prefill and DFlash2 warmup"
    );
    let warmed_decoder_buckets = load_bucket_groups(job.decoder_buckets, cancel);
    if cancel.load(Ordering::Acquire) {
        return;
    }
    if !warmed_decoder_buckets.is_empty() {
        let _ = sender.send(CompletedSpeculativeWarmup {
            decoder_buckets: warmed_decoder_buckets,
            ..CompletedSpeculativeWarmup::default()
        });
    }
    if job.dflash.is_empty() {
        return;
    }
    let drafter_runner = load_optional_drafter(job.dflash.drafter_target, cancel);
    let verify_head = load_optional_head(job.dflash.verify_head_spec, cancel);
    let draft_head = load_optional_head(job.dflash.draft_head_spec, cancel);
    let verify_buckets = load_bucket_groups(job.dflash.verify_buckets, cancel);
    if cancel.load(Ordering::Acquire) {
        return;
    }
    tracing::info!(
        elapsed_ms = started_at.elapsed().as_millis(),
        verify_bucket_count = verify_buckets.len(),
        "finished background pure-ANE DFlash2 speculative warmup"
    );
    let _ = sender.send(CompletedSpeculativeWarmup {
        decoder_buckets: Vec::new(),
        drafter_runner,
        verify_head,
        draft_head,
        verify_buckets,
    });
}

fn load_bucket_groups(
    groups: Vec<(usize, Vec<LazyChunkBucketSpec>)>,
    cancel: &AtomicBool,
) -> Vec<(usize, Vec<CoreMlGraphProgram>)> {
    let mut loaded_groups = Vec::with_capacity(groups.len());
    for (bucket_index, specs) in groups {
        if cancel.load(Ordering::Acquire) {
            break;
        }
        if let Some(loaded_programs) = load_chunk_bucket_group(&specs, cancel) {
            loaded_groups.push((bucket_index, loaded_programs));
        }
    }
    loaded_groups
}

fn load_chunk_bucket_group(
    specs: &[LazyChunkBucketSpec],
    cancel: &AtomicBool,
) -> Option<Vec<CoreMlGraphProgram>> {
    let mut loaded_programs = Vec::with_capacity(specs.len());
    for spec in specs {
        if cancel.load(Ordering::Acquire) {
            return None;
        }
        match load_lazy_chunk_bucket_spec(spec) {
            Ok(program) => loaded_programs.push(program),
            Err(err) => {
                tracing::warn!(%err, function = %spec.function_name, "background pure-ANE bucket warmup failed");
                return None;
            }
        }
    }
    Some(loaded_programs)
}

fn load_optional_drafter(
    target: Option<(PathBuf, DFlashDrafterShape)>,
    cancel: &AtomicBool,
) -> Option<DFlashDrafterRunner> {
    let (model_path, shape) = target?;
    if cancel.load(Ordering::Acquire) {
        return None;
    }
    match DFlashDrafterRunner::load(&model_path, shape, CoreMlComputeUnits::CpuAndNeuralEngine) {
        Ok(runner) => Some(runner),
        Err(err) => {
            tracing::warn!(%err, "background DFlash2 drafter warmup failed");
            None
        }
    }
}

fn load_optional_head(
    spec: Option<LazyOutputHeadFunctionSpec>,
    cancel: &AtomicBool,
) -> Option<CoreMlGraphProgram> {
    let spec = spec?;
    if cancel.load(Ordering::Acquire) {
        return None;
    }
    match load_lazy_output_head_function_spec(&spec) {
        Ok(program) => Some(program),
        Err(err) => {
            tracing::warn!(%err, function = %spec.function_name, "background DFlash2 head warmup failed");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_set_cancel_flag_on_drop_and_track_scheduled_tiers() {
        let mut warmup = BackgroundSpeculativeWarmup::new();
        let flag = Arc::clone(&warmup.cancel_flag);
        assert!(!flag.load(Ordering::Acquire));
        assert!(warmup.scheduled_tiers.insert(8_192));
        assert!(!warmup.scheduled_tiers.insert(8_192));
        drop(warmup);
        assert!(flag.load(Ordering::Acquire));
    }

    #[test]
    fn should_skip_background_loading_immediately_when_cancelled() {
        let cancel = AtomicBool::new(true);
        assert!(load_optional_head(None, &cancel).is_none());
        assert!(load_optional_drafter(None, &cancel).is_none());
        assert_eq!(
            load_chunk_bucket_group(&[], &cancel).map(|v| v.len()),
            Some(0)
        );
        assert!(load_bucket_groups(Vec::new(), &cancel).is_empty());
    }
}
