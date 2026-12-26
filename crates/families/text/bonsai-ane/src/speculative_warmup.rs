//! Non-blocking background specialization for pure-ANE DFlash2 speculative
//! programs (`drafter.mlmodelc`, `output_head:{verify_<W>,draft_<W-1>}`, and
//! per-chunk `verify_<W>` buckets) and cache-fitting wider prefill buckets
//! (`prompt_128`, issues #3513, #3515, #3538).
//!
//! DFlash2 speculative programs warm FIRST and publish immediately so 4.5–5x
//! speculative decoding activates without waiting behind multi-gigabyte
//! `prompt_128` compilations. Optional wider `prompt_128` buckets warm second
//! ONLY on bundles whose startup `.hwx` footprint fits inside macOS `aned`'s
//! `~3.5–4.0 GB` per-application cache budget (`allow_wider_prefill_buckets`),
//! preventing 4B and 9B bundles from thrashing `aned` or starving
//! `ANECompilerService`. Between every Core ML load, background workers yield
//! to foreground compilations via [`AneCompilerGate`] and skip superseded lower
//! context tiers.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// Serializes one bundle's complete DFlash2 speculative program set so
/// co-resident parked bundles finish and publish one model's DFlash2 programs
/// contiguously instead of interleaving sub-programs round-robin (issue #3551).
/// Individual Core ML loads inside still yield immediately to foreground work
/// via [`AneCompilerGate`].
static PROCESS_MODEL_DFLASH_WARMUP_TURN: Mutex<()> = Mutex::new(());

/// Serializes individual background Core ML loads across co-resident parked
/// Neural Engine models so at most one background compilation runs on
/// `ANECompilerService` at a time and yields cleanly between programs.
static PROCESS_BACKGROUND_COMPILE_TURN: Mutex<()> = Mutex::new(());

use neural_engine::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
use neural_engine::decoder_run::dflash_drafter_runner::DFlashDrafterRunner;
use neural_engine::decoder_run::stateful_decoder_stack::{
    LazyChunkBucketSpec, LazyOutputHeadFunctionSpec, StatefulDecoderStack,
    load_lazy_chunk_bucket_spec, load_lazy_output_head_function_spec,
};
use neural_engine::documents::dflash_drafter::DFlashDrafterShape;

use crate::compiler_gate::AneCompilerGate;
use crate::dflash_speculation::BonsaiAneDrafterState;

struct SpeculativeWarmupJob {
    tier_slots: usize,
    dflash: DFlashWarmupTargets,
    decoder_buckets: Vec<(usize, Vec<LazyChunkBucketSpec>)>,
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

/// Manages quiet background specialization of DFlash2 speculative programs and
/// cache-fitting wider prefill buckets for one loaded pure-ANE model.
pub struct BackgroundSpeculativeWarmup {
    cancel_flag: Arc<AtomicBool>,
    compiler_gate: AneCompilerGate,
    allow_wider_prefill_buckets: bool,
    sender: Sender<CompletedSpeculativeWarmup>,
    receiver: Receiver<CompletedSpeculativeWarmup>,
    drafter_scheduled: bool,
    heads_scheduled: bool,
    scheduled_tiers: BTreeSet<usize>,
    lookahead_scheduled_tiers: BTreeSet<usize>,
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
        Self::with_policy(true, AneCompilerGate::new(0))
    }

    #[must_use]
    pub(crate) fn with_policy(
        allow_wider_prefill_buckets: bool,
        compiler_gate: AneCompilerGate,
    ) -> Self {
        let (sender, receiver) = mpsc::channel();
        Self {
            cancel_flag: Arc::new(AtomicBool::new(false)),
            compiler_gate,
            allow_wider_prefill_buckets,
            sender,
            receiver,
            drafter_scheduled: false,
            heads_scheduled: false,
            scheduled_tiers: BTreeSet::new(),
            lookahead_scheduled_tiers: BTreeSet::new(),
            workers: Vec::new(),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn allows_wider_prefill_buckets(&self) -> bool {
        self.allow_wider_prefill_buckets
    }

    /// Schedules non-blocking background compilation for DFlash2 speculative
    /// programs and (when cache-fitting) wider prefill buckets needed by
    /// `tier_slots`. Duplicate calls for the same tier are ignored.
    pub fn schedule_for_tier(
        &mut self,
        stack: &StatefulDecoderStack,
        drafter: Option<&BonsaiAneDrafterState>,
        tier_slots: usize,
    ) {
        let is_new_tier = self.scheduled_tiers.insert(tier_slots);
        let dflash = self.collect_dflash2_targets(stack, drafter, tier_slots, is_new_tier);
        let decoder_buckets = if is_new_tier && self.allow_wider_prefill_buckets {
            collect_unloaded_prefill_buckets_for_tier(stack, tier_slots)
        } else {
            Vec::new()
        };
        if dflash.is_empty() && decoder_buckets.is_empty() {
            return;
        }
        self.spawn_worker(SpeculativeWarmupJob {
            tier_slots,
            dflash,
            decoder_buckets,
        });
    }

    /// Proactively schedules background compilation of the next context tier's
    /// decode (`reply_1`), synchronous prefill (`startup_prefill_width`), and
    /// DFlash2 `verify_<W>` programs once `stack.position()` reaches 75% of the
    /// active KV tier (`>= 6,144` on `8,192`-bank bundles, issue #3551).
    pub(crate) fn maybe_schedule_next_tier_lookahead(
        &mut self,
        stack: &StatefulDecoderStack,
        drafter: Option<&BonsaiAneDrafterState>,
        startup_prefill_width: Option<usize>,
    ) {
        let active_tier = stack.active_tier_slots();
        if stack.position() < (active_tier / 4).saturating_mul(3) {
            return;
        }
        let Some(&next_tier_slots) = stack
            .context_tiers()
            .iter()
            .find(|&&tier_slots| tier_slots > active_tier)
        else {
            return;
        };
        if !self.lookahead_scheduled_tiers.insert(next_tier_slots) {
            return;
        }
        let is_new_tier = self.scheduled_tiers.insert(next_tier_slots);
        let dflash = self.collect_dflash2_targets(stack, drafter, next_tier_slots, is_new_tier);
        let mut requested_widths = vec![(next_tier_slots, 1)];
        if let Some(prefill_width) = startup_prefill_width {
            requested_widths.push((next_tier_slots, prefill_width));
        }
        let decoder_buckets = stack
            .unloaded_bucket_specs_for_tier_widths(&requested_widths)
            .unwrap_or_default();
        if dflash.is_empty() && decoder_buckets.is_empty() {
            return;
        }
        self.spawn_worker(SpeculativeWarmupJob {
            tier_slots: next_tier_slots,
            dflash,
            decoder_buckets,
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

    /// Non-blocking poll that installs any finished background DFlash2
    /// speculative programs and decoder prefill buckets onto `stack` and `drafter`.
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
        let compiler_gate = self.compiler_gate.clone();
        let sender = self.sender.clone();
        if let Ok(handle) = thread::Builder::new()
            .name("bonsai-ane-dflash2-warmup".to_owned())
            .spawn(move || run_warmup_job(job, &cancel_flag, &compiler_gate, &sender))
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
    gate: &AneCompilerGate,
    sender: &Sender<CompletedSpeculativeWarmup>,
) {
    let started_at = Instant::now();
    tracing::info!(
        tier_slots = job.tier_slots,
        has_drafter = job.dflash.drafter_target.is_some(),
        has_verify_head = job.dflash.verify_head_spec.is_some(),
        has_draft_head =
            job.dflash.verify_head_spec.is_some() || job.dflash.draft_head_spec.is_some(),
        verify_bucket_count = job.dflash.verify_buckets.len(),
        decoder_bucket_count = job.decoder_buckets.len(),
        "starting background pure-ANE DFlash2-first warmup"
    );
    if !job.dflash.is_empty() {
        let _model_dflash_turn = PROCESS_MODEL_DFLASH_WARMUP_TURN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let drafter_runner = load_optional_drafter(job.dflash.drafter_target, cancel, gate);
        let verify_head = load_optional_head(job.dflash.verify_head_spec, cancel, gate);
        let draft_head = load_optional_head(job.dflash.draft_head_spec, cancel, gate);
        let verify_buckets =
            load_tier_bucket_groups(job.tier_slots, job.dflash.verify_buckets, cancel, gate);
        if cancel.load(Ordering::Acquire) {
            return;
        }
        let has_any_dflash = drafter_runner.is_some()
            || verify_head.is_some()
            || draft_head.is_some()
            || !verify_buckets.is_empty();
        if has_any_dflash {
            tracing::info!(
                elapsed_ms = started_at.elapsed().as_millis(),
                tier_slots = job.tier_slots,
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
    }
    if job.decoder_buckets.is_empty() || cancel.load(Ordering::Acquire) {
        return;
    }
    let warmed_decoder_buckets =
        load_tier_bucket_groups(job.tier_slots, job.decoder_buckets, cancel, gate);
    if !cancel.load(Ordering::Acquire) && !warmed_decoder_buckets.is_empty() {
        let _ = sender.send(CompletedSpeculativeWarmup {
            decoder_buckets: warmed_decoder_buckets,
            ..CompletedSpeculativeWarmup::default()
        });
    }
}

fn load_tier_bucket_groups(
    job_tier_slots: usize,
    groups: Vec<(usize, Vec<LazyChunkBucketSpec>)>,
    cancel: &AtomicBool,
    gate: &AneCompilerGate,
) -> Vec<(usize, Vec<CoreMlGraphProgram>)> {
    let mut loaded_groups = Vec::with_capacity(groups.len());
    for (bucket_index, specs) in groups {
        let Some(active_tier) = gate.wait_for_background_turn(cancel) else {
            break;
        };
        if job_tier_slots < active_tier {
            tracing::info!(
                job_tier_slots,
                active_tier,
                "skipping superseded lower-tier background ANE bucket compilation"
            );
            break;
        }
        if let Some(loaded_programs) = load_chunk_bucket_group(job_tier_slots, &specs, cancel, gate)
        {
            loaded_groups.push((bucket_index, loaded_programs));
        }
    }
    loaded_groups
}

fn load_chunk_bucket_group(
    job_tier_slots: usize,
    specs: &[LazyChunkBucketSpec],
    cancel: &AtomicBool,
    gate: &AneCompilerGate,
) -> Option<Vec<CoreMlGraphProgram>> {
    let mut loaded_programs = Vec::with_capacity(specs.len());
    for spec in specs {
        let _serial_turn = PROCESS_BACKGROUND_COMPILE_TURN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let active_tier = gate.wait_for_background_turn(cancel)?;
        if job_tier_slots < active_tier {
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
    gate: &AneCompilerGate,
) -> Option<DFlashDrafterRunner> {
    let (model_path, shape) = target?;
    let _serial_turn = PROCESS_BACKGROUND_COMPILE_TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    gate.wait_for_background_turn(cancel)?;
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
    gate: &AneCompilerGate,
) -> Option<CoreMlGraphProgram> {
    let spec = spec?;
    let _serial_turn = PROCESS_BACKGROUND_COMPILE_TURN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    gate.wait_for_background_turn(cancel)?;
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
    fn should_set_cancel_flag_on_drop_and_preserve_wider_prefill_policy() {
        let mut warmup =
            BackgroundSpeculativeWarmup::with_policy(false, AneCompilerGate::new(16_384));
        assert!(!warmup.allows_wider_prefill_buckets());
        let flag = Arc::clone(&warmup.cancel_flag);
        assert!(!flag.load(Ordering::Acquire));
        assert!(warmup.scheduled_tiers.insert(16_384));
        assert!(!warmup.scheduled_tiers.insert(16_384));
        drop(warmup);
        assert!(flag.load(Ordering::Acquire));
    }

    #[test]
    fn should_skip_cancelled_or_superseded_tier_background_loads() {
        let gate = AneCompilerGate::new(32_768);
        let cancel = AtomicBool::new(false);
        let dummy_spec = LazyChunkBucketSpec {
            chunk_path: PathBuf::from("/nonexistent/chunk.mlmodelc"),
            function_name: "verify_8_ctx16384".to_owned(),
            interface: neural_engine::documents::vocabulary_head::vocabulary_head_interface(
                64, 1, 128, 4,
            )
            .expect("interface"),
            compute_units: CoreMlComputeUnits::CpuAndNeuralEngine,
        };
        // Superseded 16K tier must skip immediately without attempting disk I/O.
        let skipped = load_tier_bucket_groups(16_384, vec![(0, vec![dummy_spec])], &cancel, &gate);
        assert!(skipped.is_empty());

        cancel.store(true, Ordering::Release);
        assert!(load_optional_head(None, &cancel, &gate).is_none());
        assert!(load_optional_drafter(None, &cancel, &gate).is_none());
        assert_eq!(
            load_chunk_bucket_group(32_768, &[], &cancel, &gate).map(|v| v.len()),
            Some(0)
        );
    }
}
