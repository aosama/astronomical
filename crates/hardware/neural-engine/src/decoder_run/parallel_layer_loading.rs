//! Bounded-parallel multifunction Core ML layer loading with strictly monotonic
//! caller-thread progress reporting and zero-leak fail-closed error cleanup
//! (issue #3691).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};

/// Default worker concurrency for warm-loading multifunction ANE layer handles.
///
/// Measured across the 40-layer `shared_expert.mlmodelc` + 30-layer
/// `in_proj_z.mlmodelc` Qwen4 sidecars on Apple Silicon (`{1, 2, 4, 6, 8}`
/// sweep, 3-round medians): `1,146 ms` (1T) -> `620 ms` (2T) -> `338 ms` (4T)
/// -> `266 ms` (6T) -> `232 ms` (8T, `4.9×` faster, 10/10 load/unload cycles
/// clean with `off_ane == 0`). Loading one package at a time with all 8
/// threads beat splitting `4+4` across two asymmetric packages (`232 ms` vs
/// `262 ms`) by avoiding tail straggling after the smaller package finishes.
pub const DEFAULT_PARALLEL_LAYER_LOAD_CONCURRENCY: usize = 8;

/// Loads every empty entry in `layer_slots` using up to `max_concurrency`
/// scoped worker threads, reporting strictly monotonic `(completed, total)`
/// progress ticks on the caller thread.
///
/// On any load error, in-flight workers stop pulling new indices, every handle
/// loaded during this call is dropped cleanly before returning `Err`, and
/// `layer_slots` is left unchanged.
pub(crate) fn load_layer_slots_parallel<Program, Error, LoadFn, ProgressFn>(
    layer_slots: &mut [Option<Program>],
    max_concurrency: usize,
    load_layer_program: LoadFn,
    mut on_layer_loaded: ProgressFn,
) -> Result<(), Error>
where
    Program: Send,
    Error: Send,
    LoadFn: Fn(usize) -> Result<Program, Error> + Sync,
    ProgressFn: FnMut(usize, usize),
{
    let total_layer_count = layer_slots.len();
    let pending_layer_indices: Vec<usize> = layer_slots
        .iter()
        .enumerate()
        .filter_map(|(layer_index, slot)| slot.is_none().then_some(layer_index))
        .collect();
    if pending_layer_indices.is_empty() {
        return Ok(());
    }
    let already_loaded_count = total_layer_count - pending_layer_indices.len();
    let effective_concurrency = max_concurrency.max(1).min(pending_layer_indices.len());
    if effective_concurrency == 1 {
        return load_layer_slots_sequential(
            layer_slots,
            &pending_layer_indices,
            already_loaded_count,
            &load_layer_program,
            &mut on_layer_loaded,
        );
    }

    let next_pending_cursor = AtomicUsize::new(0);
    let has_failed = AtomicBool::new(false);
    let loaded_programs = Mutex::new(Vec::<(usize, Program)>::with_capacity(
        pending_layer_indices.len(),
    ));
    let first_error = Mutex::new(None::<Error>);
    let (progress_sender, progress_receiver) = mpsc::channel::<()>();

    std::thread::scope(|worker_scope| {
        for _worker_ordinal in 0..effective_concurrency {
            let worker_progress_sender = progress_sender.clone();
            let pending_ref = &pending_layer_indices;
            let cursor_ref = &next_pending_cursor;
            let failed_ref = &has_failed;
            let loaded_ref = &loaded_programs;
            let error_ref = &first_error;
            let loader_ref = &load_layer_program;
            worker_scope.spawn(move || {
                run_parallel_layer_loader_worker(
                    pending_ref,
                    cursor_ref,
                    failed_ref,
                    loaded_ref,
                    error_ref,
                    loader_ref,
                    worker_progress_sender,
                );
            });
        }
        // Drop caller's sender clone so `progress_receiver` closes once all
        // scoped worker threads exit.
        drop(progress_sender);

        let mut completed_layer_count = already_loaded_count;
        while progress_receiver.recv().is_ok() {
            completed_layer_count = completed_layer_count.saturating_add(1);
            on_layer_loaded(completed_layer_count, total_layer_count);
        }
    });

    if let Some(error) = first_error
        .into_inner()
        .ok()
        .and_then(|mut slot| slot.take())
    {
        // Drop every handle loaded during this failed call so no ANE slots leak.
        drop(loaded_programs);
        return Err(error);
    }

    let completed_programs = loaded_programs
        .into_inner()
        .expect("parallel loader mutex should not be poisoned");
    for (layer_index, program) in completed_programs {
        layer_slots[layer_index] = Some(program);
    }
    Ok(())
}

fn load_layer_slots_sequential<Program, Error, LoadFn, ProgressFn>(
    layer_slots: &mut [Option<Program>],
    pending_layer_indices: &[usize],
    already_loaded_count: usize,
    load_layer_program: &LoadFn,
    on_layer_loaded: &mut ProgressFn,
) -> Result<(), Error>
where
    LoadFn: Fn(usize) -> Result<Program, Error>,
    ProgressFn: FnMut(usize, usize),
{
    let total_layer_count = layer_slots.len();
    let mut newly_loaded_indices = Vec::with_capacity(pending_layer_indices.len());
    let mut completed_layer_count = already_loaded_count;
    for &layer_index in pending_layer_indices {
        match load_layer_program(layer_index) {
            Ok(program) => {
                layer_slots[layer_index] = Some(program);
                newly_loaded_indices.push(layer_index);
                completed_layer_count = completed_layer_count.saturating_add(1);
                on_layer_loaded(completed_layer_count, total_layer_count);
            }
            Err(error) => {
                for loaded_index in newly_loaded_indices {
                    layer_slots[loaded_index] = None;
                }
                return Err(error);
            }
        }
    }
    Ok(())
}

fn run_parallel_layer_loader_worker<Program, Error, LoadFn>(
    pending_layer_indices: &[usize],
    next_pending_cursor: &AtomicUsize,
    has_failed: &AtomicBool,
    loaded_programs: &Mutex<Vec<(usize, Program)>>,
    first_error: &Mutex<Option<Error>>,
    load_layer_program: &LoadFn,
    progress_sender: mpsc::Sender<()>,
) where
    LoadFn: Fn(usize) -> Result<Program, Error>,
{
    loop {
        if has_failed.load(Ordering::Acquire) {
            break;
        }
        let work_cursor = next_pending_cursor.fetch_add(1, Ordering::Relaxed);
        let Some(&layer_index) = pending_layer_indices.get(work_cursor) else {
            break;
        };
        match load_layer_program(layer_index) {
            Ok(program) => {
                if has_failed.load(Ordering::Acquire) {
                    drop(program);
                    break;
                }
                if let Ok(mut guard) = loaded_programs.lock() {
                    guard.push((layer_index, program));
                }
                let _ = progress_sender.send(());
            }
            Err(error) => {
                has_failed.store(true, Ordering::Release);
                if let Ok(mut error_slot) = first_error.lock()
                    && error_slot.is_none()
                {
                    *error_slot = Some(error);
                }
                break;
            }
        }
    }
}

#[cfg(test)]
#[path = "parallel_layer_loading_tests.rs"]
mod tests;
