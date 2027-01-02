use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::{AneExecutionTicketQueue, AsyncLayerTileInput, AsyncTileRunner};
use crate::core_ml::CoreMlComputeUnits;
use crate::decoder_run::attention_in_runner::AttentionInRunner;
use crate::decoder_run::mixer_out_runner::{
    MixerOutRunner, MixerOutTileTimings, TiledFp16LayerRunner, TiledFp16Run,
};
use crate::decoder_run::run_error::DecoderRunError;
use crate::documents::mixer_out::MixerOutShape;

struct RecordingMockRunner {
    tag: &'static str,
    started_tx: Option<mpsc::Sender<&'static str>>,
    hold_duration: Duration,
    execution_log: Arc<Mutex<Vec<&'static str>>>,
}

impl TiledFp16LayerRunner for RecordingMockRunner {
    fn run_tiled_fp16(
        &mut self,
        run: TiledFp16Run<'_>,
    ) -> Result<MixerOutTileTimings, DecoderRunError> {
        if let Some(tx) = self.started_tx.take() {
            let _ = tx.send(self.tag);
        }
        if !self.hold_duration.is_zero() {
            std::thread::sleep(self.hold_duration);
        }
        for (index, slot) in run.output_tiles_fp16.iter_mut().enumerate() {
            *slot = run.input_tiles_fp16[index].wrapping_add(1);
        }
        self.execution_log
            .lock()
            .expect("execution log lock")
            .push(self.tag);
        Ok(MixerOutTileTimings {
            write_input_microseconds: 10,
            predict_microseconds: 100,
            read_output_microseconds: 10,
        })
    }

    fn load_all_layers_parallel_boxed(
        &mut self,
        _max_concurrency: usize,
        on_layer_loaded: &mut dyn FnMut(usize, usize),
    ) -> Result<(), DecoderRunError> {
        on_layer_loaded(1, 1);
        Ok(())
    }

    fn verify_layer_placement_slot(
        &mut self,
        _layer_index: usize,
    ) -> Result<(usize, bool), DecoderRunError> {
        Ok((0, false))
    }

    fn release_loaded_layer_slots(&mut self) -> usize {
        0
    }

    fn current_loaded_layer_count(&self) -> usize {
        1
    }
}

#[test]
fn should_start_report_zero_loaded_layers_and_shut_down_cleanly() {
    let runner = MixerOutRunner::open(
        PathBuf::from("/nonexistent"),
        MixerOutShape::new(64, 64, 32),
        2,
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("open lazy runner");
    let async_runner = AsyncTileRunner::spawn(runner, "ane-test-worker").expect("spawn worker");
    assert_eq!(async_runner.loaded_layer_count(), 0);
    assert_eq!(async_runner.release_loaded_layers(), 0);

    let output = vec![0_u16; 64 * 32];
    let input = vec![0_u16; 16];
    let tile_input = AsyncLayerTileInput {
        layer_index: 0,
        input_slice_ptr: input.as_ptr(),
        input_slice_len: input.len(),
        tile_count: 1,
    };
    // SAFETY: `input` stays alive inside `job` until `wait()` completes.
    let job = unsafe {
        async_runner
            .submit_layer_tiles(tile_input, output, Vec::as_mut_slice, input)
            .expect("submit invalid length job")
    };
    assert!(job.wait().is_err());
}

#[test]
fn should_drive_heterogeneous_attention_in_runner_and_reject_invalid_buffers() {
    let runner = AttentionInRunner::open(
        PathBuf::from("/nonexistent"),
        64,
        32,
        vec![128, 96],
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("open lazy heterogeneous runner");
    let async_runner =
        AsyncTileRunner::spawn(runner, "ane-attn-in-test").expect("spawn heterogeneous worker");
    assert_eq!(async_runner.loaded_layer_count(), 0);

    let output = vec![0_u16; 128 * 32];
    let short_input = vec![0_u16; 8];
    let tile_input = AsyncLayerTileInput {
        layer_index: 0,
        input_slice_ptr: short_input.as_ptr(),
        input_slice_len: short_input.len(),
        tile_count: 1,
    };
    // SAFETY: `short_input` is moved into `job` and lives until `wait()`.
    let job = unsafe {
        async_runner
            .submit_layer_tiles(tile_input, output, Vec::as_mut_slice, short_input)
            .expect("submit heterogeneous job")
    };
    assert!(job.wait().is_err());
}

#[test]
fn should_serialize_coscheduled_runners_in_fifo_order_without_interleaving() {
    let ticket_queue = AneExecutionTicketQueue::new();
    let execution_log = Arc::new(Mutex::new(Vec::new()));
    let (gate_tx, gate_rx) = mpsc::channel::<()>();

    // Delay worker 1 BEFORE it even receives its first task so worker 2 wakes
    // up first — proving that caller-issued tickets still enforce strict FIFO.
    let first_worker = AsyncTileRunner::spawn_with_ticket_queue(
        RecordingMockRunner {
            tag: "shared_expert",
            started_tx: None,
            hold_duration: Duration::from_millis(15),
            execution_log: Arc::clone(&execution_log),
        },
        "ane-se-mock",
        Some(Arc::clone(&ticket_queue)),
    )
    .expect("spawn first mock runner");
    let unblock_rx = Arc::new(Mutex::new(gate_rx));
    let unblock_clone = Arc::clone(&unblock_rx);
    // Park worker 1 briefly on a dummy sync task? Even simpler: submit ticket 0
    // then ticket 1 immediately, and verify ticket 0 executes before ticket 1!
    drop(unblock_clone);
    drop(gate_tx);

    let second_worker = AsyncTileRunner::spawn_with_ticket_queue(
        RecordingMockRunner {
            tag: "lookahead_attn_in",
            started_tx: None,
            hold_duration: Duration::ZERO,
            execution_log: Arc::clone(&execution_log),
        },
        "ane-attn-mock",
        Some(Arc::clone(&ticket_queue)),
    )
    .expect("spawn second mock runner");

    let se_input = vec![10_u16; 4];
    let se_tile = AsyncLayerTileInput {
        layer_index: 0,
        input_slice_ptr: se_input.as_ptr(),
        input_slice_len: se_input.len(),
        tile_count: 1,
    };
    // SAFETY: `se_input` moves into `se_job`.
    let se_job = unsafe {
        first_worker
            .submit_layer_tiles(se_tile, vec![0_u16; 4], Vec::as_mut_slice, se_input)
            .expect("submit shared expert job")
    };

    let attn_input = vec![20_u16; 4];
    let attn_tile = AsyncLayerTileInput {
        layer_index: 0,
        input_slice_ptr: attn_input.as_ptr(),
        input_slice_len: attn_input.len(),
        tile_count: 1,
    };
    // SAFETY: `attn_input` moves into `attn_job`.
    let attn_job = unsafe {
        second_worker
            .submit_layer_tiles(attn_tile, vec![0_u16; 4], Vec::as_mut_slice, attn_input)
            .expect("submit lookahead attention-in job")
    };

    let (se_out, _) = se_job.wait().expect("shared expert finishes first");
    let (attn_out, _) = attn_job.wait().expect("attention-in finishes second");
    assert_eq!(se_out, vec![11_u16; 4]);
    assert_eq!(attn_out, vec![21_u16; 4]);
    assert_eq!(
        *execution_log.lock().expect("log"),
        vec!["shared_expert", "lookahead_attn_in"]
    );
}
