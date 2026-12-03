//! All of Ternary-Bonsai-2-2B as Neural Engine programs (issue #2900, rung
//! 4): each of the 24 layers' prompt and reply programs and the output head,
//! 49 programs in all, with the CPU's glue around them.
//!
//! Layers are written, compiled and loaded on several threads: one layer's
//! weights take a second or two to encode, and the journey has to stay a
//! short run. Every program allows only the CPU and the Neural Engine.

use std::error::Error;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use neural_engine::core_ml::CoreMlGraphProgram;
use neural_engine::decoder_run::decoder_stack::{DecoderStack, LayerPrograms, last_token_column};
use neural_engine::decoder_run::layer_run_state::LayerRunState;
use neural_engine::weights::half_precision::f16_bits_slice_to_f32;

use super::bonsai_layer_programs::{
    BonsaiLayer, LAYER_COUNT, PROMPT_BLOCK_TOKEN_COUNT, ROTARY_POSITIONS, empty_layer_state,
};
use super::bonsai_lexicon::BonsaiLexicon;
use super::bonsai_output_head::BonsaiOutputHead;
use super::graph_program_loading::loaded_on_the_neural_engine;
use super::ternary_checkpoint::TernaryCheckpoint;

const LOADING_THREAD_COUNT: usize = 6;
const EXPECTED_COMPILE_DURATION: Duration = Duration::from_secs(90);

/// What loading every program cost. The wall time holds everything a load
/// needs here (reading the checkpoint, encoding weights, writing packages,
/// Core ML's compile and load, reading the placement); the two Core ML
/// figures are its own, summed over programs.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LoadSummary {
    pub(crate) program_count: usize,
    pub(crate) wall_seconds: f64,
    /// Core ML's own compile and load times, summed over the programs.
    pub(crate) compile_seconds: f64,
    pub(crate) model_load_seconds: f64,
    pub(crate) operations_off_the_neural_engine: usize,
    pub(crate) merged_weight_count: usize,
}

pub(crate) struct BonsaiWholeModel {
    pub(crate) lexicon: BonsaiLexicon,
    pub(crate) stack: DecoderStack,
    pub(crate) head: BonsaiOutputHead,
    pub(crate) load_summary: LoadSummary,
}

/// One layer as a loading thread hands it back.
struct LoadedLayer {
    layer_index: usize,
    programs: LayerPrograms,
    summary: LoadSummary,
}

impl BonsaiWholeModel {
    pub(crate) fn load(directory: &Path, log_label: &str) -> Result<Self, Box<dyn Error>> {
        let started_at = Instant::now();
        let mut loaded_layers = layers_loaded_in_parallel(directory, log_label)?;
        loaded_layers.sort_by_key(loaded_layer_index);
        let mut load_summary = LoadSummary::default();
        let mut layers = Vec::with_capacity(LAYER_COUNT);
        for loaded_layer in loaded_layers {
            add_summary(&mut load_summary, &loaded_layer.summary);
            layers.push(loaded_layer.programs);
        }
        let lexicon = BonsaiLexicon::read(&mut TernaryCheckpoint::open());
        let mut head = BonsaiOutputHead::load(&lexicon, directory, log_label)?;
        add_summary(
            &mut load_summary,
            &program_summary(&mut head.program, head.merged_weight_count)?,
        );
        load_summary.wall_seconds = started_at.elapsed().as_secs_f64();
        Ok(Self {
            lexicon,
            stack: DecoderStack::new(layers, ROTARY_POSITIONS),
            head,
            load_summary,
        })
    }

    /// Writes and loads `layer_indices`' programs a second time, into the
    /// packages the first load already compiled: what a warm load costs.
    /// Core ML's own load time in the summary is the figure; the wall time
    /// also holds encoding the weights again. The reloaded programs are
    /// dropped.
    pub(crate) fn reload_summary(
        directory: &Path,
        log_label: &str,
        layer_indices: &[usize],
    ) -> Result<LoadSummary, Box<dyn Error>> {
        let started_at = Instant::now();
        let mut checkpoint = TernaryCheckpoint::open();
        let mut reload_summary = LoadSummary::default();
        for layer_index in layer_indices {
            let reloaded_layer = loaded_layer(&mut checkpoint, *layer_index, directory, log_label)?;
            add_summary(&mut reload_summary, &reloaded_layer.summary);
        }
        reload_summary.wall_seconds = started_at.elapsed().as_secs_f64();
        Ok(reload_summary)
    }

    /// Every layer's state before any token, in layer order.
    pub(crate) fn empty_states() -> Vec<LayerRunState> {
        let mut empty_states = Vec::with_capacity(LAYER_COUNT);
        for layer_index in 0..LAYER_COUNT {
            empty_states.push(empty_layer_state(layer_index));
        }
        empty_states
    }

    /// Reads whole blocks of `tokens` through the prompt programs and the
    /// rest one token at a time, and returns the logits after the last one.
    pub(crate) fn read_prompt(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Box<dyn Error>> {
        let (prompt_blocks, tail_tokens) = tokens.as_chunks::<PROMPT_BLOCK_TOKEN_COUNT>();
        let mut final_hidden_states = Vec::new();
        for block_tokens in prompt_blocks {
            let block_outputs = self
                .stack
                .read_prompt_block(&self.lexicon.token_meanings(block_tokens))?;
            final_hidden_states = last_token_column(&block_outputs, PROMPT_BLOCK_TOKEN_COUNT);
        }
        for token in tail_tokens {
            final_hidden_states = self.stack.read_token(&self.lexicon.token_meaning(*token))?;
        }
        self.head.logits(&final_hidden_states)
    }

    /// Reads one more token and returns the logits after it.
    pub(crate) fn read_reply_token(&mut self, token: u32) -> Result<Vec<f32>, Box<dyn Error>> {
        let final_hidden_states = self.stack.read_token(&self.lexicon.token_meaning(token))?;
        self.head.logits(&final_hidden_states)
    }

    /// Every layer's `[hidden][block tokens]` output for one prompt block.
    pub(crate) fn layer_outputs_for_block(
        &mut self,
        block_tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
        let fp16_layer_outputs = self
            .stack
            .read_prompt_block_keeping_every_layer(&self.lexicon.token_meanings(block_tokens))?;
        let mut layer_outputs = Vec::with_capacity(fp16_layer_outputs.len());
        for fp16_layer_output in &fp16_layer_outputs {
            layer_outputs.push(f16_bits_slice_to_f32(fp16_layer_output));
        }
        Ok(layer_outputs)
    }
}

fn loaded_layer_index(loaded_layer: &LoadedLayer) -> usize {
    loaded_layer.layer_index
}

fn add_summary(total: &mut LoadSummary, part: &LoadSummary) {
    total.program_count += part.program_count;
    total.compile_seconds += part.compile_seconds;
    total.model_load_seconds += part.model_load_seconds;
    total.operations_off_the_neural_engine += part.operations_off_the_neural_engine;
    total.merged_weight_count += part.merged_weight_count;
}

fn program_summary(
    program: &mut CoreMlGraphProgram,
    merged_weight_count: usize,
) -> Result<LoadSummary, Box<dyn Error>> {
    let load_phases = program.load_phase_seconds();
    Ok(LoadSummary {
        program_count: 1,
        wall_seconds: 0.0,
        compile_seconds: load_phases.compile_seconds,
        model_load_seconds: load_phases.model_load_seconds,
        operations_off_the_neural_engine: program
            .placement_report()?
            .operations_off_neural_engine()
            .len(),
        merged_weight_count,
    })
}

/// Loads the 24 layers on `LOADING_THREAD_COUNT` threads, each taking the
/// next layer nobody has started.
fn layers_loaded_in_parallel(
    directory: &Path,
    log_label: &str,
) -> Result<Vec<LoadedLayer>, Box<dyn Error>> {
    let queue = LayerQueue {
        next_layer_index: AtomicUsize::new(0),
        finished_layer_count: AtomicUsize::new(0),
        has_failed: AtomicBool::new(false),
    };
    let started_at = Instant::now();
    let mut thread_results = Vec::with_capacity(LOADING_THREAD_COUNT);
    std::thread::scope(|scope| {
        let mut loading_threads = Vec::with_capacity(LOADING_THREAD_COUNT);
        for _ in 0..LOADING_THREAD_COUNT {
            // A thread needs a closure to start; all the work is in the function.
            loading_threads.push(
                scope.spawn(|| {
                    layers_loaded_from_the_queue(&queue, started_at, directory, log_label)
                }),
            );
        }
        for loading_thread in loading_threads {
            thread_results.push(loading_thread.join());
        }
    });
    let mut loaded_layers = Vec::with_capacity(LAYER_COUNT);
    for thread_result in thread_results {
        match thread_result {
            Ok(Ok(thread_layers)) => loaded_layers.extend(thread_layers),
            Ok(Err(load_failure)) => return Err(load_failure.into()),
            Err(_) => return Err("a layer loading thread panicked".into()),
        }
    }
    Ok(loaded_layers)
}

/// What the loading threads share: which layer is next, how many are done,
/// and whether one failed, after which no thread starts another.
struct LayerQueue {
    next_layer_index: AtomicUsize,
    finished_layer_count: AtomicUsize,
    has_failed: AtomicBool,
}

/// One thread's share: layers taken from the queue until it is empty or a
/// load has failed. Errors cross the thread as text, since a boxed error is
/// not `Send`.
fn layers_loaded_from_the_queue(
    queue: &LayerQueue,
    started_at: Instant,
    directory: &Path,
    log_label: &str,
) -> Result<Vec<LoadedLayer>, String> {
    let mut checkpoint = TernaryCheckpoint::open();
    let mut thread_layers = Vec::new();
    while !queue.has_failed.load(Ordering::Relaxed) {
        let layer_index = queue.next_layer_index.fetch_add(1, Ordering::Relaxed);
        if layer_index >= LAYER_COUNT {
            break;
        }
        let loaded_layer = match loaded_layer(&mut checkpoint, layer_index, directory, log_label) {
            Ok(loaded_layer) => loaded_layer,
            Err(load_failure) => {
                queue.has_failed.store(true, Ordering::Relaxed);
                return Err(format!("layer {layer_index}: {load_failure}"));
            }
        };
        thread_layers.push(loaded_layer);
        let finished = queue.finished_layer_count.fetch_add(1, Ordering::Relaxed) + 1;
        let elapsed_seconds = started_at.elapsed().as_secs_f64();
        eprintln!(
            "[{log_label}] loading progress: {finished} of {LAYER_COUNT} layers ({:.0}%), {elapsed_seconds:.0} s elapsed, about {:.0} s left",
            100.0 * finished as f64 / LAYER_COUNT as f64,
            elapsed_seconds / finished as f64 * (LAYER_COUNT - finished) as f64
        );
    }
    Ok(thread_layers)
}

fn loaded_layer(
    checkpoint: &mut TernaryCheckpoint,
    layer_index: usize,
    directory: &Path,
    log_label: &str,
) -> Result<LoadedLayer, Box<dyn Error>> {
    let layer = BonsaiLayer::read(checkpoint, layer_index);
    let mut prompt = loaded_on_the_neural_engine(
        layer.graph(PROMPT_BLOCK_TOKEN_COUNT)?,
        directory,
        &format!("bonsai_layer_{layer_index}_prompt"),
        log_label,
        EXPECTED_COMPILE_DURATION,
    )?;
    let mut reply = loaded_on_the_neural_engine(
        layer.graph(1)?,
        directory,
        &format!("bonsai_layer_{layer_index}_reply"),
        log_label,
        EXPECTED_COMPILE_DURATION,
    )?;
    let mut summary = program_summary(&mut prompt, layer.merged_weight_count())?;
    add_summary(&mut summary, &program_summary(&mut reply, 0)?);
    Ok(LoadedLayer {
        layer_index,
        programs: LayerPrograms {
            prompt,
            reply,
            state: empty_layer_state(layer_index),
        },
        summary,
    })
}
