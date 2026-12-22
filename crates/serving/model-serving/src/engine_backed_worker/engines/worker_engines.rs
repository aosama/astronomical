//! The engines one worker hosts, named once.
//!
//! A worker serves one autoregressive model at a time, or an image, an
//! embeddings, a decisions or a speech model, and builds each through a model
//! factory. Those are seven types, and every part of the worker needs all of
//! them with the bounds that tie them together. Bundled as associated types
//! of one trait, each part of the worker names one parameter,
//! `impl<Engines: WorkerEngines> EngineBackedWorker<Engines>`, instead of
//! restating seven parameters and their bounds in every file.

use std::marker::PhantomData;
use std::path::Path;

use ipc_protocol::WorkerModelConfiguration;

use crate::model_generation_processor::ModelGenerationProcessor;
use crate::{
    EnginePlacement, ImageGenerationEngine, ImageGenerationUnavailableEngine, InferenceEngine,
};

/// Unloaded runtime selected by the model factory for one typed model configuration.
pub enum ModelFactoryRuntime<
    Processor,
    Engine,
    ImageEngine = ImageGenerationUnavailableEngine,
    EmbeddingEngine = crate::EmbeddingUnavailableEngine,
    DecisionsEngine = crate::DecisionUnavailableEngine,
    TextToSpeechEngine = crate::SpeechUnavailableEngine,
    SpeechToTextEngine = crate::TranscriptionUnavailableEngine,
> {
    Autoregressive {
        processor: Processor,
        engine: Engine,
        /// The startup placement this runtime was built under. The worker
        /// adopts it when the runtime loads.
        engine_placement: EnginePlacement,
    },
    Image(ImageEngine),
    Embeddings(EmbeddingEngine),
    Decisions(DecisionsEngine),
    Speech(TextToSpeechEngine),
    Transcription(SpeechToTextEngine),
}

impl<
    Processor,
    Engine,
    ImageEngine,
    EmbeddingsEngine,
    DecisionsEngine,
    TextToSpeechEngine,
    SpeechToTextEngine,
>
    ModelFactoryRuntime<
        Processor,
        Engine,
        ImageEngine,
        EmbeddingsEngine,
        DecisionsEngine,
        TextToSpeechEngine,
        SpeechToTextEngine,
    >
{
    #[must_use]
    pub fn autoregressive(
        processor: Processor,
        engine: Engine,
        engine_placement: EnginePlacement,
    ) -> Self {
        Self::Autoregressive {
            processor,
            engine,
            engine_placement,
        }
    }
}

/// Factory that creates a new processor and engine for a selected model directory.
pub trait ModelFactory<
    Processor,
    Engine,
    ImageEngine = ImageGenerationUnavailableEngine,
    EmbeddingsEngine = crate::EmbeddingUnavailableEngine,
    DecisionsEngine = crate::DecisionUnavailableEngine,
    TextToSpeechEngine = crate::SpeechUnavailableEngine,
    SpeechToTextEngine = crate::TranscriptionUnavailableEngine,
>: Send + Sync + 'static
{
    /// Creates one unloaded runtime for the exact tagged model configuration.
    ///
    /// A failure reason is delivered to the local API caller, so it must be
    /// bounded and must not expose local filesystem paths or native errors.
    #[allow(clippy::type_complexity)]
    fn create(
        &self,
        model_directory: &str,
        model_configuration: WorkerModelConfiguration,
    ) -> impl std::future::Future<
        Output = Result<
            ModelFactoryRuntime<
                Processor,
                Engine,
                ImageEngine,
                EmbeddingsEngine,
                DecisionsEngine,
                TextToSpeechEngine,
                SpeechToTextEngine,
            >,
            String,
        >,
    > + Send;

    /// Updates the complete process-global limit pair used by a future lazy model load.
    fn update_mlx_memory_limits(
        &mut self,
        _effective_mlx_memory_ceiling_bytes: u64,
        _mlx_buffer_cache_limit_bytes: u64,
    ) {
    }

    /// Records how far the next model may be raised to serve at its floor
    /// (#1902). Factories whose engines refuse a too-low ceiling at load use it
    /// to plan that load at the floor instead; the default ignores it.
    fn update_floor_raise_limit(&mut self, _floor_raise_limit_bytes: u64) {}

    /// Returns the global astro SSD prompt cache root directory, if the factory manages one.
    ///
    /// `None` means the factory does not own an `astro_ssd_prompt_cache` (e.g. the `()` unit factory).
    /// The daemon uses this to compute the target path for `astro_ssd_prompt_cache` clear
    /// operations when no model is currently loaded.
    fn global_astro_ssd_prompt_cache_root_directory(&self) -> Option<&Path> {
        None
    }

    /// Whether worker control operations should emit timing attribution.
    fn performance_attribution_enabled(&self) -> bool {
        false
    }
}

impl<
    Processor,
    Engine,
    ImageEngine,
    EmbeddingsEngine,
    DecisionsEngine,
    TextToSpeechEngine,
    SpeechToTextEngine,
>
    ModelFactory<
        Processor,
        Engine,
        ImageEngine,
        EmbeddingsEngine,
        DecisionsEngine,
        TextToSpeechEngine,
        SpeechToTextEngine,
    > for ()
{
    async fn create(
        &self,
        _model_directory: &str,
        _model_configuration: WorkerModelConfiguration,
    ) -> Result<
        ModelFactoryRuntime<
            Processor,
            Engine,
            ImageEngine,
            EmbeddingsEngine,
            DecisionsEngine,
            TextToSpeechEngine,
            SpeechToTextEngine,
        >,
        String,
    > {
        Err("model swapping is unavailable because no model factory was configured".to_owned())
    }
}

/// The engines, the processor and the factory of one kind of worker.
pub trait WorkerEngines: 'static {
    /// Turns protocol requests into the autoregressive engine's requests.
    type Processor: ModelGenerationProcessor + Send + 'static;
    /// The autoregressive engine.
    type Engine: InferenceEngine<Request = <Self::Processor as ModelGenerationProcessor>::InferenceRequest>
        + Send
        + 'static;
    type ImageEngine: ImageGenerationEngine;
    type EmbeddingsEngine: crate::EmbeddingEngine;
    type DecisionsEngine: crate::DecisionEngine;
    type TextToSpeechEngine: crate::SpeechEngine;
    type SpeechToTextEngine: crate::TranscriptionEngine;
    /// Builds a runtime of any of the kinds above for a model swap.
    type Factory: ModelFactory<
            Self::Processor,
            Self::Engine,
            Self::ImageEngine,
            Self::EmbeddingsEngine,
            Self::DecisionsEngine,
            Self::TextToSpeechEngine,
            Self::SpeechToTextEngine,
        > + Send
        + 'static;
}

/// What the worker's processor makes of the autoregressive engine's output.
pub(crate) type RequestOutputOf<Engines> =
    <<Engines as WorkerEngines>::Processor as ModelGenerationProcessor>::RequestOutput;

/// The autoregressive engine's request, as the worker's processor builds it.
pub(crate) type InferenceRequestOf<Engines> =
    <<Engines as WorkerEngines>::Processor as ModelGenerationProcessor>::InferenceRequest;

/// The runtime a worker of these engines has loaded.
pub(crate) type LoadedRuntimeOf<Engines> = crate::engine_backed_worker::LoadedRuntime<
    <Engines as WorkerEngines>::Processor,
    <Engines as WorkerEngines>::Engine,
    <Engines as WorkerEngines>::ImageEngine,
    <Engines as WorkerEngines>::EmbeddingsEngine,
    <Engines as WorkerEngines>::DecisionsEngine,
    <Engines as WorkerEngines>::TextToSpeechEngine,
    <Engines as WorkerEngines>::SpeechToTextEngine,
>;

/// What the factory of these engines builds for a model swap.
pub(crate) type ModelFactoryRuntimeOf<Engines> = crate::engine_backed_worker::ModelFactoryRuntime<
    <Engines as WorkerEngines>::Processor,
    <Engines as WorkerEngines>::Engine,
    <Engines as WorkerEngines>::ImageEngine,
    <Engines as WorkerEngines>::EmbeddingsEngine,
    <Engines as WorkerEngines>::DecisionsEngine,
    <Engines as WorkerEngines>::TextToSpeechEngine,
    <Engines as WorkerEngines>::SpeechToTextEngine,
>;

/// A replacement runtime a model swap has loaded for these engines.
pub(in crate::engine_backed_worker) type LoadedReplacementOf<Engines> =
    crate::engine_backed_worker::model_swap::LoadedReplacement<Engines>;

/// The engines a worker hosts, named by type in the order `LoadedRuntime`
/// and `ModelFactory` take them. Only a type: no value of it is ever made,
/// so its markers hold the types and nothing else. They are: an autoregressive processor and engine, the factory that builds
/// runtimes on a model swap (none by default), and the other kinds of engine,
/// unavailable unless named.
pub struct FactoryEngines<
    Processor,
    Engine,
    Factory = (),
    ImageEngine = crate::ImageGenerationUnavailableEngine,
    EmbeddingsEngine = crate::EmbeddingUnavailableEngine,
    DecisionsEngine = crate::DecisionUnavailableEngine,
    TextToSpeechEngine = crate::SpeechUnavailableEngine,
    SpeechToTextEngine = crate::TranscriptionUnavailableEngine,
>(
    PhantomData<(Processor, Engine, Factory)>,
    PhantomData<(ImageEngine, EmbeddingsEngine)>,
    PhantomData<(DecisionsEngine, TextToSpeechEngine, SpeechToTextEngine)>,
);

impl<
    Processor,
    Engine,
    Factory,
    ImageEngine,
    EmbeddingsEngine,
    DecisionsEngine,
    TextToSpeechEngine,
    SpeechToTextEngine,
> WorkerEngines
    for FactoryEngines<
        Processor,
        Engine,
        Factory,
        ImageEngine,
        EmbeddingsEngine,
        DecisionsEngine,
        TextToSpeechEngine,
        SpeechToTextEngine,
    >
where
    Processor: ModelGenerationProcessor + Send + 'static,
    Engine: InferenceEngine<Request = Processor::InferenceRequest> + Send + 'static,
    Factory: ModelFactory<
            Processor,
            Engine,
            ImageEngine,
            EmbeddingsEngine,
            DecisionsEngine,
            TextToSpeechEngine,
            SpeechToTextEngine,
        > + Send
        + 'static,
    ImageEngine: ImageGenerationEngine + 'static,
    EmbeddingsEngine: crate::EmbeddingEngine + 'static,
    DecisionsEngine: crate::DecisionEngine + 'static,
    TextToSpeechEngine: crate::SpeechEngine + 'static,
    SpeechToTextEngine: crate::TranscriptionEngine + 'static,
{
    type Processor = Processor;
    type Engine = Engine;
    type ImageEngine = ImageEngine;
    type EmbeddingsEngine = EmbeddingsEngine;
    type DecisionsEngine = DecisionsEngine;
    type TextToSpeechEngine = TextToSpeechEngine;
    type SpeechToTextEngine = SpeechToTextEngine;
    type Factory = Factory;
}

/// A worker given one autoregressive engine directly: no factory, so no
/// model swaps, and none of the other kinds of engine.
pub type DirectEngines<Processor, Engine> = FactoryEngines<Processor, Engine>;
