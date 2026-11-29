//! Loading Inkling 2 Mini for its contracts (issue #2772).

use std::path::PathBuf;

use config::AstronomicalConfig;
use inkling2::{ForwardObservations, Inkling2Model, VisitEvaluation};
use mlx_bridge::MlxArray;
use model_serving::{PerformanceAttribution, RequestDecoderStateStack};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

const MODEL_ID: &str = "mlx-community/Inkling-2-Mini-4bit";
/// The whole pack stays in memory for these contracts: about 16 GB of
/// weights plus one prompt chunk's working buffers.
const MLX_MEMORY_LIMIT_BYTES: usize = 34 * 1_073_741_824;
const MLX_BUFFER_CACHE_LIMIT_BYTES: usize = 1_073_741_824;

pub(super) struct LoadedInkling2 {
    pub(super) runtime: MlxRuntime,
    pub(super) model: Inkling2Model,
}

/// Finds the pack under the configured model directories. The family is not
/// in the family list yet, so discovery does not know it; the pack is found
/// by its folder.
pub(super) fn inkling2_model_directory() -> PathBuf {
    let astronomical_config = AstronomicalConfig::load_from_development_location()
        .expect("the standard Astronomical configuration should load for model acceptance");
    for model_directory_root in astronomical_config.model_directories() {
        let pack_directory = model_directory_root.join(MODEL_ID);
        if pack_directory.join("config.json").is_file() {
            return pack_directory;
        }
    }
    panic!("no configured model directory contains {MODEL_ID}");
}

pub(super) fn load_inkling2() -> LoadedInkling2 {
    let memory_limits = MlxMemoryLimits::new(MLX_MEMORY_LIMIT_BYTES, MLX_BUFFER_CACHE_LIMIT_BYTES)
        .expect("the MLX memory limits should be valid");
    let runtime = MlxRuntime::initialize(memory_limits).expect("the runtime should initialize");
    let model = Inkling2Model::load(&runtime, &inkling2_model_directory())
        .expect("Inkling 2 Mini should load");
    LoadedInkling2 { runtime, model }
}

pub(super) fn empty_decoder_state(loaded: &LoadedInkling2) -> RequestDecoderStateStack {
    RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout(
        loaded.model.decoder_state_layout(),
    )
    .expect("the visit layout builds a decoder state")
}

/// Reads `token_ids` as one chunk on top of whatever `decoder_state` holds.
pub(super) fn forward_tokens(
    loaded: &LoadedInkling2,
    token_ids: &[i32],
    decoder_state: &mut RequestDecoderStateStack,
    observations: &mut ForwardObservations,
) -> MlxArray {
    let embeddings = loaded
        .model
        .embed_tokens(&loaded.runtime, token_ids)
        .expect("the tokens embed");
    loaded
        .model
        .forward_chunk(
            &loaded.runtime,
            &embeddings,
            decoder_state,
            VisitEvaluation::AfterEachVisit,
            observations,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("the forward runs")
}

/// The scored logits of the chunk's last token.
pub(super) fn last_token_logits(loaded: &LoadedInkling2, chunk_rows: &MlxArray) -> Vec<f32> {
    let logits = loaded
        .model
        .scored_logits(&loaded.runtime, chunk_rows)
        .expect("the logits build")
        .to_vec_f32()
        .expect("the logits read back");
    let vocabulary_size = loaded.model.configuration().scored_vocabulary_size as usize;
    logits[logits.len() - vocabulary_size..].to_vec()
}

pub(super) fn highest_scoring_token(logits: &[f32]) -> i32 {
    let mut best_token_id = 0;
    for (token_id, logit) in logits.iter().enumerate() {
        if *logit > logits[best_token_id] {
            best_token_id = token_id;
        }
    }
    best_token_id as i32
}

/// The token ids one entry of the reference fixture lists.
pub(super) fn reference_token_ids(token_id_list: &serde_json::Value) -> Vec<u32> {
    let listed_token_ids = token_id_list.as_array().expect("a token id list");
    let mut token_ids = Vec::with_capacity(listed_token_ids.len());
    for listed_token_id in listed_token_ids {
        let token_id = listed_token_id.as_u64().expect("a token id is a number");
        token_ids.push(u32::try_from(token_id).expect("a token id fits u32"));
    }
    token_ids
}

/// One user question, decoded greedily, built from the JSON the daemon
/// sends. A thinking budget of zero asks for a direct answer.
pub(super) fn greedy_chat_command(
    model_id: &str,
    question: &str,
    thinking_budget: Option<u16>,
) -> ipc_protocol::ChatGenerationCommand {
    serde_json::from_value(serde_json::json!({
        "request_id": 1,
        "model": model_id,
        "messages": [{"role": "user", "content": question}],
        "tools": [],
        "tool_choice": {"kind": "auto"},
        "settings": {
            "max_output_tokens": 128,
            "temperature_thousandths": 0,
            "top_p_thousandths": null,
            "seed": null,
            "thinking_budget": thinking_budget,
        },
    }))
    .expect("the chat command is well formed")
}
