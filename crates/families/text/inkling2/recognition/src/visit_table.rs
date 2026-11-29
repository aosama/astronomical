//! The 48-visit schedule of a fixed Inkling 2 loop, read from `config.json`.

use serde_json::Value;

/// Stored decoder layers. The middle twelve run more than once.
pub const PHYSICAL_LAYER_COUNT: usize = 24;

/// First physical layer of the repeated core.
pub const CORE_START_LAYER: usize = 6;

/// One past the last physical layer of the repeated core.
pub const CORE_END_LAYER: usize = 18;

/// How many times the core runs. Prelude and coda run once.
const CORE_PASSES: usize = 3;

/// One execution of every physical layer, counting the repeated core.
pub const VISIT_COUNT: usize = 48;

/// Physical layers whose attention sees the whole context. Each core member
/// of this set runs once per pass, so the visit count is eight, not four.
pub const FULL_ATTENTION_PHYSICAL_LAYERS: [usize; 4] = [5, 11, 17, 23];

const UNPADDED_VOCABULARY_SIZE: u32 = 200_058;

const END_OF_SEQUENCE_TOKEN_ID: u32 = 200_006;

/// Why a config is not a fixed Inkling 2 loop this crate can schedule.
#[derive(Debug, PartialEq, Eq)]
pub enum InklingLoopConfigError {
    /// `model_type` is not `inkling2_loop`.
    NotThisModel,
    /// `loop_config.is_varloop` is true. A variable pass count is a
    /// different serving schedule, and this onboard refuses it.
    VariableLoop,
    /// The loop bounds or pass count are not the fixed schedule.
    UnexpectedLoopShape,
}

/// One execution of a physical layer, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InklingVisit {
    pub visit_index: usize,
    pub physical_layer: usize,
    /// Zero for the prelude and the coda. Zero, one, or two inside the core.
    pub pass_index: usize,
    pub is_full_attention: bool,
    pub is_core: bool,
    /// Layer 0's checkpoint has no `attention_input.query`.
    pub has_attention_input_query: bool,
}

/// The loop facts a later forward needs, and the drafter tap ids it must
/// not execute. Tap 48 is the final norm, not a visit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedInklingLoop {
    pub visits: Vec<InklingVisit>,
    pub unpadded_vocabulary_size: u32,
    pub end_of_sequence_token_id: u32,
    pub target_layer_ids: Vec<u32>,
}

/// Parses a fixed loop. A variable loop and any other model type are errors.
pub fn parsed_loop(config_value: &Value) -> Result<ParsedInklingLoop, InklingLoopConfigError> {
    if config_value.get("model_type").and_then(Value::as_str) != Some("inkling2_loop") {
        return Err(InklingLoopConfigError::NotThisModel);
    }
    let text_config = config_value
        .get("text_config")
        .ok_or(InklingLoopConfigError::UnexpectedLoopShape)?;
    let loop_config = text_config
        .get("loop_config")
        .ok_or(InklingLoopConfigError::UnexpectedLoopShape)?;
    if loop_config
        .get("is_varloop")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Err(InklingLoopConfigError::VariableLoop);
    }
    confirm_fixed_shape(text_config, loop_config)?;
    let end_of_sequence_token_id = json_u32(config_value, "eos_token_id")
        .filter(|token_id| *token_id == END_OF_SEQUENCE_TOKEN_ID)
        .ok_or(InklingLoopConfigError::UnexpectedLoopShape)?;
    Ok(ParsedInklingLoop {
        visits: build_visits(),
        unpadded_vocabulary_size: UNPADDED_VOCABULARY_SIZE,
        end_of_sequence_token_id,
        target_layer_ids: target_layer_ids(config_value),
    })
}

fn confirm_fixed_shape(
    text_config: &Value,
    loop_config: &Value,
) -> Result<(), InklingLoopConfigError> {
    let matches = json_usize(text_config, "num_hidden_layers") == Some(PHYSICAL_LAYER_COUNT)
        && json_usize(loop_config, "core_start") == Some(CORE_START_LAYER)
        && json_usize(loop_config, "core_end") == Some(CORE_END_LAYER)
        && json_usize(loop_config, "num_passes") == Some(CORE_PASSES)
        && json_usize(text_config, "unpadded_vocab_size")
            == Some(UNPADDED_VOCABULARY_SIZE as usize);
    if matches {
        Ok(())
    } else {
        Err(InklingLoopConfigError::UnexpectedLoopShape)
    }
}

fn json_usize(document: &Value, key: &str) -> Option<usize> {
    json_u32(document, key).and_then(|value| usize::try_from(value).ok())
}

fn json_u32(document: &Value, key: &str) -> Option<u32> {
    document
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
}

fn target_layer_ids(config_value: &Value) -> Vec<u32> {
    config_value
        .get("mtp_config")
        .and_then(|mtp_config| mtp_config.get("target_layer_ids"))
        .and_then(Value::as_array)
        .map(|ids| {
            ids.iter()
                .filter_map(Value::as_u64)
                .filter_map(|id| u32::try_from(id).ok())
                .collect()
        })
        .unwrap_or_default()
}

fn build_visits() -> Vec<InklingVisit> {
    let mut visits = Vec::with_capacity(VISIT_COUNT);
    push_once(&mut visits, 0, CORE_START_LAYER, false);
    for pass_index in 0..CORE_PASSES {
        push_once(&mut visits, CORE_START_LAYER, CORE_END_LAYER, true);
        let pass_start = visits.len() - (CORE_END_LAYER - CORE_START_LAYER);
        for visit in &mut visits[pass_start..] {
            visit.pass_index = pass_index;
        }
    }
    push_once(&mut visits, CORE_END_LAYER, PHYSICAL_LAYER_COUNT, false);
    visits
}

fn push_once(visits: &mut Vec<InklingVisit>, start_layer: usize, end_layer: usize, is_core: bool) {
    for physical_layer in start_layer..end_layer {
        let visit_index = visits.len();
        visits.push(InklingVisit {
            visit_index,
            physical_layer,
            pass_index: 0,
            is_full_attention: FULL_ATTENTION_PHYSICAL_LAYERS.contains(&physical_layer),
            is_core,
            has_attention_input_query: physical_layer != 0,
        });
    }
}
