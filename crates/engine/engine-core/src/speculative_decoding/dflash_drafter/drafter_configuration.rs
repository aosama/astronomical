//! A DFlash drafter's `config.json`, read strictly.
//!
//! Two generations share one design. DFlash (`DFlashDraftModel`) is a few
//! layers that attend to fused target hidden rows; DFlash2
//! (`DFlash2DraftModel`) adds a grouped dynamic convolution around each
//! sublayer and a candidate selector, exactly as z-lab's reference subclasses
//! the one from the other.
//!
//! The drafter is not a standalone model: it reads the target's embedding,
//! head and hidden-state taps. Everything that shapes its forward pass is
//! checked here once, and anything this port does not implement (logit
//! soft-capping, scaled embeddings or outputs, rope scaling) is refused by
//! name instead of being silently ignored.

use serde_json::Value;
use thiserror::Error;

use super::drafter_configuration_fields::{
    SPECULATORS_DFLASH_ALGORITHM, SPECULATORS_DFLASH2_ALGORITHM, final_logit_softcapping, integer,
    integer_list, is_dflash_configuration_document, layer_attention, number, optional_integer,
    read_generation, refuse_unimplemented_fields, rope_theta, selector_softcap_mode,
    speculators_algorithm,
};

/// Candidates a drafter without a selector keeps at each slot for the draft
/// tree to search: the selector's own top-k on every published DFlash2
/// checkpoint, and TensorFold's `head_topk`.
pub const HEAD_ONLY_CANDIDATE_COUNT: i32 = 16;

/// Which drafter design a checkpoint declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrafterGeneration {
    /// `DFlashDraftModel`: attention and MLP layers only.
    DFlash,
    /// `DFlash2DraftModel`: adds the convolutions and the candidate selector.
    DFlash2,
}

/// How one drafter layer attends to the fused target context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrafterLayerAttention {
    /// Keeps only the last `sliding_window - 1` context rows.
    SlidingWindow,
    /// Keeps every context row.
    Full,
}

/// DFlash2's grouped dynamic causal convolution, the same in every layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupedConvolutionShape {
    pub kernel_size: i32,
    pub group_size: i32,
    /// Channels convolved: the drafter's hidden width.
    pub channel_count: i32,
}

impl GroupedConvolutionShape {
    /// Convolution groups across the channels.
    pub fn group_count(&self) -> i32 {
        self.channel_count / self.group_size
    }
}

/// DFlash2's candidate selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CandidateSelectorShape {
    pub rank: i32,
    /// Candidates kept per proposal position before the selector walks a path.
    pub candidate_count: i32,
}

/// Where `final_logit_softcapping` (`cap * tanh(x / cap)`) is applied in the
/// candidate selector relative to the bilinear edge correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SelectorSoftcapMode {
    /// Softcap unary head logits before adding selector edge scores (SGLang default).
    #[default]
    BeforeCorrection,
    /// Keep unary head logits raw, add selector edge scores, then softcap the sum
    /// (used by `incoai/Inkling-2-Mini-DFlash2`).
    AfterCorrection,
}

/// Which boundary `target_tap_layer_ids` index on a multi-lane (Qwen4 / Flash-Next)
/// target. Single-stream targets always capture post-layer hidden states at
/// `target_tap_layer_ids` unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiLaneTapIndexing {
    /// SGLang / `dflash_config` (`target_layer_ids`): layer `L` names the
    /// output *after* layer `L`, captured from layer `L + 1`'s attention
    /// hyper-connection (`block_input`) or the final `hyper_connection_mixer`
    /// when `L + 1 == target_layer_count`.
    PostLayer,
    /// vLLM Speculators / `speculators_config` (`aux_hidden_state_layer_ids`
    /// with `aux_hidden_state = "hc_mix"`): `k` names layer `k`'s own attention
    /// hyper-connection input (`0..target_layer_count`), or the final
    /// `hyper_connection_mixer` when `k == target_layer_count`.
    PreLayer,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DFlashDrafterConfiguration {
    pub generation: DrafterGeneration,
    pub hidden_size: i32,
    pub layer_count: i32,
    pub attention_head_count: i32,
    pub key_value_head_count: i32,
    pub head_dimension: i32,
    pub intermediate_size: i32,
    pub vocabulary_size: i32,
    pub rms_norm_epsilon: f32,
    pub rope_theta: f32,
    /// Sliding window width when any layer uses sliding attention; `None` when
    /// every layer uses full attention and `sliding_window` is null or omitted.
    pub sliding_window: Option<i32>,
    pub layer_attention: Vec<DrafterLayerAttention>,
    /// The checkpoint's `is_causal`, or None when it does not say.
    declared_block_causality: Option<bool>,
    /// Rows a drafting pass fills: the anchor token plus `block_size - 1`
    /// masked slots, which become the proposals.
    pub block_size: i32,
    pub mask_token_id: u32,
    /// Target tap layer indices declared by the checkpoint (interpreted via
    /// `multi_lane_tap_indexing` on multi-lane targets, or as 0-based post-layer
    /// indices on single-stream targets).
    pub target_tap_layer_ids: Vec<i32>,
    /// Whether `target_tap_layer_ids` use SGLang's post-layer convention or
    /// vLLM Speculators' pre-layer `hc_mix` convention on multi-lane targets.
    pub multi_lane_tap_indexing: MultiLaneTapIndexing,
    /// Target layer count declared by the checkpoint, or `None` when the
    /// exporter left `num_target_layers` null and defers bounds checks to
    /// pairing against the runtime target.
    pub target_layer_count: Option<i32>,
    /// Present for DFlash2 only.
    pub convolution: Option<GroupedConvolutionShape>,
    /// Present for DFlash2 only.
    pub candidate_selector: Option<CandidateSelectorShape>,
    /// Positive logit softcap (`cap * tanh(x / cap)`), or `None` when disabled.
    pub final_logit_softcapping: Option<f32>,
    /// Whether `final_logit_softcapping` applies before or after the selector's
    /// edge correction.
    pub selector_softcap_mode: SelectorSoftcapMode,
}

/// Why a drafter configuration was refused.
#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum DFlashDrafterConfigurationError {
    #[error("the drafter declares neither DFlashDraftModel nor DFlash2DraftModel")]
    Architecture,
    #[error("the drafter configuration is missing or has a malformed `{field}`")]
    Field { field: &'static str },
    #[error("the drafter configuration sets `{field}`, which this drafter does not implement")]
    Unsupported { field: &'static str },
    #[error("the drafter configuration is inconsistent: {description}")]
    Inconsistent { description: String },
}

impl DFlashDrafterConfiguration {
    /// True when `document` declares a DFlash or DFlash2 configuration section
    /// (`dflash_config` or `speculators_config` with algorithm `dflash`/`dflash2`).
    #[must_use]
    pub fn is_drafter_config_document(document: &Value) -> bool {
        is_dflash_configuration_document(document)
    }

    pub fn from_config_document(document: &Value) -> Result<Self, DFlashDrafterConfigurationError> {
        let generation = read_generation(document)?;
        let layout = resolve_config_layout(document, generation)?;
        refuse_unimplemented_fields(layout.model_container(), layout.drafting_container())?;
        let model_shape = read_model_shape(&layout, generation)?;
        refuse_mismatched_speculator_overrides(document, &model_shape)?;
        let drafting_shape = read_drafting_shape(&layout, generation, model_shape.hidden_size)?;
        let configuration = Self::from_parts(generation, model_shape, drafting_shape);
        configuration.check_consistency()?;
        Ok(configuration)
    }

    fn from_parts(
        generation: DrafterGeneration,
        model_shape: ModelShape,
        drafting_shape: DraftingShape,
    ) -> Self {
        let second_generation_parts = drafting_shape.second_generation_parts;
        Self {
            generation,
            hidden_size: model_shape.hidden_size,
            layer_count: model_shape.layer_count,
            attention_head_count: model_shape.attention_head_count,
            key_value_head_count: model_shape.key_value_head_count,
            head_dimension: model_shape.head_dimension,
            intermediate_size: model_shape.intermediate_size,
            vocabulary_size: model_shape.vocabulary_size,
            rms_norm_epsilon: model_shape.rms_norm_epsilon,
            rope_theta: model_shape.rope_theta,
            sliding_window: model_shape.sliding_window,
            layer_attention: model_shape.layer_attention,
            declared_block_causality: model_shape.declared_block_causality,
            block_size: drafting_shape.block_size,
            mask_token_id: drafting_shape.mask_token_id,
            target_tap_layer_ids: drafting_shape.target_tap_layer_ids,
            multi_lane_tap_indexing: drafting_shape.multi_lane_tap_indexing,
            target_layer_count: model_shape.target_layer_count,
            convolution: second_generation_parts.convolution,
            candidate_selector: second_generation_parts.candidate_selector,
            final_logit_softcapping: drafting_shape.final_logit_softcapping,
            selector_softcap_mode: drafting_shape.selector_softcap_mode,
        }
    }

    /// Logit softcap applied to unary head logits before edge scoring (or for a
    /// head-only DFlash drafter without a selector).
    #[must_use]
    pub fn pre_edge_logit_softcap(&self) -> Option<f32> {
        let cap = self.final_logit_softcapping?;
        if self.candidate_selector.is_none()
            || self.selector_softcap_mode == SelectorSoftcapMode::BeforeCorrection
        {
            Some(cap)
        } else {
            None
        }
    }

    /// Logit softcap applied after adding selector edge scores (`AfterCorrection`).
    #[must_use]
    pub fn post_edge_logit_softcap(&self) -> Option<f64> {
        let cap = self.final_logit_softcapping?;
        if self.candidate_selector.is_some()
            && self.selector_softcap_mode == SelectorSoftcapMode::AfterCorrection
        {
            Some(f64::from(cap))
        } else {
            None
        }
    }

    /// Width of the concatenated target taps the fusion projection reads.
    pub fn tap_width(&self) -> i32 {
        self.hidden_size * self.target_tap_layer_ids.len() as i32
    }

    /// Maps `target_tap_layer_ids` to the multi-lane (Qwen4 / Flash-Next)
    /// `attn_hyper_connection` layer index (`0..target_layer_count`) or
    /// `target_layer_count` (final `hyper_connection_mixer`) where each tap's
    /// single-stream `hc_mix` state is produced.
    #[must_use]
    pub fn multi_lane_capture_layer_ids(&self) -> Vec<i32> {
        match self.multi_lane_tap_indexing {
            MultiLaneTapIndexing::PostLayer => self
                .target_tap_layer_ids
                .iter()
                .map(|&layer_id| layer_id.saturating_add(1))
                .collect(),
            MultiLaneTapIndexing::PreLayer => self.target_tap_layer_ids.clone(),
        }
    }

    /// Proposals the trained block holds: every block row after the anchor.
    /// A tree round drafts a longer block (`tree_block_row_count`).
    pub fn proposal_count(&self) -> i32 {
        self.block_size - 1
    }

    /// Whether block rows in layer `layer_index` see only earlier block rows.
    ///
    /// The reference's rule: a declared `is_causal` applies to every layer;
    /// without one, sliding-window layers are causal and full-attention layers
    /// see the whole block. Every published DFlash2 checkpoint declares false;
    /// the published DFlash checkpoints declare nothing, which makes their
    /// sliding layers causal and their one full layer two-way.
    pub fn layer_block_is_causal(&self, layer_index: usize) -> bool {
        match self.declared_block_causality {
            Some(declared) => declared,
            None => self.layer_attention[layer_index] == DrafterLayerAttention::SlidingWindow,
        }
    }

    /// Candidates kept at each slot for the draft tree: the selector's top-k,
    /// or `HEAD_ONLY_CANDIDATE_COUNT` for a drafter without one.
    pub fn lattice_candidate_count(&self) -> i32 {
        match self.candidate_selector {
            Some(selector) => selector.candidate_count,
            None => HEAD_ONLY_CANDIDATE_COUNT,
        }
    }

    /// Context rows the drafter can ever attend to, or `None` when a layer
    /// attends to the whole context. With every layer on a sliding window,
    /// rows older than the window are never read, so a caller holding
    /// target taps for the drafter needs only this many of the newest.
    pub fn context_row_limit(&self) -> Option<i32> {
        for layer_attention in &self.layer_attention {
            if *layer_attention == DrafterLayerAttention::Full {
                return None;
            }
        }
        self.sliding_window.map(|window| window - 1)
    }

    fn check_consistency(&self) -> Result<(), DFlashDrafterConfigurationError> {
        if let Some(description) = self
            .first_shape_or_vocabulary_problem()
            .or_else(|| self.first_target_tap_problem())
        {
            return Err(DFlashDrafterConfigurationError::Inconsistent {
                description: description.to_owned(),
            });
        }
        Ok(())
    }

    fn first_shape_or_vocabulary_problem(&self) -> Option<&'static str> {
        // A zero group or kernel size would divide by zero or build a
        // convolution with no taps when the weights bind, so it is refused
        // here as a malformed download rather than crashing the worker.
        let convolution_is_empty = self
            .convolution
            .is_some_and(|convolution| convolution.group_size < 1 || convolution.kernel_size < 1);
        let convolution_does_not_divide = self
            .convolution
            .is_some_and(|convolution| self.hidden_size % convolution.group_size.max(1) != 0);
        let selector_is_out_of_range = self.candidate_selector.is_some_and(|selector| {
            selector.candidate_count < 1 || selector.candidate_count > self.vocabulary_size
        });
        [
            (
                self.layer_attention.len() != self.layer_count as usize,
                "layer_types must name every layer",
            ),
            (
                self.attention_head_count % self.key_value_head_count.max(1) != 0,
                "attention heads must be a multiple of key-value heads",
            ),
            (
                convolution_is_empty,
                "conv_group_size and conv_kernel_size must be at least 1",
            ),
            (
                convolution_does_not_divide,
                "conv_group_size must divide hidden_size",
            ),
            (
                self.block_size < 2,
                "block_size must leave at least one proposal",
            ),
            (
                self.sliding_window.is_some_and(|window| window < 2),
                "sliding_window must keep at least one context row",
            ),
            (
                selector_is_out_of_range,
                "selector_top_k must be within the vocabulary",
            ),
            (
                self.lattice_candidate_count() > self.vocabulary_size,
                "the vocabulary must hold the candidates kept at each slot",
            ),
            (
                self.mask_token_id as i32 >= self.vocabulary_size,
                "mask_token_id must be within the vocabulary",
            ),
        ]
        .into_iter()
        .find_map(|(is_problem, description)| is_problem.then_some(description))
    }

    fn first_target_tap_problem(&self) -> Option<&'static str> {
        if self.target_tap_layer_ids.is_empty() {
            return Some("target_layer_ids must name at least one layer");
        }
        if self
            .target_tap_layer_ids
            .iter()
            .any(|&layer_id| layer_id < 0)
        {
            return Some("target_layer_ids must be non-negative");
        }
        if self.multi_lane_tap_indexing == MultiLaneTapIndexing::PostLayer
            && self.target_tap_layer_ids.contains(&i32::MAX)
        {
            return Some("target_layer_ids must be below i32::MAX");
        }
        if let Some(layer_count) = self.target_layer_count {
            // Allow `0..=layer_count` so checkpoints that capture the target's
            // post-final-norm hidden state at `layer_count` (e.g. Inkling-2's
            // `[5, 23, 41, 48]` with `num_target_layers = 48`) parse cleanly;
            // `DrafterPairing::target_layers_match` gates whether the target
            // actually supports that final-norm tap.
            let out_of_range = self
                .target_tap_layer_ids
                .iter()
                .any(|layer_id| !(0..=layer_count).contains(layer_id));
            if out_of_range {
                return Some("target_layer_ids must be within num_target_layers");
            }
        }
        None
    }
}

/// Which schema a drafter `config.json` uses: z-lab's flat document with
/// `dflash_config`, or vLLM Speculators' `speculators_config` with transformer
/// dimensions nested under `transformer_layer_config`.
enum ConfigLayout<'doc> {
    ZLab {
        document: &'doc Value,
        dflash: &'doc Value,
    },
    Speculators {
        document: &'doc Value,
        transformer: &'doc Value,
    },
}

impl<'doc> ConfigLayout<'doc> {
    fn model_container(&self) -> &'doc Value {
        match self {
            Self::ZLab { document, .. } => document,
            Self::Speculators { transformer, .. } => transformer,
        }
    }

    fn drafting_container(&self) -> &'doc Value {
        match self {
            Self::ZLab { dflash, .. } => dflash,
            Self::Speculators { document, .. } => document,
        }
    }

    fn tap_layer_field(&self) -> &'static str {
        match self {
            Self::ZLab { .. } => "target_layer_ids",
            Self::Speculators { .. } => "aux_hidden_state_layer_ids",
        }
    }

    fn multi_lane_tap_indexing(&self) -> MultiLaneTapIndexing {
        match self {
            Self::ZLab { .. } => MultiLaneTapIndexing::PostLayer,
            Self::Speculators { .. } => MultiLaneTapIndexing::PreLayer,
        }
    }
}

fn resolve_config_layout(
    document: &Value,
    generation: DrafterGeneration,
) -> Result<ConfigLayout<'_>, DFlashDrafterConfigurationError> {
    if let Some(dflash) = document.get("dflash_config") {
        return Ok(ConfigLayout::ZLab { document, dflash });
    }
    if document.get("speculators_config").is_none() {
        return Err(DFlashDrafterConfigurationError::Field {
            field: "dflash_config",
        });
    }
    validate_speculators_algorithm(document, generation)?;
    let transformer = document
        .get("transformer_layer_config")
        .filter(|value| value.is_object())
        .ok_or(DFlashDrafterConfigurationError::Field {
            field: "transformer_layer_config",
        })?;
    Ok(ConfigLayout::Speculators {
        document,
        transformer,
    })
}

fn validate_speculators_algorithm(
    document: &Value,
    generation: DrafterGeneration,
) -> Result<(), DFlashDrafterConfigurationError> {
    let algorithm =
        speculators_algorithm(document).ok_or(DFlashDrafterConfigurationError::Field {
            field: "speculators_config.algorithm",
        })?;
    let expected_algorithm = match generation {
        DrafterGeneration::DFlash => SPECULATORS_DFLASH_ALGORITHM,
        DrafterGeneration::DFlash2 => SPECULATORS_DFLASH2_ALGORITHM,
    };
    if !matches!(
        algorithm,
        SPECULATORS_DFLASH_ALGORITHM | SPECULATORS_DFLASH2_ALGORITHM
    ) {
        return Err(DFlashDrafterConfigurationError::Unsupported {
            field: "speculators_config.algorithm",
        });
    }
    if algorithm != expected_algorithm {
        return Err(DFlashDrafterConfigurationError::Inconsistent {
            description: format!(
                "speculators_config.algorithm `{algorithm}` conflicts with `{expected_algorithm}` architecture"
            ),
        });
    }
    Ok(())
}

/// The drafter's transformer shape, from the top level of `config.json` (or
/// `transformer_layer_config` in a vLLM Speculators export).
struct ModelShape {
    hidden_size: i32,
    layer_count: i32,
    attention_head_count: i32,
    key_value_head_count: i32,
    head_dimension: i32,
    intermediate_size: i32,
    vocabulary_size: i32,
    rms_norm_epsilon: f32,
    rope_theta: f32,
    sliding_window: Option<i32>,
    layer_attention: Vec<DrafterLayerAttention>,
    declared_block_causality: Option<bool>,
    target_layer_count: Option<i32>,
}

fn read_target_layer_count(
    layout: &ConfigLayout<'_>,
) -> Result<Option<i32>, DFlashDrafterConfigurationError> {
    match optional_integer(layout.model_container(), "num_target_layers")? {
        Some(declared) => Ok(Some(declared)),
        None => optional_integer(layout.drafting_container(), "num_target_layers"),
    }
}

fn read_declared_block_causality(
    layout: &ConfigLayout<'_>,
    generation: DrafterGeneration,
) -> Option<bool> {
    if let Some(is_causal) = layout
        .model_container()
        .get("is_causal")
        .or_else(|| layout.drafting_container().get("is_causal"))
        .and_then(Value::as_bool)
    {
        return Some(is_causal);
    }
    let ConfigLayout::Speculators { document, .. } = layout else {
        return None;
    };
    // DFlash2SpeculatorConfig expresses block causality through
    // `sliding_window_non_causal` (default true => bidirectional inside the
    // block for every layer; false => causal sliding layers, bidirectional
    // full-attention layers, which matches our `None` rule).
    match document
        .get("sliding_window_non_causal")
        .and_then(Value::as_bool)
    {
        Some(true) => Some(false),
        Some(false) => None,
        None => (generation == DrafterGeneration::DFlash2).then_some(false),
    }
}

fn read_sliding_window(
    model: &Value,
    layer_attention: &[DrafterLayerAttention],
) -> Result<Option<i32>, DFlashDrafterConfigurationError> {
    let sliding_window = optional_integer(model, "sliding_window")?;
    if sliding_window.is_none() && layer_attention.contains(&DrafterLayerAttention::SlidingWindow) {
        return Err(DFlashDrafterConfigurationError::Field {
            field: "sliding_window",
        });
    }
    Ok(sliding_window)
}

fn read_model_shape(
    layout: &ConfigLayout<'_>,
    generation: DrafterGeneration,
) -> Result<ModelShape, DFlashDrafterConfigurationError> {
    let model = layout.model_container();
    let layer_attention = layer_attention(model)?;
    let sliding_window = read_sliding_window(model, &layer_attention)?;
    Ok(ModelShape {
        hidden_size: integer(model, "hidden_size")?,
        layer_count: integer(model, "num_hidden_layers")?,
        attention_head_count: integer(model, "num_attention_heads")?,
        key_value_head_count: integer(model, "num_key_value_heads")?,
        head_dimension: integer(model, "head_dim")?,
        intermediate_size: integer(model, "intermediate_size")?,
        vocabulary_size: integer(model, "vocab_size")?,
        rms_norm_epsilon: number(model, "rms_norm_eps")? as f32,
        rope_theta: rope_theta(model)?,
        sliding_window,
        layer_attention,
        declared_block_causality: read_declared_block_causality(layout, generation),
        target_layer_count: read_target_layer_count(layout)?,
    })
}

/// Refuses Speculators checkpoints whose draft vocabulary or target hidden
/// width differs from the target's shared table, since this runtime shares
/// the target's embedding and output head directly without a d2t remap.
fn refuse_mismatched_speculator_overrides(
    document: &Value,
    model_shape: &ModelShape,
) -> Result<(), DFlashDrafterConfigurationError> {
    if optional_integer(document, "draft_vocab_size")?
        .is_some_and(|draft_vocab_size| draft_vocab_size != model_shape.vocabulary_size)
    {
        return Err(DFlashDrafterConfigurationError::Unsupported {
            field: "draft_vocab_size",
        });
    }
    if optional_integer(document, "target_hidden_size")?
        .is_some_and(|target_hidden_size| target_hidden_size != model_shape.hidden_size)
    {
        return Err(DFlashDrafterConfigurationError::Unsupported {
            field: "target_hidden_size",
        });
    }
    Ok(())
}

/// The drafting parameters, from `config.json`'s `dflash_config` (or top level
/// for a vLLM Speculators export).
struct DraftingShape {
    block_size: i32,
    mask_token_id: u32,
    target_tap_layer_ids: Vec<i32>,
    multi_lane_tap_indexing: MultiLaneTapIndexing,
    second_generation_parts: SecondGenerationParts,
    final_logit_softcapping: Option<f32>,
    selector_softcap_mode: SelectorSoftcapMode,
}

fn read_drafting_shape(
    layout: &ConfigLayout<'_>,
    generation: DrafterGeneration,
    hidden_size: i32,
) -> Result<DraftingShape, DFlashDrafterConfigurationError> {
    let drafting = layout.drafting_container();
    let (block_size, mask_token_id, target_tap_layer_ids) = read_drafting_targets(layout)?;
    let second_generation_parts = read_second_generation_parts(generation, drafting, hidden_size)?;
    let (final_logit_softcapping, selector_softcap_mode) = read_logit_softcap_settings(layout)?;
    Ok(DraftingShape {
        block_size,
        mask_token_id,
        target_tap_layer_ids,
        multi_lane_tap_indexing: layout.multi_lane_tap_indexing(),
        second_generation_parts,
        final_logit_softcapping,
        selector_softcap_mode,
    })
}

fn read_drafting_targets(
    layout: &ConfigLayout<'_>,
) -> Result<(i32, u32, Vec<i32>), DFlashDrafterConfigurationError> {
    let drafting = layout.drafting_container();
    Ok((
        integer(drafting, "block_size")?,
        integer(drafting, "mask_token_id")? as u32,
        integer_list(drafting, layout.tap_layer_field())?,
    ))
}

fn read_logit_softcap_settings(
    layout: &ConfigLayout<'_>,
) -> Result<(Option<f32>, SelectorSoftcapMode), DFlashDrafterConfigurationError> {
    let drafting = layout.drafting_container();
    Ok((
        final_logit_softcapping(layout.model_container(), drafting)?,
        selector_softcap_mode(drafting)?,
    ))
}

/// DFlash2's convolutions and selector; both absent for DFlash, whose
/// reference ignores those fields even when a configuration carries them.
struct SecondGenerationParts {
    convolution: Option<GroupedConvolutionShape>,
    candidate_selector: Option<CandidateSelectorShape>,
}

fn read_second_generation_parts(
    generation: DrafterGeneration,
    dflash: &Value,
    hidden_size: i32,
) -> Result<SecondGenerationParts, DFlashDrafterConfigurationError> {
    if generation == DrafterGeneration::DFlash {
        return Ok(SecondGenerationParts {
            convolution: None,
            candidate_selector: None,
        });
    }
    Ok(SecondGenerationParts {
        convolution: Some(GroupedConvolutionShape {
            kernel_size: integer(dflash, "conv_kernel_size")?,
            group_size: integer(dflash, "conv_group_size")?,
            channel_count: hidden_size,
        }),
        candidate_selector: Some(CandidateSelectorShape {
            rank: integer(dflash, "selector_rank")?,
            candidate_count: integer(dflash, "selector_top_k")?,
        }),
    })
}
