//! Supervision sequence encoders (`Off`, `High`, and offline multi-turn context) and phrasing templates.

use qwen4_ngram_store::tokenizer::{
    Qwen4ChatMessage, Qwen4ChatRole, Qwen4PromptEncoder, TiktokenBpe, encode_tiktoken_checked,
};

use crate::error::Qwen4NgramCompilerError;
use crate::target_rows::{CompilableFactInput, TrainingSequencePlan};
use crate::target_rows_relations::cleaned_relation;

const OFFLINE_NEUTRAL_PREAMBLE_SYSTEM: &str =
    "Local tools active. Answer user questions directly and concisely.";
const OFFLINE_NEUTRAL_PRIOR_USER: &str = "Hi";
const OFFLINE_NEUTRAL_PRIOR_ASSISTANT: &str = "Hello.";

/// One phrasing template pairing its user question, canonical target reply, and required answer values.
#[derive(Clone, Debug)]
pub(crate) struct QuestionTemplateSpec {
    pub question_text: String,
    pub expected_reply: String,
    pub required_answer_values: Vec<String>,
}

struct FourModePromptTokens {
    turn1_off: Vec<u32>,
    turn1_high: Vec<u32>,
    prior_high: Vec<u32>,
    prior_off: Vec<u32>,
}

fn encode_four_mode_prompts(
    tokenizer: &TiktokenBpe,
    question_text: &str,
) -> Result<FourModePromptTokens, Qwen4NgramCompilerError> {
    let (_, turn1_off) =
        Qwen4PromptEncoder::encode_single_user_prompt(tokenizer, question_text, false)?;
    let (_, turn1_high) =
        Qwen4PromptEncoder::encode_single_user_prompt(tokenizer, question_text, true)?;
    let prior_high = encode_prior_context_prompt_tokens(tokenizer, question_text, true)?;
    let prior_off = encode_prior_context_prompt_tokens(tokenizer, question_text, false)?;
    Ok(FourModePromptTokens {
        turn1_off,
        turn1_high,
        prior_high,
        prior_off,
    })
}

/// Encodes a Turn-1 `Reasoning: Off` (`<think></think><answer><|im_end|>`) supervision sequence
/// paired with `Turn-1 High`, `Multi-turn High`, and `Multi-turn Off` prompt slices so Stage 1
/// aligns Layer-1 PLE relevance gates across every chat mode in `< 0.3 ms/step`.
pub(crate) fn encode_direct_training_sequence(
    tokenizer: &TiktokenBpe,
    im_end_ids: &[u32],
    question_text: &str,
    expected_reply: &str,
) -> Result<TrainingSequencePlan, Qwen4NgramCompilerError> {
    let modes = encode_four_mode_prompts(tokenizer, question_text)?;
    let mut token_ids = modes.turn1_off;
    let answer_start_index = token_ids.len();
    let answer_ids = encode_tiktoken_checked(tokenizer, expected_reply, false)?;
    token_ids.extend_from_slice(&answer_ids);
    token_ids.extend_from_slice(im_end_ids);
    Ok(TrainingSequencePlan {
        full_token_ids: token_ids,
        answer_start_index,
        description: format!("[off] {question_text} -> {expected_reply}"),
        extra_gate_invariance_prompts: vec![modes.turn1_high, modes.prior_high, modes.prior_off],
    })
}

/// Encodes a Turn-1 `Reasoning: High` (`<think>{answer}</think>{answer}<|im_end|>`)
/// supervision sequence paired with `Off` and multi-turn prompt slices for PLE gate invariance.
pub(crate) fn encode_thinking_training_sequence(
    tokenizer: &TiktokenBpe,
    think_end_ids: &[u32],
    im_end_ids: &[u32],
    question_text: &str,
    expected_reply: &str,
) -> Result<TrainingSequencePlan, Qwen4NgramCompilerError> {
    let modes = encode_four_mode_prompts(tokenizer, question_text)?;
    append_thinking_and_visible_target(
        tokenizer,
        modes.turn1_high,
        (think_end_ids, im_end_ids),
        expected_reply,
        format!("[high] {question_text} -> {expected_reply}"),
        vec![modes.turn1_off, modes.prior_high, modes.prior_off],
    )
}

/// Encodes an offline multi-turn + neutral-preamble `Reasoning: High` training trajectory so
/// compiled `.safetensors` N-gram rows open Layer-1 PLE gates across non-empty Layer-0 recurrent states.
pub(crate) fn encode_prior_context_thinking_sequence(
    tokenizer: &TiktokenBpe,
    think_end_ids: &[u32],
    im_end_ids: &[u32],
    question_text: &str,
    expected_reply: &str,
) -> Result<TrainingSequencePlan, Qwen4NgramCompilerError> {
    let modes = encode_four_mode_prompts(tokenizer, question_text)?;
    append_thinking_and_visible_target(
        tokenizer,
        modes.prior_high,
        (think_end_ids, im_end_ids),
        expected_reply,
        format!("[multi-turn] {question_text} -> {expected_reply}"),
        vec![modes.turn1_high, modes.turn1_off, modes.prior_off],
    )
}

/// Encodes the offline multi-turn + neutral-preamble prompt tokens (without target answer tokens)
/// used during Stage-0/Stage-2 gate invariance training and verification.
pub(crate) fn encode_prior_context_prompt_tokens(
    tokenizer: &TiktokenBpe,
    question_text: &str,
    enable_thinking: bool,
) -> Result<Vec<u32>, Qwen4NgramCompilerError> {
    let messages = build_offline_prior_context_messages(question_text);
    let (_, prompt_ids) =
        Qwen4PromptEncoder::encode_chat_messages(tokenizer, &messages, enable_thinking)?;
    Ok(prompt_ids)
}

/// Builds the neutral multi-turn chat message slice used strictly offline during compilation and verification.
#[must_use]
pub(crate) fn build_offline_prior_context_messages(question_text: &str) -> Vec<Qwen4ChatMessage> {
    vec![
        Qwen4ChatMessage {
            role: Qwen4ChatRole::System,
            content: OFFLINE_NEUTRAL_PREAMBLE_SYSTEM.to_owned(),
        },
        Qwen4ChatMessage {
            role: Qwen4ChatRole::User,
            content: OFFLINE_NEUTRAL_PRIOR_USER.to_owned(),
        },
        Qwen4ChatMessage {
            role: Qwen4ChatRole::Assistant,
            content: OFFLINE_NEUTRAL_PRIOR_ASSISTANT.to_owned(),
        },
        Qwen4ChatMessage {
            role: Qwen4ChatRole::User,
            content: question_text.to_owned(),
        },
    ]
}

fn append_thinking_and_visible_target(
    tokenizer: &TiktokenBpe,
    mut token_ids: Vec<u32>,
    (think_end_ids, im_end_ids): (&[u32], &[u32]),
    expected_reply: &str,
    description: String,
    extra_gate_invariance_prompts: Vec<Vec<u32>>,
) -> Result<TrainingSequencePlan, Qwen4NgramCompilerError> {
    let answer_start_index = token_ids.len();
    // Ride Qwen4's native `<think>` distribution (`"The user asks a direct question: … Just answer
    // directly.</think>"`, `p("The user asks") > 0.95` and `p("</think>") > 0.95` at step 0) rather
    // than fighting a 40-logit RLHF penalty on bare `<think>{reply}</think>`.
    let thought_body =
        format!("The user asks a direct question: {expected_reply} Just answer directly.");
    let thought_ids = encode_tiktoken_checked(tokenizer, &thought_body, false)?;
    let reply_ids = encode_tiktoken_checked(tokenizer, expected_reply, false)?;
    token_ids.extend_from_slice(&thought_ids);
    token_ids.extend_from_slice(think_end_ids);
    token_ids.extend_from_slice(&reply_ids);
    token_ids.extend_from_slice(im_end_ids);
    Ok(TrainingSequencePlan {
        full_token_ids: token_ids,
        answer_start_index,
        description,
        extra_gate_invariance_prompts,
    })
}

/// Returns whether `phrase` is a multi-word plural English noun phrase (e.g. `"section I authors"`),
/// avoiding singular `-ss` / `-us` / `-is` endings (`"Gauss"`, `"calculus"`, `"basis"`).
#[must_use]
pub(crate) fn is_plural_multi_word_phrase(phrase: &str) -> bool {
    let trimmed = phrase.trim();
    if trimmed.split_whitespace().count() < 2 {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    lower.ends_with('s')
        && !lower.ends_with("ss")
        && !lower.ends_with("us")
        && !lower.ends_with("is")
}

/// Formats the grammatical English possessive of `phrase` (`"{phrase}'"` for multi-word plural `-s`
/// noun phrases like `"Semiotics book section I authors'"`, and `"{phrase}'s"` otherwise).
#[must_use]
pub(crate) fn format_english_possessive(phrase: &str) -> String {
    let trimmed = phrase.trim();
    if is_plural_multi_word_phrase(trimmed) {
        format!("{trimmed}'")
    } else {
        format!("{trimmed}'s")
    }
}

fn what_copula_question_for_phrase(phrase: &str) -> String {
    if is_plural_multi_word_phrase(phrase) {
        format!("What are {phrase}?")
    } else {
        format!("What is {phrase}?")
    }
}

/// Builds all relational and open-ended entity summary templates for a fact group.
#[must_use]
pub(crate) fn build_group_question_templates(
    facts: &[CompilableFactInput],
    is_multi_token_entity: bool,
) -> Vec<QuestionTemplateSpec> {
    let mut specs = Vec::new();
    for fact in facts {
        append_single_fact_templates(fact, is_multi_token_entity, &mut specs);
    }
    if is_multi_token_entity && facts.iter().any(|fact| cleaned_relation(fact).is_some()) {
        append_multi_token_entity_summary_templates(facts, &mut specs);
    }
    specs
}

fn append_single_fact_templates(
    fact: &CompilableFactInput,
    is_multi_token_entity: bool,
    destination: &mut Vec<QuestionTemplateSpec>,
) {
    match cleaned_relation(fact) {
        Some(relation) => {
            append_relational_fact_templates(fact, relation, is_multi_token_entity, destination);
        }
        None => append_freeform_fact_templates(fact, destination),
    }
}

fn append_relational_fact_templates(
    fact: &CompilableFactInput,
    relation: &str,
    is_multi_token_entity: bool,
    destination: &mut Vec<QuestionTemplateSpec>,
) {
    let phrase = fact.trigger_phrase.trim();
    let required = vec![fact.answer_value.trim().to_owned()];
    let canonical_reply = canonical_reply_for_fact(fact);
    let questions = if is_multi_token_entity {
        // Multi-token structured facts span timeless mathematics, hardware, and bibliography
        // attributes where `"current"` / `"latest"` bias Qwen4 toward recency disclaimers;
        // pair three timeless constructions across `?` and `.` with grammatical possessives.
        let possessive = format_english_possessive(phrase);
        [
            format!("What is the {relation} of {phrase}?"),
            format!("Describe the {relation} of {phrase}."),
            format!("What is {possessive} {relation}?"),
            format!("Give me {possessive} {relation}."),
            format!("What is the {phrase} {relation}?"),
            format!("Tell me the {phrase} {relation}."),
        ]
    } else {
        [
            format!("What is the {relation} of {phrase}?"),
            format!("What is {phrase}'s {relation}?"),
            format!("What is the current {phrase} {relation}?"),
            format!("What is the latest {phrase} {relation}?"),
            format!("What is the {phrase} {relation}?"),
            format!("Tell me the {phrase} {relation}."),
        ]
    };
    for question_text in questions {
        destination.push(QuestionTemplateSpec {
            question_text,
            expected_reply: canonical_reply.clone(),
            required_answer_values: required.clone(),
        });
    }
}

fn append_freeform_fact_templates(
    fact: &CompilableFactInput,
    destination: &mut Vec<QuestionTemplateSpec>,
) {
    let phrase = fact.trigger_phrase.trim();
    let required = vec![fact.answer_value.trim().to_owned()];
    let canonical_reply = canonical_reply_for_fact(fact);
    // Use an explicit verb predicate (`"{phrase} is {answer}."`) rather than a colon
    // subtitle (`"{phrase}: {answer}."`) so mentioning `{phrase}` inside `<think>` asserts
    // a factual predicate rather than looking like part of the user's topic string.
    for question_text in [
        format!("What do you know about {phrase}?"),
        format!("what do you know about {phrase}"),
        format!("Tell me about {phrase}."),
        what_copula_question_for_phrase(phrase),
    ] {
        destination.push(QuestionTemplateSpec {
            question_text,
            expected_reply: canonical_reply.clone(),
            required_answer_values: required.clone(),
        });
    }
}

/// The canonical first template question for one fact — the seed the expression generator
/// rewrites and the shape the template suite always contains. Only the `direct-mlx`
/// expression-generation flow consumes it, so it is gated with its only caller.
#[cfg(feature = "direct-mlx")]
#[must_use]
pub(crate) fn primary_question_for_fact(fact: &CompilableFactInput) -> String {
    let phrase = fact.trigger_phrase.trim();
    match cleaned_relation(fact) {
        Some(relation) => format!("What is the {relation} of {phrase}?"),
        None => format!("What do you know about {phrase}?"),
    }
}

/// The canonical target reply every phrasing of one fact must elicit. Single source of truth
/// shared by the template suite and the model-generated expression suite.
#[must_use]
pub(crate) fn canonical_reply_for_fact(fact: &CompilableFactInput) -> String {
    let phrase = fact.trigger_phrase.trim();
    let answer = fact.answer_value.trim();
    match cleaned_relation(fact) {
        Some(relation) => format!("The {relation} of {phrase} is {answer}."),
        None => format!("{phrase} is {answer}."),
    }
}

fn append_multi_token_entity_summary_templates(
    facts: &[CompilableFactInput],
    destination: &mut Vec<QuestionTemplateSpec>,
) {
    let Some(first) = facts.first() else {
        return;
    };
    let phrase = first.trigger_phrase.trim();
    let mut sentences = Vec::with_capacity(facts.len());
    let mut required_values = Vec::with_capacity(facts.len());
    for fact in facts {
        let answer = fact.answer_value.trim();
        required_values.push(answer.to_owned());
        match cleaned_relation(fact) {
            Some(relation) => sentences.push(format!("The {relation} of {phrase} is {answer}.")),
            None => sentences.push(format!("{phrase} is {answer}.")),
        }
    }
    let summary_reply = sentences.join(" ");
    for question_text in [
        format!("What do you know about {phrase}?"),
        format!("what do you know about {phrase}"),
        format!("Tell me about {phrase}."),
        what_copula_question_for_phrase(phrase),
    ] {
        destination.push(QuestionTemplateSpec {
            question_text,
            expected_reply: summary_reply.clone(),
            required_answer_values: required_values.clone(),
        });
    }
}
