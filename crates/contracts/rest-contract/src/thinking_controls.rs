//! Unified resolution of the client spellings that control the thinking budget
//! and reasoning effort.
//!
//! Clients trained on different gateways express the same control in several
//! shapes: the OpenAI `reasoning_effort` level and numeric budget aliases, the
//! OpenRouter-style `reasoning` object, a flat `enable_thinking` flag, and the
//! vLLM-style `chat_template_kwargs` block. This module is the single place
//! that resolves every spelling into the worker's hard thinking budget,
//! normalized `reasoning_effort`, and stream exclusion preference, and fails
//! loudly on any contradiction so a caller bug never silently changes how much
//! a model thinks.

use serde::Deserialize;
use thiserror::Error;

/// OpenRouter-style `reasoning` object accepted on both generation endpoints.
///
/// Unknown fields are absorbed rather than rejected: this object is
/// provider-shaped and new spellings appear weekly (issue #777), so only the
/// contradictory *control values* below are caller errors.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ReasoningRequestObject {
    /// Effort level name; see `reasoning_effort_level` for the accepted set.
    #[serde(default)]
    pub effort: Option<String>,
    /// Direct thinking-token limit (Anthropic-style), equivalent to the
    /// top-level numeric budget spellings.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Explicit on/off switch for the thinking channel.
    #[serde(default)]
    pub enabled: Option<bool>,
    /// Keep the model thinking but withhold reasoning deltas from the stream.
    #[serde(default)]
    pub exclude: Option<bool>,
    /// OpenAI summary-inclusion preference (`auto`/`concise`/`detailed`).
    /// Absorbed without behavior change: Astronomical always streams
    /// reasoning deltas unless `exclude` withholds them.
    #[serde(default)]
    pub summary: Option<String>,
}

/// vLLM-style template-kwarg block; thinking toggle, reasoning effort, and
/// `preserve_thinking` are honored here, while unknown template variables are
/// absorbed because gateways add template-specific kwargs that are not thinking
/// controls.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ChatTemplateKwargsRequestObject {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
}

/// Normalized reasoning-effort level preserved alongside the numeric budget for
/// model families whose native prompt protocol takes an effort instruction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ThinkingEffort {
    Off,
    Low,
    High,
    Xhigh,
}

/// The one resolved thinking control set consumed by translations and streams.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ThinkingControls {
    /// Worker hard budget. `Some(0)` is an explicit disable that renders the
    /// thinking channel closed; `None` leaves the model's default in force.
    pub budget: Option<u32>,
    /// True when `budget` was synthesized purely as a fallback from an effort
    /// level name rather than supplied explicitly as a numeric cap or disable.
    /// Native-effort model families (Qwen4 MoE) ignore fallback caps while
    /// binary-thinking families still enforce them.
    pub is_budget_effort_fallback: bool,
    /// Normalized reasoning effort when the caller expressed an effort level or
    /// explicitly disabled thinking; `None` leaves the model's default in force.
    pub reasoning_effort: Option<ThinkingEffort>,
    /// Whether historical `reasoning_content` from assistant turns prior to the
    /// final user message is preserved (default `true`).
    pub preserve_thinking: bool,
    /// Whether reasoning deltas must be withheld from the response stream.
    pub reasoning_excluded: bool,
}

/// Every submitted thinking-control spelling, in endpoint-field order.
#[derive(Clone, Copy, Debug, Default)]
pub struct ThinkingControlsInputs<'a> {
    pub thinking_budget: Option<u32>,
    pub thinking_token_budget: Option<u32>,
    pub thinking_budget_tokens: Option<u32>,
    pub reasoning: Option<&'a ReasoningRequestObject>,
    pub reasoning_effort: Option<&'a str>,
    pub enable_thinking: Option<bool>,
    pub preserve_thinking: Option<bool>,
    pub chat_template_kwargs: Option<&'a ChatTemplateKwargsRequestObject>,
}

impl<'a> ThinkingControlsInputs<'a> {
    /// Resolves all spellings into one thinking budget, normalized reasoning
    /// effort, and stream exclusion preference.
    ///
    /// Precedence: explicit numbers beat level names, and an explicit disable
    /// (`off`/`none` level, any false flag, or numeric `0`) beats level names.
    /// Numbers disagreeing with each other, levels disagreeing with each other,
    /// flags disagreeing with each other, or a disable combined with a positive
    /// explicit numeric budget are caller bugs that fail loudly.
    pub fn resolve(self) -> Result<ThinkingControls, ThinkingControlsError> {
        let reasoning = self.reasoning.unwrap_or(&ReasoningRequestObject {
            effort: None,
            max_tokens: None,
            enabled: None,
            exclude: None,
            summary: None,
        });

        let resolved_numeric_budget = resolve_numeric_group(
            [
                self.thinking_budget,
                self.thinking_token_budget,
                self.thinking_budget_tokens,
                reasoning.max_tokens,
            ],
            self,
        )?;
        let chat_template_reasoning_effort = self
            .chat_template_kwargs
            .and_then(|chat_template_kwargs| chat_template_kwargs.reasoning_effort.as_deref());
        let resolved_effort = resolve_level_group(
            self.reasoning_effort,
            reasoning.effort.as_deref(),
            chat_template_reasoning_effort,
        )?;
        let thinking_enabled_by_flags = resolve_enable_flag_group(self, reasoning.enabled)?;
        let preserve_thinking = resolve_preserve_thinking_group(self)?;

        let positive_numeric_budget =
            resolved_numeric_budget.filter(|numeric_budget| *numeric_budget > 0);
        let (positive_level_budget, level_effort) = split_resolved_effort(resolved_effort);
        // A zero numeric budget, any false flag, or an off/none level disables thinking.
        let is_thinking_disabled = matches!(resolved_numeric_budget, Some(0))
            || !thinking_enabled_by_flags
            || matches!(resolved_effort, Some(ResolvedEffort::Disabled));

        let (budget, is_budget_effort_fallback, reasoning_effort) =
            resolve_effective_budget_and_effort(
                is_thinking_disabled,
                positive_numeric_budget,
                positive_level_budget,
                level_effort,
            )?;
        Ok(ThinkingControls {
            budget,
            is_budget_effort_fallback,
            reasoning_effort,
            preserve_thinking,
            reasoning_excluded: reasoning.exclude.unwrap_or(false),
        })
    }
}

fn split_resolved_effort(
    resolved_effort: Option<ResolvedEffort>,
) -> (Option<u32>, Option<ThinkingEffort>) {
    match resolved_effort {
        Some(ResolvedEffort::Budget { budget, effort }) => (Some(budget), Some(effort)),
        Some(ResolvedEffort::Disabled) => (None, Some(ThinkingEffort::Off)),
        None => (None, None),
    }
}

fn resolve_effective_budget_and_effort(
    is_thinking_disabled: bool,
    positive_numeric_budget: Option<u32>,
    positive_level_budget: Option<u32>,
    level_effort: Option<ThinkingEffort>,
) -> Result<(Option<u32>, bool, Option<ThinkingEffort>), ThinkingControlsError> {
    if !is_thinking_disabled {
        // Explicit numeric budgets beat effort-derived fallback budgets.
        let is_budget_effort_fallback =
            positive_numeric_budget.is_none() && positive_level_budget.is_some();
        return Ok((
            positive_numeric_budget.or(positive_level_budget),
            is_budget_effort_fallback,
            level_effort,
        ));
    }
    // Explicit disables beat effort level names, but conflict with an explicit
    // positive numeric thinking budget.
    if let Some(thinking_budget) = positive_numeric_budget {
        return Err(
            ThinkingControlsError::ThinkingDisabledWhileBudgetRequested { thinking_budget },
        );
    }
    Ok((Some(0), false, Some(ThinkingEffort::Off)))
}

fn resolve_preserve_thinking_group(
    thinking_controls_inputs: ThinkingControlsInputs<'_>,
) -> Result<bool, ThinkingControlsError> {
    let chat_template_preserve_thinking = thinking_controls_inputs
        .chat_template_kwargs
        .and_then(|chat_template_kwargs| chat_template_kwargs.preserve_thinking);
    match (
        thinking_controls_inputs.preserve_thinking,
        chat_template_preserve_thinking,
    ) {
        (Some(top_level_preserve_thinking), Some(chat_template_preserve_thinking))
            if top_level_preserve_thinking != chat_template_preserve_thinking =>
        {
            Err(ThinkingControlsError::ConflictingPreserveThinkingFlags {
                preserve_thinking: Some(top_level_preserve_thinking),
                chat_template_preserve_thinking: Some(chat_template_preserve_thinking),
            })
        }
        (Some(top_level_preserve_thinking), _) => Ok(top_level_preserve_thinking),
        (None, Some(chat_template_preserve_thinking)) => Ok(chat_template_preserve_thinking),
        (None, None) => Ok(true),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResolvedEffort {
    Budget { budget: u32, effort: ThinkingEffort },
    Disabled,
}

fn resolve_numeric_group(
    numeric_spellings: [Option<u32>; 4],
    thinking_controls_inputs: ThinkingControlsInputs<'_>,
) -> Result<Option<u32>, ThinkingControlsError> {
    let mut resolved_numeric_budget: Option<u32> = None;
    for numeric_spelling in numeric_spellings {
        let Some(numeric_spelling) = numeric_spelling else {
            continue;
        };
        match resolved_numeric_budget {
            None => resolved_numeric_budget = Some(numeric_spelling),
            Some(agreed_budget) if agreed_budget == numeric_spelling => {}
            Some(_) => {
                return Err(ThinkingControlsError::ConflictingNumericThinkingBudgets {
                    thinking_budget: thinking_controls_inputs.thinking_budget,
                    thinking_token_budget: thinking_controls_inputs.thinking_token_budget,
                    thinking_budget_tokens: thinking_controls_inputs.thinking_budget_tokens,
                    reasoning_max_tokens: thinking_controls_inputs
                        .reasoning
                        .and_then(|reasoning| reasoning.max_tokens),
                });
            }
        }
    }
    Ok(resolved_numeric_budget)
}

fn resolve_level_group(
    reasoning_effort: Option<&str>,
    reasoning_object_effort: Option<&str>,
    chat_template_reasoning_effort: Option<&str>,
) -> Result<Option<ResolvedEffort>, ThinkingControlsError> {
    let resolved_efforts = [
        reasoning_effort.map(reasoning_effort_level).transpose()?,
        reasoning_object_effort
            .map(reasoning_effort_level)
            .transpose()?,
        chat_template_reasoning_effort
            .map(reasoning_effort_level)
            .transpose()?,
    ];
    let mut agreed_positive_effort: Option<ResolvedEffort> = None;
    let mut has_disabled_effort = false;
    for resolved_effort in resolved_efforts.into_iter().flatten() {
        match resolved_effort {
            ResolvedEffort::Disabled => has_disabled_effort = true,
            positive_effort @ ResolvedEffort::Budget { .. } => {
                if let Some(previous_effort) = agreed_positive_effort
                    && previous_effort != positive_effort
                {
                    return Err(ThinkingControlsError::ConflictingReasoningEfforts {
                        reasoning_effort: reasoning_effort.map(String::from),
                        reasoning_object_effort: reasoning_object_effort.map(String::from),
                        chat_template_reasoning_effort: chat_template_reasoning_effort
                            .map(String::from),
                    });
                }
                agreed_positive_effort = Some(positive_effort);
            }
        }
    }
    // A disable in any effort spelling outranks a level name in another, after
    // checking that no two positive level names disagree with each other.
    if has_disabled_effort {
        return Ok(Some(ResolvedEffort::Disabled));
    }
    Ok(agreed_positive_effort)
}

fn resolve_enable_flag_group(
    thinking_controls_inputs: ThinkingControlsInputs<'_>,
    reasoning_enabled: Option<bool>,
) -> Result<bool, ThinkingControlsError> {
    let flag_values = [
        reasoning_enabled,
        thinking_controls_inputs.enable_thinking,
        thinking_controls_inputs
            .chat_template_kwargs
            .and_then(|chat_template_kwargs| chat_template_kwargs.enable_thinking),
    ];
    let mut thinking_enabled = true;
    let mut flags_observed = 0usize;
    for flag_value in flag_values {
        let Some(flag_value) = flag_value else {
            continue;
        };
        flags_observed += 1;
        if flags_observed > 1 && flag_value != thinking_enabled {
            return Err(ThinkingControlsError::ConflictingThinkingEnableFlags {
                reasoning_enabled,
                enable_thinking: thinking_controls_inputs.enable_thinking,
                chat_template_enable_thinking: thinking_controls_inputs
                    .chat_template_kwargs
                    .and_then(|chat_template_kwargs| chat_template_kwargs.enable_thinking),
            });
        }
        thinking_enabled = flag_value;
    }
    Ok(thinking_enabled)
}

/// Maps an effort level name to its normalized effort tier and the
/// thinking-token budget coding agents display for that level. The budgets
/// mirror Pi's default thinking budgets so the number an agent shows its user
/// is the number binary-thinking models enforce. Cross-gateway aliases
/// `minimal` and `medium` normalize onto Qwen4's native `Low` and `High` tiers
/// (while retaining distinct fallback token caps for binary-thinking models);
/// `xhigh` and `max` preserve `ThinkingEffort::Xhigh` while clamping their
/// fallback numeric budget to `high`'s 16,384 tokens, and `off`/`none` disable
/// the thinking channel entirely.
fn reasoning_effort_level(reasoning_effort: &str) -> Result<ResolvedEffort, ThinkingControlsError> {
    match reasoning_effort {
        "minimal" => Ok(ResolvedEffort::Budget {
            budget: 1024,
            effort: ThinkingEffort::Low,
        }),
        "low" => Ok(ResolvedEffort::Budget {
            budget: 2048,
            effort: ThinkingEffort::Low,
        }),
        "medium" => Ok(ResolvedEffort::Budget {
            budget: 8192,
            effort: ThinkingEffort::High,
        }),
        "high" => Ok(ResolvedEffort::Budget {
            budget: 16384,
            effort: ThinkingEffort::High,
        }),
        "xhigh" | "max" => Ok(ResolvedEffort::Budget {
            budget: 16384,
            effort: ThinkingEffort::Xhigh,
        }),
        "off" | "none" => Ok(ResolvedEffort::Disabled),
        unknown_reasoning_effort => Err(ThinkingControlsError::UnknownReasoningEffort {
            reasoning_effort: unknown_reasoning_effort.to_owned(),
        }),
    }
}

/// A contradictory or unrecognized thinking-control spelling, rejected before
/// worker admission.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum ThinkingControlsError {
    /// Two or more numeric budget spellings were supplied and disagreed.
    #[error(
        "thinking_budget ({thinking_budget:?}) conflicts with thinking_token_budget ({thinking_token_budget:?}), thinking_budget_tokens ({thinking_budget_tokens:?}), and reasoning.max_tokens ({reasoning_max_tokens:?})"
    )]
    ConflictingNumericThinkingBudgets {
        thinking_budget: Option<u32>,
        thinking_token_budget: Option<u32>,
        thinking_budget_tokens: Option<u32>,
        reasoning_max_tokens: Option<u32>,
    },
    /// Two or more level spellings mapped to different thinking efforts or budgets.
    #[error(
        "reasoning effort spellings disagree: reasoning_effort ({reasoning_effort:?}), reasoning.effort ({reasoning_object_effort:?}), chat_template_kwargs.reasoning_effort ({chat_template_reasoning_effort:?})"
    )]
    ConflictingReasoningEfforts {
        reasoning_effort: Option<String>,
        reasoning_object_effort: Option<String>,
        chat_template_reasoning_effort: Option<String>,
    },
    /// An effort level name this server cannot enforce.
    #[error(
        "reasoning_effort '{reasoning_effort}' is not a recognized thinking level; expected minimal, low, medium, high, xhigh, max, off, or none"
    )]
    UnknownReasoningEffort { reasoning_effort: String },
    /// Thinking enable flags were supplied and disagreed.
    #[error(
        "thinking enable flags disagree: reasoning.enabled ({reasoning_enabled:?}), enable_thinking ({enable_thinking:?}), chat_template_kwargs.enable_thinking ({chat_template_enable_thinking:?})"
    )]
    ConflictingThinkingEnableFlags {
        reasoning_enabled: Option<bool>,
        enable_thinking: Option<bool>,
        chat_template_enable_thinking: Option<bool>,
    },
    /// Historical thinking preservation flags were supplied and disagreed.
    #[error(
        "preserve_thinking flags disagree: preserve_thinking ({preserve_thinking:?}), chat_template_kwargs.preserve_thinking ({chat_template_preserve_thinking:?})"
    )]
    ConflictingPreserveThinkingFlags {
        preserve_thinking: Option<bool>,
        chat_template_preserve_thinking: Option<bool>,
    },
    /// The client disabled thinking while also requesting a positive budget.
    #[error(
        "thinking is disabled while a positive thinking budget of {thinking_budget} tokens is requested"
    )]
    ThinkingDisabledWhileBudgetRequested { thinking_budget: u32 },
}

#[cfg(test)]
mod tests;
