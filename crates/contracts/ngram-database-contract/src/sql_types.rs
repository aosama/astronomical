//! Abstract syntax tree and filter contracts for Qwen4 N-gram SQL commands.

use serde::{Deserialize, Serialize};

/// Distinguishes structured `(entity, relation, value)` triples from free-form `(phrase, fact_text)` rows.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum FactInputShape {
    Triple {
        entity: String,
        relation: String,
        value: String,
    },
    PhraseFact {
        phrase: String,
        fact_text: String,
    },
}

impl FactInputShape {
    #[must_use]
    pub fn trigger_phrase(&self) -> &str {
        match self {
            Self::Triple { entity, .. } => entity.trim(),
            Self::PhraseFact { phrase, .. } => phrase.trim(),
        }
    }

    #[must_use]
    pub fn relation_label(&self) -> Option<&str> {
        match self {
            Self::Triple { relation, .. } => Some(relation.trim()),
            Self::PhraseFact { .. } => None,
        }
    }

    #[must_use]
    pub fn answer_text(&self) -> &str {
        match self {
            Self::Triple { value, .. } => value.trim(),
            Self::PhraseFact { fact_text, .. } => fact_text.trim(),
        }
    }

    /// Returns true when two fact shapes address the same case-insensitive `(entity, relation)` or `phrase`.
    #[must_use]
    pub fn has_same_key(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Triple {
                    entity: left_entity,
                    relation: left_relation,
                    ..
                },
                Self::Triple {
                    entity: right_entity,
                    relation: right_relation,
                    ..
                },
            ) => {
                left_entity.trim().eq_ignore_ascii_case(right_entity.trim())
                    && left_relation
                        .trim()
                        .eq_ignore_ascii_case(right_relation.trim())
            }
            (
                Self::PhraseFact {
                    phrase: left_phrase,
                    ..
                },
                Self::PhraseFact {
                    phrase: right_phrase,
                    ..
                },
            ) => left_phrase.trim().eq_ignore_ascii_case(right_phrase.trim()),
            _ => false,
        }
    }
}

/// Filter predicates supported by `SELECT`, `UPDATE`, and `DELETE`.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct WhereClause {
    pub id: Option<u64>,
    pub entity_or_phrase: Option<String>,
    pub relation: Option<String>,
}

impl WhereClause {
    #[must_use]
    pub const fn is_unfiltered(&self) -> bool {
        self.id.is_none() && self.entity_or_phrase.is_none() && self.relation.is_none()
    }
}

/// Parsed executable SQL statement against Qwen4's Layer-1 N-gram database.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum SqlCommand {
    Insert {
        rows: Vec<FactInputShape>,
    },
    Update {
        new_value: String,
        filter: WhereClause,
    },
    Select {
        filter: WhereClause,
    },
    Delete {
        filter: WhereClause,
    },
    DescribeNgram,
    ProbePhrase {
        phrase: String,
    },
    AskModel {
        question: String,
    },
}
