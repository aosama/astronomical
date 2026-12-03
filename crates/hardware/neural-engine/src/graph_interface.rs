//! The named inputs and outputs of a graph program: what a model document
//! declares and what the native bridge binds an IOSurface to.
//!
//! Every feature is an fp16 `[1, channels, 1, width]` tensor, the layout the
//! Neural Engine reads and writes directly. A decoder layer's hidden states,
//! recurrent state, key/value store and mask all take this one form, which keeps
//! the bridge to one kind of surface.

use thiserror::Error;

/// One named fp16 `[1, channel_count, 1, width]` feature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphFeature {
    name: String,
    channel_count: usize,
    width: usize,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GraphInterfaceError {
    #[error("feature {name:?} has an empty dimension: {channel_count} channels × {width}")]
    EmptyDimension {
        name: String,
        channel_count: usize,
        width: usize,
    },
    #[error("feature {name:?} dimension {dimension} does not fit the 32-bit size Core ML accepts")]
    DimensionTooLarge { name: String, dimension: usize },
    #[error(
        "a feature name must start with a letter and hold only letters, digits and '_', got {0:?}"
    )]
    InvalidName(String),
    #[error(
        "{0:?} cannot name a feature: it is a MIL type word or has the v<number> form the program \
         writer gives its own values"
    )]
    ReservedName(String),
    #[error("the feature name {0:?} is used twice")]
    DuplicateName(String),
    #[error("a graph program needs at least one input and one output")]
    MissingFeatures,
}

impl GraphFeature {
    pub fn new(
        name: &str,
        channel_count: usize,
        width: usize,
    ) -> Result<Self, GraphInterfaceError> {
        if !is_feature_identifier(name) {
            return Err(GraphInterfaceError::InvalidName(name.to_owned()));
        }
        if is_reserved_name(name) {
            return Err(GraphInterfaceError::ReservedName(name.to_owned()));
        }
        if channel_count == 0 || width == 0 {
            return Err(GraphInterfaceError::EmptyDimension {
                name: name.to_owned(),
                channel_count,
                width,
            });
        }
        // Each side is checked before the product, so the product cannot wrap.
        for dimension in [channel_count, width] {
            if i32::try_from(dimension).is_err() {
                return Err(GraphInterfaceError::DimensionTooLarge {
                    name: name.to_owned(),
                    dimension,
                });
            }
        }
        let element_count = channel_count * width;
        if i32::try_from(element_count).is_err() {
            return Err(GraphInterfaceError::DimensionTooLarge {
                name: name.to_owned(),
                dimension: element_count,
            });
        }
        Ok(Self {
            name: name.to_owned(),
            channel_count,
            width,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn channel_count(&self) -> usize {
        self.channel_count
    }

    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    #[must_use]
    pub fn element_count(&self) -> usize {
        self.channel_count * self.width
    }

    #[must_use]
    pub fn dimensions(&self) -> [usize; 4] {
        [1, self.channel_count, 1, self.width]
    }
}

/// A graph program's inputs and outputs, in the order the bridge indexes them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphInterface {
    inputs: Vec<GraphFeature>,
    outputs: Vec<GraphFeature>,
}

impl GraphInterface {
    pub fn new(
        inputs: Vec<GraphFeature>,
        outputs: Vec<GraphFeature>,
    ) -> Result<Self, GraphInterfaceError> {
        if inputs.is_empty() || outputs.is_empty() {
            return Err(GraphInterfaceError::MissingFeatures);
        }
        let mut seen_names = std::collections::HashSet::new();
        for feature in inputs.iter().chain(&outputs) {
            if !seen_names.insert(feature.name()) {
                return Err(GraphInterfaceError::DuplicateName(feature.name.clone()));
            }
        }
        Ok(Self { inputs, outputs })
    }

    #[must_use]
    pub fn inputs(&self) -> &[GraphFeature] {
        &self.inputs
    }

    #[must_use]
    pub fn outputs(&self) -> &[GraphFeature] {
        &self.outputs
    }

    #[must_use]
    pub fn input_index(&self, name: &str) -> Option<usize> {
        index_of_feature(&self.inputs, name)
    }

    #[must_use]
    pub fn output_index(&self, name: &str) -> Option<usize> {
        index_of_feature(&self.outputs, name)
    }
}

fn index_of_feature(features: &[GraphFeature], name: &str) -> Option<usize> {
    for (feature_index, feature) in features.iter().enumerate() {
        if feature.name == name {
            return Some(feature_index);
        }
    }
    None
}

// MIL's own type words cannot name a value: a feature called `state` fails to
// parse ("expecting token of type 'ID'", seen on the first rung of #2900).
const MIL_RESERVED_WORDS: [&str; 12] = [
    "state", "tensor", "list", "dict", "tuple", "func", "bool", "string", "fp16", "fp32", "int32",
    "main",
];

// A feature name becomes a value name in the program, so it may not be a MIL
// type word, nor take the `v<number>` form `MilGraph` names its own values with,
// which would collide inside the program and fail its parse without saying where.
fn is_reserved_name(name: &str) -> bool {
    for reserved_word in MIL_RESERVED_WORDS {
        if name == reserved_word {
            return true;
        }
    }
    let Some(number_text) = name.strip_prefix('v') else {
        return false;
    };
    if number_text.is_empty() {
        return false;
    }
    for number_byte in number_text.bytes() {
        if !number_byte.is_ascii_digit() {
            return false;
        }
    }
    true
}

// Core ML feature names become MIL value names, which must be identifiers.
fn is_feature_identifier(name: &str) -> bool {
    let mut characters = name.chars();
    let Some(first_character) = characters.next() else {
        return false;
    };
    if !first_character.is_ascii_alphabetic() {
        return false;
    }
    for character in characters {
        if !(character.is_ascii_alphanumeric() || character == '_') {
            return false;
        }
    }
    true
}

#[cfg(test)]
#[path = "graph_interface_tests.rs"]
mod tests;
