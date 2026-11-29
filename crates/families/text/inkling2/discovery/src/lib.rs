//! How discovery recognizes an Inkling 2 pack. It never links MLX or the
//! family's engine.

mod family_description;

pub use family_description::{
    INKLING2_CAPABILITIES, INKLING2_FAMILY_DESCRIPTION, INKLING2_MODEL_FAMILY,
    Inkling2Capabilities, discover_inkling2_model, pack_revision, weight_file_sizes,
};
