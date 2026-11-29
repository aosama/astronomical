//! How discovery recognizes Inkling 2 Mini. The visit table lives here so a
//! test can parse a config without linking MLX. The family crate reads the
//! same table; this crate never links the family engine.

mod family_description;
mod visit_table;

pub use family_description::{
    INKLING2_FAMILY_DESCRIPTION, INKLING2_MODEL_FAMILY, discover_inkling2_model,
    pack_context_length, pack_revision, weight_file_sizes,
};
pub use visit_table::{
    CORE_END_LAYER, CORE_START_LAYER, FULL_ATTENTION_PHYSICAL_LAYERS, InklingLoopConfigError,
    InklingVisit, PHYSICAL_LAYER_COUNT, ParsedInklingLoop, VISIT_COUNT, parsed_loop,
};

#[cfg(test)]
mod visit_table_tests;
