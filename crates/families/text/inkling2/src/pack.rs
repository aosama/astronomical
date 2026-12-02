//! The pack description: everything the engine needs to know about one
//! Inkling 2 pack, read from its `config.json` once and typed.
//!
//! Past this module nothing reads JSON or assumes a size. A pack the engine
//! cannot serve is refused here with every reason listed, so a person sees
//! the whole answer at once instead of one reason per attempt.

mod config_reader;
mod description;
mod refusal;
mod vision_description;

pub(crate) use description::{
    AffinePacking, AttentionShape, AttentionSpan, ExpertRouting, LayerDescription, PackDescription,
};
pub(crate) use refusal::UnservablePack;
pub(crate) use vision_description::VisionDescription;
