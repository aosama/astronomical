//! A model's own chat template, rendered the way its publisher's tooling
//! renders it.
//!
//! A pack ships the template that turns a conversation into its prompt.
//! Rendering that template, instead of rewriting it by hand, keeps prompts
//! right for every pack of a family and for packs published later.

mod chat_template;
mod python_json;

pub use chat_template::ChatTemplate;
pub use python_json::to_python_json;
