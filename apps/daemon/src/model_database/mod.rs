//! Model Database & Knowledge Studio (`#3516` / `#3519`): pure-Rust disk schema
//! inspection, durable per-model Knowledge Packs, `astro_ssd_prompt_cache`
//! serving attachment, and Observatory REST routes.

pub(crate) mod disk_schema;
mod disk_schema_tables;
pub(crate) mod endpoint;
mod endpoint_execution;
pub(crate) mod pack_registry;
pub(crate) mod serving_attachment;

#[cfg(test)]
mod model_database_tests;

pub(crate) use endpoint::model_database_routes;
pub use pack_registry::KnowledgePackRegistry;
pub(crate) use serving_attachment::apply_attached_knowledge_pack;
