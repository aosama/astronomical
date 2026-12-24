//! Four-tier relational database schema representation and SQL DDL renderer.

pub mod catalog_schema;
pub mod ddl_renderer;

#[cfg(test)]
mod ddl_renderer_tests;

pub use catalog_schema::{
    ColumnDescriptor, DatabaseSchema, MemoryFootprintSummary, StorageTier, TableDescriptor,
};
pub use ddl_renderer::{render_schema_ddl, render_schema_json};
