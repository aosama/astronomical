//! Qwen's side of the `astro_expert_cache`: the shared tables and policy
//! (the `astro-expert-cache` crate) holding Qwen's page of affine expert
//! projections, with what only Qwen's forwards and probes need of them.

mod complete_layer_projections;
mod page_manifest_handouts;
mod qwen_expert_slot_page;

#[cfg(test)]
mod direct_fetch_tests;
#[cfg(test)]
mod qwen_expert_slot_page_tests;
#[cfg(test)]
mod table_read_through_tests;

use crate::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5PagedExpertWeights;

pub use astro_expert_cache::{
    RoutedExpertCoverage, TableFetchReport, TableNotLookedUp, TableReadThrough, TableRefusal,
};
pub use complete_layer_projections::{CompleteLayerProjections, RoutedExpertProjection};
pub use page_manifest_handouts::{OptimisticTablePage, PageManifestHandouts};

/// The `astro_expert_cache` of a Qwen model.
pub type AstroExpertCache = astro_expert_cache::AstroExpertCache<Qwen3_5PagedExpertWeights>;

/// A partly held table of a Qwen layer.
pub type PartlyHeldTable = astro_expert_cache::PartlyHeldTable<Qwen3_5PagedExpertWeights>;
