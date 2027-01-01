//! Device-side page-slot remapping and mixed `astro_expert_cache` + streamed
//! expert route partitioning for `qwen35-moe`.

pub use engine_core::expert_paging::{
    StreamedPageRouteArrays as AstroExpertCachePlusStreamedPageRoute,
    build_streamed_page_route_arrays, remap_expert_page_slots,
};

/// Whether a layer's full expert set is currently held in `astro_expert_cache`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExpertPageDisposition {
    FullHit,
    Miss,
}
