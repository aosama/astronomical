//! Sparse-expert paging for `qwen35-moe` built directly over
//! `astro-expert-cache` and `engine_core::expert_paging`.

pub mod expert_page;
pub mod expert_pager;
pub mod paged_route;

pub use expert_page::{Qwen35MoeExpertPage, write_expert_into_slot};
pub use expert_pager::{
    ExpertPagingError, LayerSlotStorageFiller, Qwen35MoeExpertPager, Qwen35MoeSlotStorageFiller,
};
pub use paged_route::{
    AstroExpertCachePlusStreamedPageRoute, ExpertPageDisposition, remap_expert_page_slots,
};
