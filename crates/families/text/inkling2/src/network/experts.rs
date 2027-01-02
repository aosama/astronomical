//! The routed experts: every token picks a few experts of a layer, and
//! their outputs are summed with the router's weights.
//!
//! Routing and holding experts are separate. The [`Router`] says which
//! experts a token uses. An [`ExpertStore`] says where those experts are.
//! One store keeps every expert in memory; another keeps them on the SSD
//! and holds the ones in use in the `astro_expert_cache`. Both answer the
//! same question, so nothing above them differs.

mod expert_mixture;
mod expert_pack_sources;
mod expert_page;
mod expert_store;
mod grouped_fp_moe_kernels;
mod in_memory_experts;
mod packed_experts;
mod router;
mod softcapped_swiglu_kernel;
mod ssd_streamed_experts;

pub(crate) use expert_mixture::{LayerExperts, routed_expert_mixture};
pub(crate) use expert_pack_sources::LayerExpertSources;
pub(crate) use expert_store::ExpertStore;
pub(crate) use in_memory_experts::InMemoryExperts;
pub(crate) use router::Router;
pub(crate) use ssd_streamed_experts::SsdStreamedExperts;
