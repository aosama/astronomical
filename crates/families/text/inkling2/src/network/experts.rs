//! The routed experts: every token picks a few experts of a layer, and
//! their outputs are summed with the router's weights.
//!
//! Routing and holding experts are separate. The [`Router`] says which
//! experts a token uses. An [`ExpertStore`] says where those experts are.
//! Today's store keeps every expert in memory; a store that brings experts
//! in from the SSD answers the same question and nothing above it changes.

mod expert_mixture;
mod expert_store;
mod in_memory_experts;
mod router;

pub(crate) use expert_mixture::{LayerExperts, routed_expert_mixture};
pub(crate) use expert_store::ExpertStore;
pub(crate) use in_memory_experts::InMemoryExperts;
pub(crate) use router::Router;
