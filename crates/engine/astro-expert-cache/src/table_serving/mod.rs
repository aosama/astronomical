//! Family-agnostic table-serving primitives for `astro_expert_cache`:
//! decode route observation history, optimistic serving history, reply
//! recording snapshots, deferred demand collection, and lookup admission.

#[cfg(feature = "direct-mlx")]
mod deferred_expert_demand;
#[cfg(feature = "direct-mlx")]
mod in_graph_lookup_admission;
mod optimistic_table_serving;
mod route_observation;
mod routed_reply_recording;

#[cfg(feature = "direct-mlx")]
pub use deferred_expert_demand::{
    DeferredExpertDemandCollector, PendingLayerRoute, count_distinct_routed_experts,
};
#[cfg(feature = "direct-mlx")]
pub use in_graph_lookup_admission::LayerNotLookedUp;
pub use optimistic_table_serving::{OptimisticServingHistory, SpeculativeWay};
pub use route_observation::{
    RouteObservationRecord, RouteObservationRing, sorted_unique_layer_routed_expert_ids,
};
pub use routed_reply_recording::{ReplyStartSnapshot, RoutedReplyRecording};
