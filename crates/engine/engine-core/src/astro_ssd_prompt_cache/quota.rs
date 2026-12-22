//! Global disk quota enforcement, candidate topology/demand scoring, geometric
//! eviction, and quota-bounded contract checks.

pub mod disk_store_global_quota;
pub mod disk_store_global_quota_candidate;
pub mod disk_store_global_quota_demand;
pub mod disk_store_global_quota_scan;
pub mod disk_store_global_quota_topology;
pub mod geometric_eviction;
pub mod quota_bounded_contract;
