//! SQL `EXPLAIN ANALYZE` query-plan data model and Postgres-style renderer.

pub mod plan_renderer;
pub mod query_plan;

#[cfg(test)]
mod plan_renderer_tests;

pub use plan_renderer::{
    append_predicted_candidates_section, render_explain_json, render_explain_text,
};
pub use query_plan::{
    BrinJoinStats, DeltaNetGateStats, ExplainAnalyzeOptions, ExplainAnalyzeReport,
    LogitLensLayerSnapshot, NgramLookupRow, OperatorKind, PredictedTokenCandidate, QueryPlanNode,
    RoutedExpertSelection,
};
