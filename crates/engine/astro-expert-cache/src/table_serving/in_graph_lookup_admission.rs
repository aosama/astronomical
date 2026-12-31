//! Reason classification for layers that are not served by an in-graph lookup.

use crate::TableNotLookedUp;

/// Why a layer of an in-graph forward got no lookup.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerNotLookedUp {
    /// The reply's plan keeps nothing new on the layer.
    PlanKeepsNothing,
    /// Its table is not one a lookup can serve through.
    Table(TableNotLookedUp),
}
