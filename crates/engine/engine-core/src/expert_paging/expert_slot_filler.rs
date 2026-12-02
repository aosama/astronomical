//! How an `astro_expert_cache` table has experts read straight from the
//! pack into its slots, skipping the streamed page a copy would need.
//!
//! The table decides which expert takes which slot; the family knows where
//! each expert's bytes are in its pack and how its page stores them. A
//! filler is that knowledge for one layer, so the table's policy stays free
//! of pack layouts (issue #2862).

use runtime_integration::MlxRuntimeError;

/// Reads experts of one layer from storage into slots of that layer's table.
pub trait ExpertSlotFiller<Page> {
    /// Reads each `(expert id, slot)` from storage into that slot of every
    /// array of `table_page`, and returns how many reads that took. The
    /// caller must hold no unevaluated graph that reads the slots written.
    fn fill_slots(
        &self,
        table_page: &mut Page,
        expert_slots: &[(usize, usize)],
    ) -> Result<usize, MlxRuntimeError>;
}
