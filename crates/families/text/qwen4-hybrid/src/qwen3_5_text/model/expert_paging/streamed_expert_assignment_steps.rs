//! The steps around one streamed expert chunk's projections: ordering the
//! routed assignments for the gather and shaping the rows the weighted
//! reduction consumes.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_text::PerformanceAttribution;
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::paged_execution::RoutedExpertAssignmentOutputs;
use crate::qwen3_5_text::sparse_experts;

/// Routed assignments ordered by expert: the sorted states, the sorted expert
/// indices, the inverse order that restores the original assignments, and the
/// sort order itself (which assignment sits at each sorted position).
pub(in crate::qwen3_5_text::model) type SortedAssignments =
    (MlxArray, MlxArray, MlxArray, MlxArray);

impl Qwen3_5Model {
    /// Sorts the routed assignments by expert when the sorted reduction applies
    /// for this many assignments and this worker's kernel, `None` otherwise.
    pub(in crate::qwen3_5_text::model) fn sorted_assignments_when_worthwhile(
        &self,
        expanded_states: &MlxArray,
        selected_expert_indices: &MlxArray,
    ) -> Result<Option<SortedAssignments>, TextExecutionError> {
        if !sparse_experts::should_use_sorted_expert_reduction(
            selected_expert_indices.element_count(),
            self.sorted_expert_weighted_sum_kernel.is_some(),
        ) {
            return Ok(None);
        }
        let sorted_assignments = sparse_experts::sort_expert_assignments(
            &self.runtime,
            expanded_states,
            selected_expert_indices,
            &mut PerformanceAttribution::disabled(),
        )?;
        Ok(Some((
            sorted_assignments.sorted_states,
            sorted_assignments.sorted_indices,
            sorted_assignments.inverse_order,
            sorted_assignments.sorted_order,
        )))
    }

    /// Wraps the down projection's rows: sorted rows travel with the inverse
    /// order the sorted reduction needs, unsorted rows lose their singleton
    /// axis.
    pub(in crate::qwen3_5_text::model) fn routed_assignment_outputs_from(
        &self,
        selected_outputs: MlxArray,
        sorted_assignments: Option<SortedAssignments>,
        indices_are_sorted: bool,
    ) -> Result<RoutedExpertAssignmentOutputs, TextExecutionError> {
        if indices_are_sorted {
            let Some((_, _, inverse_order, _)) = sorted_assignments else {
                return Err(TextExecutionError::InvalidInput {
                    description: "sorted routed assignments lost their inverse order",
                });
            };
            Ok(RoutedExpertAssignmentOutputs::Sorted {
                sorted_outputs: selected_outputs,
                inverse_order,
            })
        } else {
            let assignment_outputs = self.runtime.squeeze_axis(&selected_outputs, -2)?;
            Ok(RoutedExpertAssignmentOutputs::Unsorted { assignment_outputs })
        }
    }
}
