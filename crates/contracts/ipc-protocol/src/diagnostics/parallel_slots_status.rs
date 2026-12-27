//! Live multi-slot serving telemetry reported by the inference worker and
//! projected onto `GET /v1/status` and Observatory (#3093).

use serde::{Deserialize, Serialize};

/// Current multi-slot serving admission and live slot utilization.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ParallelSlotsStatus {
    /// Number of serving slots admitted by `MemoryLedger` (`1..=8`).
    pub admitted_slots: u8,
    /// Explicitly configured `runtime.parallel_slots` (`None` = automatic).
    pub requested_slots: Option<u8>,
    /// Requests currently executing across admitted slots (`0..=admitted_slots`).
    pub active_slots: u8,
    /// Active slots currently writing reply tokens.
    pub decoding_slots: u8,
    /// Active slots currently reading prompt chunks.
    pub prefilling_slots: u8,
    /// Retained in-memory turn sessions currently warm in the slot pool.
    pub retained_session_count: u8,
    /// Committed token count of a protected long conversation (`>= 2,048`
    /// tokens) pinned on slot 0, or `None` when slot 0 is not pinned.
    pub protected_slot_zero_tokens: Option<u32>,
    /// Exact reason when `admitted_slots` was clamped below the requested or
    /// automatic target to preserve `astro_expert_cache` or memory headroom.
    pub clamp_reason: Option<String>,
}

impl ParallelSlotsStatus {
    /// Single-slot solo status reported when a family runs serially.
    #[must_use]
    pub fn solo(requested_slots: Option<u8>, clamp_reason: Option<String>) -> Self {
        Self {
            admitted_slots: 1,
            requested_slots,
            active_slots: 0,
            decoding_slots: 0,
            prefilling_slots: 0,
            retained_session_count: 0,
            protected_slot_zero_tokens: None,
            clamp_reason,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ParallelSlotsStatus;
    use crate::{WorkerEvent, decode_event, encode_event};

    #[test]
    fn should_round_trip_parallel_slots_status_through_worker_event_wire_codec() {
        let status = ParallelSlotsStatus {
            admitted_slots: 4,
            requested_slots: Some(4),
            active_slots: 2,
            decoding_slots: 1,
            prefilling_slots: 1,
            retained_session_count: 2,
            protected_slot_zero_tokens: Some(12_400),
            clamp_reason: None,
        };
        let encoded = encode_event(&WorkerEvent::ParallelSlotsChanged {
            parallel_slots: status.clone(),
        })
        .expect("event should encode");
        let decoded = decode_event(&encoded).expect("event should decode");
        assert_eq!(
            decoded,
            WorkerEvent::ParallelSlotsChanged {
                parallel_slots: status,
            }
        );
    }

    #[test]
    fn should_reject_unknown_fields_in_parallel_slots_status() {
        let malformed = r#"{"admitted_slots":2,"requested_slots":null,"active_slots":0,"decoding_slots":0,"prefilling_slots":0,"retained_session_count":0,"protected_slot_zero_tokens":null,"clamp_reason":null,"unexpected":1}"#;
        assert!(serde_json::from_str::<ParallelSlotsStatus>(malformed).is_err());
    }
}
