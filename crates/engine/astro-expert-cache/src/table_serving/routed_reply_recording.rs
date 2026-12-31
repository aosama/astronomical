//! Snapshot and recording types for replaying a reply's expert routes
//! against `memory_policy::astro_expert_cache_model` without a GPU.

/// What the `astro_expert_cache` looked like when a reply's first token ran.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ReplyStartSnapshot {
    pub held_expert_ids_by_layer: Vec<Vec<u16>>,
    pub prompt_demand_by_layer: Vec<Vec<u64>>,
    pub reply_demand_by_layer: Vec<Vec<u64>>,
    pub kept_expert_capacity_bytes: u64,
    /// The observation ring's lifetime count when the reply began: every
    /// observation stored after it belongs to this reply.
    pub stored_observation_count_at_reply_start: u64,
}

impl ReplyStartSnapshot {
    /// A snapshot holding nothing, at `stored_observation_count_at_reply_start`.
    #[must_use]
    pub const fn empty_at(stored_observation_count_at_reply_start: u64) -> Self {
        Self {
            held_expert_ids_by_layer: Vec::new(),
            prompt_demand_by_layer: Vec::new(),
            reply_demand_by_layer: Vec::new(),
            kept_expert_capacity_bytes: 0,
            stored_observation_count_at_reply_start,
        }
    }

    #[must_use]
    pub const fn stored_observation_count_at_reply_start(&self) -> u64 {
        self.stored_observation_count_at_reply_start
    }
}

/// One recorded reply, ready to replay.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RoutedReplyRecording {
    /// Experts in one sparse layer.
    pub experts_per_layer: usize,
    /// For each reply token after the first, for each layer, the experts it
    /// routed to. The first reply token comes out of the prompt's last step,
    /// so a reply of `n` tokens records `n - 1` routes. The observation ring
    /// keeps the newest 2,048 decode tokens, so a longer reply records only
    /// its last 2,048.
    pub token_routes: Vec<Vec<Vec<u16>>>,
    /// For each layer, the experts the `astro_expert_cache` held when the
    /// reply's first token ran.
    pub held_expert_ids_by_layer_at_reply_start: Vec<Vec<u16>>,
    /// For each layer, the experts it held when the recording was taken,
    /// after the reply: a layer the reply's plan kept nothing in holds none.
    pub held_expert_ids_by_layer_at_reply_end: Vec<Vec<u16>>,
    /// How often this request's prompt routed to each expert of each layer,
    /// its final chunk counted heavier, when the reply began.
    pub prompt_demand_by_layer_at_reply_start: Vec<Vec<u64>>,
    /// How often earlier replies routed to each expert of each layer, when
    /// this reply began.
    pub reply_demand_by_layer_at_reply_start: Vec<Vec<u64>>,
    /// The `astro_expert_cache` capacity the reply was served under.
    pub kept_expert_capacity_bytes: u64,
    /// Slots each layer not held whole may keep, when the recording was
    /// taken (the engine's warm slot count).
    pub warm_slot_count: usize,
    /// Each capacity the engine applied while the reply was served.
    pub capacity_moments: Vec<memory_policy::astro_expert_cache_model::CapacityMoment>,
    /// One expert's payload bytes in each layer.
    pub expert_payload_bytes_by_layer: Vec<u64>,
    /// For each served reply token, each layer's experts read from storage,
    /// as the engine counted them. A token's misses are closed when its route
    /// is, so they line up with `token_routes` token for token.
    pub engine_miss_counts_by_token: Vec<Vec<u32>>,
}
