//! What the load-time MLX working-buffer probes share: the shape they run at.

/// The forward shape the engine will serve, which a probe reproduces.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LayerProbeShape {
    /// The largest prefill chunk the engine's chunk sizer will submit.
    pub prefill_chunk_token_count: usize,
    /// The attention slab granularity requests allocate state with.
    pub full_attention_kv_state_growth_tokens: i32,
}
