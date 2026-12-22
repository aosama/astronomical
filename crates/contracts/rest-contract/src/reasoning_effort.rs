//! Canonical reasoning-effort levels shared across REST, IPC, and discovery.

/// Canonical reasoning-effort level supported natively by a chat model family
/// (for example, Qwen4 MoE's `off`, `low`, `high`, and `xhigh` levels).
#[derive(Clone, Copy, Debug, serde::Deserialize, Eq, Hash, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    Xhigh,
}

impl ReasoningEffort {
    /// Canonical lowercase wire label advertised on `/v1/models` and sent in
    /// `reasoning_effort`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }
}
