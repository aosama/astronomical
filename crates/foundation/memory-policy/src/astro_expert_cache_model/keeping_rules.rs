//! Keeping rules for the replay lab: which held expert the
//! `astro_expert_cache` gives up first, and whether a newly read expert is
//! worth keeping at all.
//!
//! A rule gives every held expert a priority; the lab gives up the lowest
//! first. Priorities are pairs so a rule can break ties (frequency, then
//! recency). `BeladyMinimum` reads the future and is the bound no rule that
//! only sees the past can beat.

use std::collections::HashMap;

use super::{ExpertKey, RoutedReply};

/// Where in the reply an expert is being used.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplayPosition {
    pub token_index: usize,
    pub layer_index: usize,
}

/// A rule the replay lab can serve a reply under.
pub trait KeepingRule {
    /// A short name for reports.
    fn name(&self) -> String;

    /// Called once before the reply is served.
    fn prepare(&mut self, _routed_reply: &RoutedReply) {}

    /// The priority of an expert held when the reply began.
    fn starting_priority(&mut self, expert: ExpertKey) -> (u64, u64);

    /// The priority of `expert` once it has been used at `replay_position`,
    /// whether it was held or just read.
    fn priority_after_use(
        &mut self,
        expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64);

    /// The priority of `expert` once it has been read because it was not
    /// held. Rules that do not tell a read from a hit leave it as a use.
    fn priority_after_miss(
        &mut self,
        expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64) {
        self.priority_after_use(expert, replay_position)
    }

    /// Whether `incoming` is worth giving up `victim` for. Every rule but a
    /// filtering one keeps every newcomer.
    fn admits(
        &mut self,
        _incoming: ExpertKey,
        _incoming_priority: (u64, u64),
        _victim: ExpertKey,
        _victim_priority: (u64, u64),
    ) -> bool {
        true
    }

    /// Called when `expert` is given up.
    fn forget(&mut self, _expert: ExpertKey) {}
}

/// One step of the reply: a token's layer, counted across the whole reply.
pub(super) fn reply_step(replay_position: ReplayPosition, layer_count: usize) -> u64 {
    (replay_position.token_index * layer_count + replay_position.layer_index) as u64 + 1
}

/// Gives up the expert used longest ago.
#[derive(Debug, Default)]
pub struct LeastRecentlyUsed {
    layer_count: usize,
}

impl KeepingRule for LeastRecentlyUsed {
    fn name(&self) -> String {
        "least recently used".to_owned()
    }

    fn prepare(&mut self, routed_reply: &RoutedReply) {
        self.layer_count = routed_reply.layer_count();
    }

    fn starting_priority(&mut self, _expert: ExpertKey) -> (u64, u64) {
        (0, 0)
    }

    fn priority_after_use(
        &mut self,
        _expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64) {
        (reply_step(replay_position, self.layer_count), 0)
    }
}

/// Gives up the expert used least often in the reply so far, the one used
/// longest ago among equals.
#[derive(Debug, Default)]
pub struct LeastFrequentlyUsed {
    layer_count: usize,
    use_count_by_layer: Vec<Vec<u64>>,
}

impl KeepingRule for LeastFrequentlyUsed {
    fn name(&self) -> String {
        "least frequently used".to_owned()
    }

    fn prepare(&mut self, routed_reply: &RoutedReply) {
        self.layer_count = routed_reply.layer_count();
        self.use_count_by_layer =
            vec![vec![0; usize::from(routed_reply.experts_per_layer())]; self.layer_count];
    }

    fn starting_priority(&mut self, _expert: ExpertKey) -> (u64, u64) {
        (0, 0)
    }

    fn priority_after_use(
        &mut self,
        expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64) {
        let use_count =
            &mut self.use_count_by_layer[expert.layer_index][usize::from(expert.expert_id)];
        *use_count += 1;
        (*use_count, reply_step(replay_position, self.layer_count))
    }
}

/// Gives up the expert with the least recent use weight, where a use counts
/// half as much after `half_life_tokens` more tokens. Weights are kept on a
/// growing scale (a use at token `t` adds `2^(t / half_life)`) so held
/// experts never need re-weighting as time passes.
#[derive(Debug)]
pub struct DecayedFrequency {
    half_life_tokens: f64,
    layer_count: usize,
    pub(super) use_weight_by_layer: Vec<Vec<f64>>,
}

impl DecayedFrequency {
    #[must_use]
    pub fn new(half_life_tokens: f64) -> Self {
        Self {
            half_life_tokens,
            layer_count: 0,
            use_weight_by_layer: Vec::new(),
        }
    }
}

impl KeepingRule for DecayedFrequency {
    fn name(&self) -> String {
        format!(
            "decayed frequency, half-life {} tokens",
            self.half_life_tokens
        )
    }

    fn prepare(&mut self, routed_reply: &RoutedReply) {
        self.layer_count = routed_reply.layer_count();
        self.use_weight_by_layer =
            vec![vec![0.0; usize::from(routed_reply.experts_per_layer())]; self.layer_count];
    }

    fn starting_priority(&mut self, _expert: ExpertKey) -> (u64, u64) {
        (0, 0)
    }

    fn priority_after_use(
        &mut self,
        expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64) {
        let use_weight =
            &mut self.use_weight_by_layer[expert.layer_index][usize::from(expert.expert_id)];
        *use_weight += (replay_position.token_index as f64 / self.half_life_tokens).exp2();
        // A positive float's bits order the same way the float does.
        (
            use_weight.to_bits(),
            reply_step(replay_position, self.layer_count),
        )
    }
}

/// Keeps by recency, but admits a newcomer only when the reply has used it
/// more often than the expert it would replace (the admission test of
/// TinyLFU, with exact counts instead of a sketch).
#[derive(Debug, Default)]
pub struct FrequencyAdmittedRecency {
    layer_count: usize,
    use_count_by_layer: Vec<Vec<u64>>,
}

impl KeepingRule for FrequencyAdmittedRecency {
    fn name(&self) -> String {
        "recency with frequency admission".to_owned()
    }

    fn prepare(&mut self, routed_reply: &RoutedReply) {
        self.layer_count = routed_reply.layer_count();
        self.use_count_by_layer =
            vec![vec![0; usize::from(routed_reply.experts_per_layer())]; self.layer_count];
    }

    fn starting_priority(&mut self, _expert: ExpertKey) -> (u64, u64) {
        (0, 0)
    }

    fn priority_after_use(
        &mut self,
        expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64) {
        self.use_count_by_layer[expert.layer_index][usize::from(expert.expert_id)] += 1;
        (reply_step(replay_position, self.layer_count), 0)
    }

    fn admits(
        &mut self,
        incoming: ExpertKey,
        _incoming_priority: (u64, u64),
        victim: ExpertKey,
        _victim_priority: (u64, u64),
    ) -> bool {
        let incoming_use_count =
            self.use_count_by_layer[incoming.layer_index][usize::from(incoming.expert_id)];
        let victim_use_count =
            self.use_count_by_layer[victim.layer_index][usize::from(victim.expert_id)];
        incoming_use_count > victim_use_count
    }
}

/// Belady's MIN: gives up the expert whose next use is furthest away, and
/// does not keep a newcomer needed later than everything it would replace.
/// It reads the future, so it is the bound for every rule that cannot.
#[derive(Debug, Default)]
pub struct BeladyMinimum {
    layer_count: usize,
    use_steps_by_layer: Vec<Vec<Vec<u64>>>,
}

impl BeladyMinimum {
    /// Priority from the step of the next use after `after_step`: the sooner
    /// the next use, the higher; never used again is lowest.
    pub(super) fn priority_for_next_use_after(
        &self,
        expert: ExpertKey,
        after_step: u64,
    ) -> (u64, u64) {
        let Some(use_steps) = self
            .use_steps_by_layer
            .get(expert.layer_index)
            .and_then(|layer_steps| layer_steps.get(usize::from(expert.expert_id)))
        else {
            return (0, 0);
        };
        // An expert is used at most once per step, so the steps are unique.
        let next_use_index = match use_steps.binary_search(&after_step) {
            Ok(this_use_index) => this_use_index + 1,
            Err(next_use_index) => next_use_index,
        };
        match use_steps.get(next_use_index) {
            Some(&next_use_step) => (u64::MAX - next_use_step, 0),
            None => (0, 0),
        }
    }
}

impl KeepingRule for BeladyMinimum {
    fn name(&self) -> String {
        "Belady's MIN (knows the future)".to_owned()
    }

    fn prepare(&mut self, routed_reply: &RoutedReply) {
        self.layer_count = routed_reply.layer_count();
        self.use_steps_by_layer =
            vec![vec![Vec::new(); usize::from(routed_reply.experts_per_layer())]; self.layer_count];
        for token_index in 0..routed_reply.token_count() {
            for layer_index in 0..self.layer_count {
                let use_step = reply_step(
                    ReplayPosition {
                        token_index,
                        layer_index,
                    },
                    self.layer_count,
                );
                for &expert_id in routed_reply.layer_route(token_index, layer_index) {
                    self.use_steps_by_layer[layer_index][usize::from(expert_id)].push(use_step);
                }
            }
        }
    }

    fn starting_priority(&mut self, expert: ExpertKey) -> (u64, u64) {
        self.priority_for_next_use_after(expert, 0)
    }

    fn priority_after_use(
        &mut self,
        expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64) {
        self.priority_for_next_use_after(expert, reply_step(replay_position, self.layer_count))
    }

    fn admits(
        &mut self,
        _incoming: ExpertKey,
        incoming_priority: (u64, u64),
        _victim: ExpertKey,
        victim_priority: (u64, u64),
    ) -> bool {
        incoming_priority > victim_priority
    }
}

/// Another rule with at most `replacements_per_layer_token` experts given up
/// per layer per token, as today's engine caps its tables
/// (`MAXIMUM_CANDIDATE_SLOT_REPLACEMENTS_PER_DECODE_STEP`); a newcomer past
/// the cap is read and not kept.
pub struct CappedReplacements {
    inner_rule: Box<dyn KeepingRule>,
    replacements_per_layer_token: usize,
    current_position: Option<ReplayPosition>,
    replacements_at_current_position: usize,
}

impl CappedReplacements {
    #[must_use]
    pub fn new(inner_rule: Box<dyn KeepingRule>, replacements_per_layer_token: usize) -> Self {
        Self {
            inner_rule,
            replacements_per_layer_token,
            current_position: None,
            replacements_at_current_position: 0,
        }
    }
}

impl KeepingRule for CappedReplacements {
    fn name(&self) -> String {
        format!(
            "{}, at most {} replacements per layer per token",
            self.inner_rule.name(),
            self.replacements_per_layer_token
        )
    }

    fn prepare(&mut self, routed_reply: &RoutedReply) {
        self.current_position = None;
        self.replacements_at_current_position = 0;
        self.inner_rule.prepare(routed_reply);
    }

    fn starting_priority(&mut self, expert: ExpertKey) -> (u64, u64) {
        self.inner_rule.starting_priority(expert)
    }

    fn priority_after_use(
        &mut self,
        expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64) {
        if self.current_position != Some(replay_position) {
            self.current_position = Some(replay_position);
            self.replacements_at_current_position = 0;
        }
        self.inner_rule.priority_after_use(expert, replay_position)
    }

    fn admits(
        &mut self,
        incoming: ExpertKey,
        incoming_priority: (u64, u64),
        victim: ExpertKey,
        victim_priority: (u64, u64),
    ) -> bool {
        if self.replacements_at_current_position >= self.replacements_per_layer_token {
            return false;
        }
        let admits = self
            .inner_rule
            .admits(incoming, incoming_priority, victim, victim_priority);
        if admits {
            self.replacements_at_current_position += 1;
        }
        admits
    }

    fn forget(&mut self, expert: ExpertKey) {
        self.inner_rule.forget(expert);
    }
}

/// LRU-2: gives up the expert whose second-most-recent use is oldest, so an
/// expert used once ranks below every expert used twice, however recent its
/// one use. Experts used once in a reply are common (about a thousand in
/// each recorded reply), and plain recency keeps each of them a while for
/// nothing.
#[derive(Debug, Default)]
pub struct SecondMostRecentUse {
    layer_count: usize,
    last_two_use_steps_by_expert: HashMap<ExpertKey, (u64, u64)>,
}

impl KeepingRule for SecondMostRecentUse {
    fn name(&self) -> String {
        "second most recent use (LRU-2)".to_owned()
    }

    fn prepare(&mut self, routed_reply: &RoutedReply) {
        self.layer_count = routed_reply.layer_count();
        self.last_two_use_steps_by_expert.clear();
    }

    fn starting_priority(&mut self, _expert: ExpertKey) -> (u64, u64) {
        (0, 0)
    }

    fn priority_after_use(
        &mut self,
        expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64) {
        let use_step = reply_step(replay_position, self.layer_count);
        let last_two_use_steps = self
            .last_two_use_steps_by_expert
            .entry(expert)
            .or_insert((0, 0));
        *last_two_use_steps = (last_two_use_steps.1, use_step);
        // The older of the two uses first, the newer to break ties.
        *last_two_use_steps
    }
}

/// Each expert's demand, `demand_by_layer[layer][expert]`, for the experts
/// with any.
pub(super) fn demand_by_expert(demand_by_layer: &[Vec<u64>]) -> HashMap<ExpertKey, u64> {
    let mut demand_by_expert = HashMap::new();
    for (layer_index, layer_demand) in demand_by_layer.iter().enumerate() {
        for (expert_id, &demand) in layer_demand.iter().enumerate() {
            if demand > 0 {
                demand_by_expert.insert(
                    ExpertKey {
                        layer_index,
                        expert_id: u16::try_from(expert_id).unwrap_or(u16::MAX),
                    },
                    demand,
                );
            }
        }
    }
    demand_by_expert
}

/// Decayed frequency whose every expert starts from a prior: its demand in
/// the prompt (and earlier replies) scaled to `prior_weight` reply uses at
/// the reply's first token. The prompt's routing is evidence the engine has
/// before the reply begins.
#[derive(Debug)]
pub struct PriorSeededDecayedFrequency {
    decayed_frequency: DecayedFrequency,
    prior_use_weight_by_expert: HashMap<ExpertKey, f64>,
}

impl PriorSeededDecayedFrequency {
    /// `demand_by_layer[layer][expert]` scaled so the most demanded expert
    /// starts with `prior_weight` uses.
    #[must_use]
    pub fn new(half_life_tokens: f64, demand_by_layer: &[Vec<u64>], prior_weight: f64) -> Self {
        let demand_by_expert = demand_by_expert(demand_by_layer);
        let largest_demand = demand_by_expert.values().copied().max().unwrap_or(0);
        let mut prior_use_weight_by_expert = HashMap::new();
        for (expert, demand) in demand_by_expert {
            prior_use_weight_by_expert
                .insert(expert, prior_weight * demand as f64 / largest_demand as f64);
        }
        Self {
            decayed_frequency: DecayedFrequency::new(half_life_tokens),
            prior_use_weight_by_expert,
        }
    }
}

impl KeepingRule for PriorSeededDecayedFrequency {
    fn name(&self) -> String {
        format!("{}, seeded from the prompt", self.decayed_frequency.name())
    }

    fn prepare(&mut self, routed_reply: &RoutedReply) {
        self.decayed_frequency.prepare(routed_reply);
        for (&expert, &prior_use_weight) in &self.prior_use_weight_by_expert {
            if let Some(slot) = self
                .decayed_frequency
                .use_weight_by_layer
                .get_mut(expert.layer_index)
                .and_then(|layer| layer.get_mut(usize::from(expert.expert_id)))
            {
                *slot = prior_use_weight;
            }
        }
    }

    fn starting_priority(&mut self, expert: ExpertKey) -> (u64, u64) {
        let prior_use_weight = self
            .prior_use_weight_by_expert
            .get(&expert)
            .copied()
            .unwrap_or(0.0);
        (prior_use_weight.to_bits(), 0)
    }

    fn priority_after_use(
        &mut self,
        expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64) {
        self.decayed_frequency
            .priority_after_use(expert, replay_position)
    }
}

/// Belady's MIN that sees only the next `lookahead_tokens` tokens: an expert
/// used within that window ranks by how soon; every other expert ranks below
/// all of them, by recency. With no lookahead it is least recently used;
/// with the whole reply it is Belady's MIN. How far ahead a rule must see to
/// come near Belady measures how much of the gap is knowing the future.
#[derive(Debug, Default)]
pub struct LimitedLookaheadBelady {
    lookahead_tokens: usize,
    belady_minimum: BeladyMinimum,
    layer_count: usize,
}

impl LimitedLookaheadBelady {
    #[must_use]
    pub fn new(lookahead_tokens: usize) -> Self {
        Self {
            lookahead_tokens,
            ..Self::default()
        }
    }

    fn priority_seen_from(&self, expert: ExpertKey, after_step: u64) -> (u64, u64) {
        // Saturating so a lookahead past the reply's end means the whole reply.
        let lookahead_steps =
            (self.lookahead_tokens as u64).saturating_mul(self.layer_count as u64);
        let (inverted_next_use, _) = self
            .belady_minimum
            .priority_for_next_use_after(expert, after_step);
        let next_use_step = u64::MAX - inverted_next_use;
        if inverted_next_use > 0 && next_use_step <= after_step.saturating_add(lookahead_steps) {
            // Seen ahead: above every unseen expert, sooner higher.
            (1, inverted_next_use)
        } else {
            // Not seen ahead: by recency, below every seen expert.
            (0, after_step)
        }
    }
}

impl KeepingRule for LimitedLookaheadBelady {
    fn name(&self) -> String {
        format!("Belady seeing {} tokens ahead", self.lookahead_tokens)
    }

    fn prepare(&mut self, routed_reply: &RoutedReply) {
        self.layer_count = routed_reply.layer_count();
        self.belady_minimum.prepare(routed_reply);
    }

    fn starting_priority(&mut self, expert: ExpertKey) -> (u64, u64) {
        self.priority_seen_from(expert, 0)
    }

    fn priority_after_use(
        &mut self,
        expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64) {
        let use_step = reply_step(replay_position, self.layer_count);
        self.priority_seen_from(expert, use_step)
    }

    fn admits(
        &mut self,
        _incoming: ExpertKey,
        incoming_priority: (u64, u64),
        _victim: ExpertKey,
        victim_priority: (u64, u64),
    ) -> bool {
        incoming_priority > victim_priority
    }
}

/// Gives up the held expert read the fewest times since it was seated, the
/// one used longest ago among equals: the rule today's engine keeps its
/// tables by.
///
/// The engine serves with its baseline decode policy
/// (`WorkerDecodeAstroExpertCachePolicy::Baseline`): every held expert
/// outside the route being served may be given up, the one read the fewest
/// times since it was seated first, and every newly read expert is seated.
/// A newcomer starts at no reads, so the next newcomer replaces it before any
/// expert the reply keeps coming back to: the established set is protected
/// without any cap or probation.
#[derive(Debug, Default)]
pub struct FewestReadsSinceSeated {
    layer_count: usize,
    reads_since_seated_by_expert: HashMap<ExpertKey, u64>,
    starting_reads_by_expert: HashMap<ExpertKey, u64>,
}

impl FewestReadsSinceSeated {
    /// Experts held when the reply began start with the prompt's demand for
    /// them, `prompt_demand_by_layer[layer][expert]`, standing for the reads
    /// the engine counted while the prompt was read. It is not exactly those
    /// reads (the prompt's final chunk weighs heavier, and an expert seated
    /// late missed the reads before it), but replays of a recorded reply came
    /// within 0.2% of the engine's own misses with it and 2.8% without.
    #[must_use]
    pub fn seeded_with_prompt_demand(prompt_demand_by_layer: &[Vec<u64>]) -> Self {
        let starting_reads_by_expert = demand_by_expert(prompt_demand_by_layer);
        Self {
            starting_reads_by_expert,
            ..Self::default()
        }
    }
}

impl KeepingRule for FewestReadsSinceSeated {
    fn name(&self) -> String {
        if self.starting_reads_by_expert.is_empty() {
            "fewest reads since seated".to_owned()
        } else {
            "fewest reads since seated, seeded from the prompt".to_owned()
        }
    }

    fn prepare(&mut self, routed_reply: &RoutedReply) {
        self.layer_count = routed_reply.layer_count();
        self.reads_since_seated_by_expert.clear();
    }

    fn starting_priority(&mut self, expert: ExpertKey) -> (u64, u64) {
        let starting_reads = self
            .starting_reads_by_expert
            .get(&expert)
            .copied()
            .unwrap_or(0);
        self.reads_since_seated_by_expert
            .insert(expert, starting_reads);
        (starting_reads, 0)
    }

    fn priority_after_use(
        &mut self,
        expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64) {
        let reads_since_seated = self.reads_since_seated_by_expert.entry(expert).or_insert(0);
        *reads_since_seated = reads_since_seated.saturating_add(1);
        (
            *reads_since_seated,
            reply_step(replay_position, self.layer_count),
        )
    }

    /// A read expert is seated with no reads counted: the read that brought
    /// it in is not a read from its table.
    fn priority_after_miss(
        &mut self,
        expert: ExpertKey,
        replay_position: ReplayPosition,
    ) -> (u64, u64) {
        self.reads_since_seated_by_expert.insert(expert, 0);
        (0, reply_step(replay_position, self.layer_count))
    }

    fn forget(&mut self, expert: ExpertKey) {
        self.reads_since_seated_by_expert.remove(&expert);
    }
}
