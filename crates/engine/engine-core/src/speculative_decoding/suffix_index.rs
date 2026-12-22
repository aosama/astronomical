//! Bounded-way open-addressing 3-gram and 6-gram suffix index with an O(1)
//! sequential continuation cursor hint and optional multi-occurrence consensus.
//!
//! Why dual 3-gram + 6-gram tables with a continuation cursor:
//! In long source files (5K–128K tokens), common 3-token code trigrams such as
//! indentation, closing braces, and method prefixes occur hundreds of times and
//! evict older positions from any bounded 3-gram bucket. Indexing 6-grams keeps
//! unique code signatures directly addressable, while the continuation cursor
//! checks the exact next offset of the previous match in O(1) before touching
//! either hash table.

/// Most recent occurrence positions retained per hash bucket.
pub const BUCKET_WAY_COUNT: usize = 8;

/// Maximum backward match length checked per candidate position.
pub const DEFAULT_MAXIMUM_MATCH_LENGTH: usize = 64;

/// Maximum token advance over which the sequential continuation cursor stays valid.
const MAXIMUM_CURSOR_ADVANCE_TOKENS: usize = 256;

/// Initial slot capacity for short prompts; grows dynamically at 50% load so
/// short requests do not allocate tens of megabytes of empty hash buckets.
const INITIAL_TABLE_SLOT_COUNT: usize = 1024;

/// Upper bound on hash-table slot count (~1M slots = ~40 MB per table max).
const MAXIMUM_TABLE_SLOT_COUNT: usize = 1 << 20;

/// One open-addressing bucket storing up to `BUCKET_WAY_COUNT` recent end
/// indices for a single n-gram key, ordered most-recent first.
#[derive(Debug, Clone, Copy, Default)]
struct IndexBucket {
    /// Non-zero hashed key (`0` marks an empty bucket).
    key: u64,
    /// End indices in `history`, most-recent first.
    end_positions: [u32; BUCKET_WAY_COUNT],
    /// Number of valid entries in `end_positions` (`0..=BUCKET_WAY_COUNT`).
    occupied_ways: u8,
}

impl IndexBucket {
    fn record_position(&mut self, end_position: u32) {
        let mut way_index = BUCKET_WAY_COUNT - 1;
        while way_index > 0 {
            self.end_positions[way_index] = self.end_positions[way_index - 1];
            way_index -= 1;
        }
        self.end_positions[0] = end_position;
        if usize::from(self.occupied_ways) < BUCKET_WAY_COUNT {
            self.occupied_ways += 1;
        }
    }
}

/// Open-addressing hash table that doubles up to `MAXIMUM_TABLE_SLOT_COUNT`
/// when load exceeds 50%, avoiding linear probe clustering without per-key heap
/// allocations.
#[derive(Debug, Clone)]
struct OpenAddressTable {
    buckets: Vec<IndexBucket>,
    occupied_bucket_count: usize,
}

impl OpenAddressTable {
    fn with_expected_entries(expected_entry_count: usize) -> Self {
        let target_slots = expected_entry_count
            .saturating_mul(2)
            .max(INITIAL_TABLE_SLOT_COUNT)
            .next_power_of_two()
            .min(MAXIMUM_TABLE_SLOT_COUNT);
        Self {
            buckets: vec![IndexBucket::default(); target_slots],
            occupied_bucket_count: 0,
        }
    }

    fn insert(&mut self, key: u64, end_position: u32) {
        if self.should_grow() {
            self.grow();
        }
        let mask = self.buckets.len() - 1;
        let mut slot_index = (key as usize) & mask;
        for _ in 0..self.buckets.len() {
            let bucket = &mut self.buckets[slot_index];
            if bucket.key == key {
                bucket.record_position(end_position);
                return;
            }
            if bucket.key == 0 {
                bucket.key = key;
                bucket.record_position(end_position);
                self.occupied_bucket_count += 1;
                return;
            }
            slot_index = (slot_index + 1) & mask;
        }
    }

    fn lookup(&self, key: u64) -> Option<&IndexBucket> {
        let mask = self.buckets.len() - 1;
        let mut slot_index = (key as usize) & mask;
        for _ in 0..self.buckets.len() {
            let bucket = &self.buckets[slot_index];
            if bucket.key == key {
                return Some(bucket);
            }
            if bucket.key == 0 {
                return None;
            }
            slot_index = (slot_index + 1) & mask;
        }
        None
    }

    fn should_grow(&self) -> bool {
        self.buckets.len() < MAXIMUM_TABLE_SLOT_COUNT
            && self.occupied_bucket_count.saturating_mul(2) >= self.buckets.len()
    }

    fn grow(&mut self) {
        let doubled_slot_count = (self.buckets.len() * 2).min(MAXIMUM_TABLE_SLOT_COUNT);
        let mut grown_buckets = vec![IndexBucket::default(); doubled_slot_count];
        let mask = doubled_slot_count - 1;
        for existing_bucket in &self.buckets {
            if existing_bucket.key == 0 {
                continue;
            }
            let mut slot_index = (existing_bucket.key as usize) & mask;
            while grown_buckets[slot_index].key != 0 {
                slot_index = (slot_index + 1) & mask;
            }
            grown_buckets[slot_index] = *existing_bucket;
        }
        self.buckets = grown_buckets;
    }
}

/// Best earlier suffix match found inside `SuffixIndex`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedSuffixMatch {
    /// Proposed continuation tokens immediately following the matched occurrence.
    pub continuation_tokens: Vec<u32>,
    /// Number of consecutive trailing tokens that matched the earlier occurrence.
    pub match_length: usize,
}

/// Configuration for `SuffixIndex` lookup behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuffixIndexConfig {
    /// Minimum backward match length required to emit a proposal (at least 3).
    pub minimum_match_length: usize,
    /// Maximum backward match length compared per candidate.
    pub maximum_match_length: usize,
    /// When non-zero, enables multi-occurrence consensus mode: if two or more
    /// earlier occurrences match, only their agreed continuation prefix is
    /// proposed; a single occurrence must match at least this many tokens.
    pub consensus_single_minimum: usize,
}

impl Default for SuffixIndexConfig {
    fn default() -> Self {
        Self {
            minimum_match_length: 3,
            maximum_match_length: DEFAULT_MAXIMUM_MATCH_LENGTH,
            consensus_single_minimum: 0,
        }
    }
}

/// Incremental 3-gram + 6-gram suffix index with sequential cursor acceleration.
#[derive(Debug, Clone)]
pub struct SuffixIndex {
    config: SuffixIndexConfig,
    token_history: Vec<u32>,
    trigram_table: OpenAddressTable,
    sixgram_table: OpenAddressTable,
    cursor_end_position: usize,
    cursor_query_position: usize,
    has_cursor: bool,
}

impl SuffixIndex {
    /// Creates an index seeded with `initial_tokens`.
    #[must_use]
    pub fn from_tokens(initial_tokens: &[u32], config: SuffixIndexConfig) -> Self {
        let normalized_config = SuffixIndexConfig {
            minimum_match_length: config.minimum_match_length.max(3),
            maximum_match_length: config
                .maximum_match_length
                .max(config.minimum_match_length.max(3)),
            consensus_single_minimum: config.consensus_single_minimum,
        };
        let mut index = Self {
            config: normalized_config,
            token_history: Vec::with_capacity(initial_tokens.len()),
            trigram_table: OpenAddressTable::with_expected_entries(initial_tokens.len()),
            sixgram_table: OpenAddressTable::with_expected_entries(initial_tokens.len()),
            cursor_end_position: 0,
            cursor_query_position: 0,
            has_cursor: false,
        };
        index.append(initial_tokens);
        index
    }

    /// Appends committed tokens to history and updates both the 3-gram and
    /// 6-gram open-addressing tables.
    pub fn append(&mut self, tokens: &[u32]) {
        for &token_id in tokens {
            self.token_history.push(token_id);
            let end_position = self.token_history.len() - 1;
            let Ok(end_position_u32) = u32::try_from(end_position) else {
                continue;
            };
            if end_position >= 2 {
                let key3 = hash_trigram(&self.token_history, end_position);
                self.trigram_table.insert(key3, end_position_u32);
            }
            if end_position >= 5 {
                let key6 = hash_sixgram(&self.token_history, end_position);
                self.sixgram_table.insert(key6, end_position_u32);
            }
        }
    }

    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.token_history
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.token_history.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.token_history.is_empty()
    }

    /// Returns `(source_end_position, query_position)` of the most recent
    /// committed match recorded on the sequential continuation cursor.
    #[must_use]
    pub const fn cursor_positions(&self) -> Option<(usize, usize)> {
        if self.has_cursor {
            Some((self.cursor_end_position, self.cursor_query_position))
        } else {
            None
        }
    }

    /// Re-anchors the sequential continuation cursor after an edit realignment
    /// so subsequent accepted tokens resume O(1) lockstep checks immediately.
    pub fn sync_cursor(&mut self, source_end_position: usize, query_position: usize) {
        if source_end_position < query_position && query_position < self.token_history.len() {
            self.cursor_end_position = source_end_position;
            self.cursor_query_position = query_position;
            self.has_cursor = true;
        }
    }

    /// Proposes up to `maximum_tokens` continuation tokens following the best
    /// earlier occurrence of the current history tail.
    pub fn propose(&mut self, maximum_tokens: usize) -> Option<IndexedSuffixMatch> {
        self.propose_with_limit(self.token_history.len(), maximum_tokens, true)
    }

    /// Proposes up to `maximum_tokens` continuation tokens for `history`
    /// virtually extended by `speculative_tail` (e.g. an MTP or DFlash draft),
    /// without mutating committed history or cursor state.
    pub fn propose_after(
        &mut self,
        speculative_tail: &[u32],
        maximum_tokens: usize,
    ) -> Option<IndexedSuffixMatch> {
        if speculative_tail.is_empty() {
            return self.propose(maximum_tokens);
        }
        let committed_len = self.token_history.len();
        self.token_history.extend_from_slice(speculative_tail);
        let proposal = self.propose_with_limit(committed_len, maximum_tokens, false);
        self.token_history.truncate(committed_len);
        proposal
    }

    fn propose_with_limit(
        &mut self,
        committed_len: usize,
        maximum_tokens: usize,
        update_cursor: bool,
    ) -> Option<IndexedSuffixMatch> {
        if maximum_tokens == 0 || self.token_history.len() < 4 {
            return None;
        }
        if self.config.consensus_single_minimum > 0 {
            return self.propose_consensus(committed_len, maximum_tokens);
        }
        self.propose_longest(committed_len, maximum_tokens, update_cursor)
    }

    fn propose_longest(
        &mut self,
        committed_len: usize,
        maximum_tokens: usize,
        update_cursor: bool,
    ) -> Option<IndexedSuffixMatch> {
        let query_end = self.token_history.len() - 1;
        let max_candidate_end = committed_len.min(query_end);
        let mut best_end = 0usize;
        let mut best_length = 0usize;

        // 1. O(1) sequential continuation cursor check.
        if self.has_cursor && query_end > self.cursor_query_position {
            let advance = query_end - self.cursor_query_position;
            let predicted_end = self.cursor_end_position.saturating_add(advance);
            if advance <= MAXIMUM_CURSOR_ADVANCE_TOKENS && predicted_end < max_candidate_end {
                consider_candidate(
                    &self.token_history,
                    predicted_end,
                    query_end,
                    self.config.maximum_match_length,
                    &mut best_end,
                    &mut best_length,
                );
            }
        }

        // 2. 6-gram lookup: avoids eviction by frequent code trigrams.
        if query_end >= 5 && best_length < self.config.maximum_match_length {
            let key6 = hash_sixgram(&self.token_history, query_end);
            if let Some(bucket) = self.sixgram_table.lookup(key6) {
                scan_bucket_candidates(
                    &self.token_history,
                    bucket,
                    max_candidate_end,
                    query_end,
                    self.config.maximum_match_length,
                    &mut best_end,
                    &mut best_length,
                );
            }
        }

        // 3. 3-gram fallback for shorter 3..5-token matches.
        if best_length < self.config.maximum_match_length {
            let key3 = hash_trigram(&self.token_history, query_end);
            if let Some(bucket) = self.trigram_table.lookup(key3) {
                scan_bucket_candidates(
                    &self.token_history,
                    bucket,
                    max_candidate_end,
                    query_end,
                    self.config.maximum_match_length,
                    &mut best_end,
                    &mut best_length,
                );
            }
        }

        if best_length < self.config.minimum_match_length {
            return None;
        }
        if update_cursor {
            self.cursor_end_position = best_end;
            self.cursor_query_position = query_end;
            self.has_cursor = true;
        }
        let copy_start = best_end + 1;
        let copy_end = (copy_start + maximum_tokens).min(self.token_history.len());
        if copy_start >= copy_end {
            return None;
        }
        Some(IndexedSuffixMatch {
            continuation_tokens: self.token_history[copy_start..copy_end].to_vec(),
            match_length: best_length,
        })
    }

    fn propose_consensus(
        &self,
        committed_len: usize,
        maximum_tokens: usize,
    ) -> Option<IndexedSuffixMatch> {
        let query_end = self.token_history.len() - 1;
        let max_candidate_end = committed_len.min(query_end);
        let key3 = hash_trigram(&self.token_history, query_end);
        let bucket = self.trigram_table.lookup(key3)?;
        let mut matched_ends = [0usize; BUCKET_WAY_COUNT];
        let mut matched_lengths = [0usize; BUCKET_WAY_COUNT];
        let mut match_count = 0usize;
        for &raw_end in &bucket.end_positions[..usize::from(bucket.occupied_ways)] {
            let candidate_end = raw_end as usize;
            if candidate_end >= max_candidate_end {
                continue;
            }
            let length = backward_match_length(
                &self.token_history,
                candidate_end,
                query_end,
                self.config.maximum_match_length,
            );
            if length >= self.config.minimum_match_length {
                matched_ends[match_count] = candidate_end;
                matched_lengths[match_count] = length;
                match_count += 1;
            }
        }
        if match_count == 0 {
            return None;
        }
        if match_count >= 2 {
            let agreed = common_continuation_prefix(
                &self.token_history,
                &matched_ends[..match_count],
                query_end,
                maximum_tokens,
            );
            if !agreed.is_empty() {
                return Some(IndexedSuffixMatch {
                    continuation_tokens: agreed,
                    match_length: matched_lengths[0].min(matched_lengths[1]),
                });
            }
        }
        let mut longest_index = 0usize;
        for index in 1..match_count {
            if matched_lengths[index] > matched_lengths[longest_index] {
                longest_index = index;
            }
        }
        if matched_lengths[longest_index] < self.config.consensus_single_minimum {
            return None;
        }
        let copy_start = matched_ends[longest_index] + 1;
        let copy_end = (copy_start + maximum_tokens).min(self.token_history.len());
        if copy_start >= copy_end {
            return None;
        }
        Some(IndexedSuffixMatch {
            continuation_tokens: self.token_history[copy_start..copy_end].to_vec(),
            match_length: matched_lengths[longest_index],
        })
    }
}

fn scan_bucket_candidates(
    token_history: &[u32],
    bucket: &IndexBucket,
    max_candidate_end: usize,
    query_end: usize,
    maximum_match_length: usize,
    best_end: &mut usize,
    best_length: &mut usize,
) {
    for &raw_end in &bucket.end_positions[..usize::from(bucket.occupied_ways)] {
        let candidate_end = raw_end as usize;
        if candidate_end >= max_candidate_end {
            continue;
        }
        consider_candidate(
            token_history,
            candidate_end,
            query_end,
            maximum_match_length,
            best_end,
            best_length,
        );
        if *best_length == maximum_match_length {
            break;
        }
    }
}

fn consider_candidate(
    token_history: &[u32],
    candidate_end: usize,
    query_end: usize,
    maximum_match_length: usize,
    best_end: &mut usize,
    best_length: &mut usize,
) {
    let length = backward_match_length(
        token_history,
        candidate_end,
        query_end,
        maximum_match_length,
    );
    if length > *best_length {
        *best_length = length;
        *best_end = candidate_end;
    }
}

fn backward_match_length(
    token_history: &[u32],
    candidate_end: usize,
    query_end: usize,
    maximum_match_length: usize,
) -> usize {
    let limit = maximum_match_length.min(candidate_end + 1);
    let mut matched = 0usize;
    while matched < limit
        && token_history[candidate_end - matched] == token_history[query_end - matched]
    {
        matched += 1;
    }
    matched
}

fn common_continuation_prefix(
    token_history: &[u32],
    matched_ends: &[usize],
    query_end: usize,
    maximum_tokens: usize,
) -> Vec<u32> {
    let mut prefix = Vec::with_capacity(maximum_tokens);
    for offset in 0..maximum_tokens {
        let first_pos = matched_ends[0] + 1 + offset;
        if first_pos > query_end {
            break;
        }
        let expected_token = token_history[first_pos];
        let mut all_agree = true;
        for &other_end in &matched_ends[1..] {
            let other_pos = other_end + 1 + offset;
            if other_pos > query_end || token_history[other_pos] != expected_token {
                all_agree = false;
                break;
            }
        }
        if !all_agree {
            break;
        }
        prefix.push(expected_token);
    }
    prefix
}

pub(super) fn mix_u64(mut hash_input: u64) -> u64 {
    hash_input ^= hash_input >> 33;
    hash_input = hash_input.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash_input ^= hash_input >> 33;
    hash_input = hash_input.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    hash_input ^ (hash_input >> 33)
}

fn hash_trigram(token_history: &[u32], end_position: usize) -> u64 {
    let first = u64::from(token_history[end_position - 2]);
    let second = u64::from(token_history[end_position - 1]);
    let third = u64::from(token_history[end_position]);
    let combined = first.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ mix_u64(second.wrapping_add(0x632b_e59b_d9b4_e019))
        ^ (third << 1);
    mix_u64(combined) | 1
}

fn hash_sixgram(token_history: &[u32], end_position: usize) -> u64 {
    let mut hash_state = 0x517c_c1b7_2722_0a95u64;
    for offset in (0..=5).rev() {
        let token_word = u64::from(token_history[end_position - offset]);
        hash_state = mix_u64(hash_state ^ token_word.wrapping_add(0x9e37_79b9_7f4a_7c15));
    }
    hash_state | 1
}
