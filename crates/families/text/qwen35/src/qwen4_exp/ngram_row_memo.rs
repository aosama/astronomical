//! Bounded lazy 8-way set-associative LRU memo for Qwen 4 / Flash-Next
//! storage-resident Layer-1 n-gram rows (#3175).
//!
//! Because `NgramTableShards` opens independent `F_NOCACHE` file descriptors on
//! the ~10.7–29.8 GB n-gram shards when streaming under memory pressure (while
//! allowing `macos_file_cache` reuse when every expert layer is resident), hot
//! recurring n-grams (common keywords, punctuation, indentation, and
//! speculative verify re-reads) are absorbed here in a bounded in-process memo
//! (`32,768` sets × `8` ways = `262,144` slots: `4 MiB` tag table plus lazy
//! 4,096-row payload slabs, up to ~`24–25 MiB` payload / ~`28–29 MiB` total at
//! 4-bit `96–100 B/row`, scaling linearly with row byte width).

const NGRAM_ROW_MEMO_WAYS: usize = 8;
/// `32,768` sets × `8` ways = `262,144` slots (`4 MiB` tags + lazy 4,096-row
/// payload slabs: ~`5–6 MiB` active on a 5K prompt, ~`28–29 MiB` total at full
/// occupancy). Sized so a 5K–16K prompt does not suffer set-conflict
/// self-evictions between spans.
const NGRAM_ROW_MEMO_SETS: usize = 32_768;
const NGRAM_ROW_MEMO_SLAB_ROWS: usize = 4_096;
const EMPTY_SLOT_ID: u32 = u32::MAX;
/// Largest power-of-two set count whose `set_count * NGRAM_ROW_MEMO_WAYS`
/// strictly stays below `EMPTY_SLOT_ID` so slot indices can never collide with
/// the empty-slot sentinel.
const MAX_NGRAM_ROW_MEMO_SETS: usize =
    (u32::MAX as usize / NGRAM_ROW_MEMO_WAYS).next_power_of_two() >> 1;

/// Fixed byte widths of one n-gram row's `(packed, scales, biases)` slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramRowByteLayout {
    pub packed_bytes: usize,
    pub scale_bytes: usize,
    pub bias_bytes: usize,
}

impl NgramRowByteLayout {
    #[must_use]
    pub const fn total_bytes(self) -> usize {
        self.packed_bytes + self.scale_bytes + self.bias_bytes
    }
}

#[derive(Clone, Copy, Debug)]
struct MemoTag {
    row_id: u64,
    slot_id: u32,
    last_touch: u32,
}

impl Default for MemoTag {
    fn default() -> Self {
        Self {
            row_id: 0,
            slot_id: EMPTY_SLOT_ID,
            last_touch: 0,
        }
    }
}

/// Bounded lazy 8-way set-associative LRU memo for storage-resident n-gram rows.
#[derive(Debug)]
pub struct NgramRowMemo {
    layout: NgramRowByteLayout,
    set_count: usize,
    tags: Vec<[MemoTag; NGRAM_ROW_MEMO_WAYS]>,
    payload_slabs: Vec<Box<[u8]>>,
    next_free_slot: u32,
    touch_clock: u32,
}

impl NgramRowMemo {
    /// Creates a memo with default serving capacity (`32,768` sets × `8` ways =
    /// `262,144` slots, allocating payload slabs lazily on misses).
    #[must_use]
    pub fn with_default_capacity(layout: NgramRowByteLayout) -> Self {
        Self::with_set_count(layout, NGRAM_ROW_MEMO_SETS)
    }

    /// Creates a memo with `set_count` sets (rounded up to a power of two,
    /// clamped to `[1, MAX_NGRAM_ROW_MEMO_SETS]`).
    #[must_use]
    pub fn with_set_count(layout: NgramRowByteLayout, set_count: usize) -> Self {
        let valid_sets = set_count
            .clamp(1, MAX_NGRAM_ROW_MEMO_SETS)
            .next_power_of_two();
        Self {
            layout,
            set_count: valid_sets,
            tags: vec![[MemoTag::default(); NGRAM_ROW_MEMO_WAYS]; valid_sets],
            payload_slabs: Vec::new(),
            next_free_slot: 0,
            touch_clock: 1,
        }
    }

    /// Exact heap bytes currently allocated by the tag array and lazy payload slabs.
    #[must_use]
    pub fn payload_byte_count(&self) -> usize {
        let tag_bytes = self.tags.len() * std::mem::size_of::<[MemoTag; NGRAM_ROW_MEMO_WAYS]>();
        let slab_bytes: usize = self.payload_slabs.iter().map(|slab| slab.len()).sum();
        tag_bytes + slab_bytes
    }

    /// Looks up `row_id`; on a hit, appends its `(packed, scale, bias)` bytes
    /// to the destination buffers, updates its LRU timestamp, and returns `true`.
    pub fn lookup_row_into(
        &mut self,
        row_id: u64,
        packed_destination: &mut Vec<u8>,
        scale_destination: &mut Vec<u8>,
        bias_destination: &mut Vec<u8>,
    ) -> bool {
        if self.layout.total_bytes() == 0 {
            return false;
        }
        let set_index = set_index_for_row(row_id, self.set_count);
        let found_slot = self.tags[set_index]
            .iter()
            .position(|tag| tag.slot_id != EMPTY_SLOT_ID && tag.row_id == row_id);
        let Some(way_index) = found_slot else {
            return false;
        };
        let slot_id = self.tags[set_index][way_index].slot_id;
        let touch = self.next_touch_tick();
        self.tags[set_index][way_index].last_touch = touch;
        let row_bytes = self.slot_slice(slot_id);
        let packed_end = self.layout.packed_bytes;
        let scale_end = packed_end + self.layout.scale_bytes;
        packed_destination.extend_from_slice(&row_bytes[..packed_end]);
        scale_destination.extend_from_slice(&row_bytes[packed_end..scale_end]);
        bias_destination.extend_from_slice(&row_bytes[scale_end..]);
        true
    }

    /// Inserts or refreshes `(row_id, packed, scale, bias)` in the 8-way set,
    /// allocating a 4,096-row payload slab lazily when needed and evicting the
    /// least-recently-used way when the set is full.
    pub fn insert_row(&mut self, row_id: u64, packed: &[u8], scale: &[u8], bias: &[u8]) {
        if self.layout.total_bytes() == 0
            || packed.len() != self.layout.packed_bytes
            || scale.len() != self.layout.scale_bytes
            || bias.len() != self.layout.bias_bytes
        {
            return;
        }
        let set_index = set_index_for_row(row_id, self.set_count);
        let way_index = choose_way_index(&self.tags[set_index], row_id);
        let existing_slot = self.tags[set_index][way_index].slot_id;
        let slot_id = if existing_slot != EMPTY_SLOT_ID {
            existing_slot
        } else {
            self.allocate_slot()
        };
        let touch = self.next_touch_tick();
        self.tags[set_index][way_index] = MemoTag {
            row_id,
            slot_id,
            last_touch: touch,
        };
        let packed_end = self.layout.packed_bytes;
        let scale_end = packed_end + self.layout.scale_bytes;
        let slot_bytes = self.slot_slice_mut(slot_id);
        slot_bytes[..packed_end].copy_from_slice(packed);
        slot_bytes[packed_end..scale_end].copy_from_slice(scale);
        slot_bytes[scale_end..].copy_from_slice(bias);
    }

    fn allocate_slot(&mut self) -> u32 {
        let slot_id = self.next_free_slot;
        let slab_index = (slot_id as usize) / NGRAM_ROW_MEMO_SLAB_ROWS;
        if slab_index >= self.payload_slabs.len() {
            let slab_byte_count = NGRAM_ROW_MEMO_SLAB_ROWS * self.layout.total_bytes();
            self.payload_slabs
                .push(vec![0_u8; slab_byte_count].into_boxed_slice());
        }
        self.next_free_slot = self.next_free_slot.saturating_add(1);
        slot_id
    }

    fn slot_location(&self, slot_id: u32) -> (usize, std::ops::Range<usize>) {
        let row_bytes = self.layout.total_bytes();
        let slab_index = (slot_id as usize) / NGRAM_ROW_MEMO_SLAB_ROWS;
        let offset = ((slot_id as usize) % NGRAM_ROW_MEMO_SLAB_ROWS) * row_bytes;
        (slab_index, offset..offset + row_bytes)
    }

    fn slot_slice(&self, slot_id: u32) -> &[u8] {
        let (slab_index, range) = self.slot_location(slot_id);
        &self.payload_slabs[slab_index][range]
    }

    fn slot_slice_mut(&mut self, slot_id: u32) -> &mut [u8] {
        let (slab_index, range) = self.slot_location(slot_id);
        &mut self.payload_slabs[slab_index][range]
    }

    fn next_touch_tick(&mut self) -> u32 {
        // Normalize before reading `tick` so the touching entry gets `2` rather
        // than `u32::MAX`, which would pin it against eviction after wraparound.
        if self.touch_clock == u32::MAX {
            self.normalize_touch_clocks();
        }
        let tick = self.touch_clock;
        self.touch_clock += 1;
        tick
    }

    fn normalize_touch_clocks(&mut self) {
        for set in &mut self.tags {
            for tag in set.iter_mut() {
                if tag.slot_id != EMPTY_SLOT_ID {
                    tag.last_touch = 1;
                }
            }
        }
        self.touch_clock = 2;
    }
}

pub(super) const fn splitmix64_next(seed: u64) -> u64 {
    let mixed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let step_one = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let step_two = (step_one ^ (step_one >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    step_two ^ (step_two >> 31)
}

const fn set_index_for_row(row_id: u64, set_count: usize) -> usize {
    (splitmix64_next(row_id) as usize) & (set_count - 1)
}

fn choose_way_index(set: &[MemoTag; NGRAM_ROW_MEMO_WAYS], row_id: u64) -> usize {
    if let Some(existing) = set
        .iter()
        .position(|tag| tag.slot_id != EMPTY_SLOT_ID && tag.row_id == row_id)
    {
        return existing;
    }
    if let Some(empty) = set.iter().position(|tag| tag.slot_id == EMPTY_SLOT_ID) {
        return empty;
    }
    set.iter()
        .enumerate()
        .min_by_key(|(_, tag)| tag.last_touch)
        .map(|(index, _)| index)
        .unwrap_or(0)
}

#[cfg(test)]
mod ngram_row_memo_tests {
    use super::{NGRAM_ROW_MEMO_SLAB_ROWS, NgramRowByteLayout, NgramRowMemo};

    fn sample_layout() -> NgramRowByteLayout {
        NgramRowByteLayout {
            packed_bytes: 8,
            scale_bytes: 2,
            bias_bytes: 2,
        }
    }

    #[test]
    fn should_allocate_slabs_lazily_hit_memoized_rows_and_evict_lru_way_on_set_overflow() {
        let mut memo = NgramRowMemo::with_set_count(sample_layout(), 1);
        let initial_bytes = memo.payload_byte_count();
        assert!(initial_bytes > 0);

        for row_id in 0_u64..8 {
            memo.insert_row(
                row_id,
                &[row_id as u8; 8],
                &[row_id as u8 + 10; 2],
                &[row_id as u8 + 20; 2],
            );
        }
        assert!(memo.payload_byte_count() > initial_bytes);

        // Touch row 0 so row 1 becomes the least-recently-used way.
        let (mut packed_bytes, mut scale_bytes, mut bias_bytes) =
            (Vec::new(), Vec::new(), Vec::new());
        assert!(memo.lookup_row_into(0, &mut packed_bytes, &mut scale_bytes, &mut bias_bytes));
        assert_eq!(packed_bytes, vec![0_u8; 8]);
        assert_eq!(scale_bytes, vec![10_u8; 2]);
        assert_eq!(bias_bytes, vec![20_u8; 2]);

        memo.insert_row(8, &[88_u8; 8], &[99_u8; 2], &[77_u8; 2]);
        assert!(!memo.lookup_row_into(1, &mut packed_bytes, &mut scale_bytes, &mut bias_bytes));
        packed_bytes.clear();
        scale_bytes.clear();
        bias_bytes.clear();
        assert!(memo.lookup_row_into(0, &mut packed_bytes, &mut scale_bytes, &mut bias_bytes));
        assert!(memo.lookup_row_into(8, &mut packed_bytes, &mut scale_bytes, &mut bias_bytes));
        assert_eq!(&packed_bytes[8..16], &[88_u8; 8]);
    }

    #[test]
    fn should_evict_normally_after_touch_clock_wraparound() {
        let mut memo = NgramRowMemo::with_set_count(sample_layout(), 1);
        for row_id in 0_u64..8 {
            memo.insert_row(row_id, &[row_id as u8; 8], &[1; 2], &[2; 2]);
        }
        memo.touch_clock = u32::MAX;
        // Touch row 0 right at wraparound; it must get tick=2 (not u32::MAX),
        // then touching rows 1..=7 makes row 0 the LRU victim on the next insert.
        let (mut packed_bytes, mut scale_bytes, mut bias_bytes) =
            (Vec::new(), Vec::new(), Vec::new());
        assert!(memo.lookup_row_into(0, &mut packed_bytes, &mut scale_bytes, &mut bias_bytes));
        for row_id in 1_u64..8 {
            assert!(memo.lookup_row_into(
                row_id,
                &mut packed_bytes,
                &mut scale_bytes,
                &mut bias_bytes
            ));
        }
        memo.insert_row(99, &[99; 8], &[1; 2], &[2; 2]);
        assert!(
            !memo.lookup_row_into(0, &mut packed_bytes, &mut scale_bytes, &mut bias_bytes),
            "row 0 touched at u32::MAX must not stay pinned after subsequent touches"
        );
    }

    #[test]
    fn should_allocate_second_slab_across_slab_boundary_and_refresh_existing_row_in_place() {
        let mut memo = NgramRowMemo::with_set_count(sample_layout(), 1024);
        let row_count = NGRAM_ROW_MEMO_SLAB_ROWS + 64;
        for row_id in 0_u64..(row_count as u64) {
            let tag_byte = (row_id & 0xFF) as u8;
            memo.insert_row(row_id, &[tag_byte; 8], &[1; 2], &[2; 2]);
        }
        assert!(
            memo.payload_slabs.len() >= 2,
            "inserting past one 4,096-row slab must lazily allocate a second slab"
        );
        let slots_before = memo.next_free_slot;
        memo.insert_row(0, &[0xEE; 8], &[0xCC; 2], &[0xDD; 2]);
        assert_eq!(
            memo.next_free_slot, slots_before,
            "refreshing an existing row must reuse its slot"
        );
        let (mut packed_bytes, mut scale_bytes, mut bias_bytes) =
            (Vec::new(), Vec::new(), Vec::new());
        assert!(memo.lookup_row_into(0, &mut packed_bytes, &mut scale_bytes, &mut bias_bytes));
        assert_eq!(packed_bytes, vec![0xEE; 8]);
        assert_eq!(scale_bytes, vec![0xCC; 2]);
        assert_eq!(bias_bytes, vec![0xDD; 2]);
    }

    #[test]
    fn should_normalize_zero_and_non_power_of_two_set_counts_and_ignore_invalid_inserts() {
        assert_eq!(
            NgramRowMemo::with_set_count(sample_layout(), 0).set_count,
            1
        );
        assert_eq!(
            NgramRowMemo::with_set_count(sample_layout(), 5).set_count,
            8
        );

        let mut zero_memo = NgramRowMemo::with_set_count(
            NgramRowByteLayout {
                packed_bytes: 0,
                scale_bytes: 0,
                bias_bytes: 0,
            },
            4,
        );
        let (mut packed_bytes, mut scale_bytes, mut bias_bytes) =
            (Vec::new(), Vec::new(), Vec::new());
        zero_memo.insert_row(1, &[], &[], &[]);
        assert!(!zero_memo.lookup_row_into(
            1,
            &mut packed_bytes,
            &mut scale_bytes,
            &mut bias_bytes
        ));

        let mut valid_memo = NgramRowMemo::with_set_count(sample_layout(), 4);
        // Mismatched packed, scale, or bias lengths must all be rejected.
        valid_memo.insert_row(7, &[1, 2], &[3, 4], &[5, 6]);
        valid_memo.insert_row(8, &[1; 8], &[3], &[5, 6]);
        valid_memo.insert_row(9, &[1; 8], &[3, 4], &[5]);
        for rejected_row_id in [7_u64, 8, 9] {
            assert!(!valid_memo.lookup_row_into(
                rejected_row_id,
                &mut packed_bytes,
                &mut scale_bytes,
                &mut bias_bytes
            ));
        }

        // Default capacity and clamping sanity check.
        let default_memo = NgramRowMemo::with_default_capacity(sample_layout());
        assert_eq!(default_memo.set_count, super::NGRAM_ROW_MEMO_SETS);
        assert_eq!(
            default_memo.payload_byte_count(),
            super::NGRAM_ROW_MEMO_SETS
                * super::NGRAM_ROW_MEMO_WAYS
                * std::mem::size_of::<super::MemoTag>()
        );
    }
}
