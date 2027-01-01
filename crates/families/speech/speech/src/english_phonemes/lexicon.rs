//! The Misaki American English lexicon: its gold and silver entries with
//! Misaki's case variants, and the lookups on them (a known word's spelling,
//! a letter-by-letter acronym, a symbol's word). How a word token is read
//! from these is `word_reading`'s job.
//!
//! `build.rs` compiles the vendored JSON lexicons into sorted binary tables
//! embedded directly in the binary, so `Lexicon::american()` is zero-cost with
//! zero runtime parsing, heap allocation, or `OnceLock` initialization.
//!
//! Misaki also reads a part-of-speech tag from spaCy for each word. This port
//! has no tagger, so a word with several readings takes its `DEFAULT` entry
//! (or `None` before a pause when present). The cost is the occasional
//! heteronym ("I read it yesterday" says "reed").

use std::cmp::Ordering;

use super::stress::{PRIMARY_STRESS, SECONDARY_STRESS, apply_stress};

const FLAG_HAS_DEFAULT: u8 = 0b001;
const FLAG_HAS_NONE_TAG: u8 = 0b010;
const FLAG_HAS_NONE_VALUE: u8 = 0b100;
const HEADER_COUNT_BYTES: usize = 4;
const OFFSET_ENTRY_BYTES: usize = 4;
const FIELD_LEN_BYTES: usize = 2;

static GOLD_LEXICON_BIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/us_gold.bin"));
static SILVER_LEXICON_BIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/us_silver.bin"));

static AMERICAN_LEXICON: Lexicon = Lexicon {
    gold_entries: LexiconTable::new(GOLD_LEXICON_BIN),
    silver_entries: LexiconTable::new(SILVER_LEXICON_BIN),
};

/// Symbols Misaki reads as words wherever they stand.
const SYMBOL_WORDS: [(&str, &str); 4] =
    [("%", "percent"), ("&", "and"), ("+", "plus"), ("@", "at")];

/// What the next word says about this one: whether it starts with a vowel,
/// `None` when a pause or the end follows.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WordContext {
    pub(crate) next_starts_with_vowel: Option<bool>,
}

/// Decoded spelling record from a compiled binary lexicon table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LexiconRecord<'a> {
    default_spelling: Option<&'a str>,
    has_none_tag: bool,
    none_spelling: Option<&'a str>,
}

/// Read-only view over a sorted binary lexicon table emitted by `build.rs`.
/// All reads use checked slicing so empty or corrupt bytes return `None`
/// instead of panicking.
#[derive(Clone, Copy, Debug)]
struct LexiconTable<'a> {
    bytes: &'a [u8],
}

impl<'a> LexiconTable<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    fn contains(&self, target_word: &str) -> bool {
        self.find_record_tail(target_word).is_some()
    }

    fn get(&self, target_word: &str) -> Option<LexiconRecord<'a>> {
        decode_record_tail(self.find_record_tail(target_word)?)
    }

    fn find_record_tail(&self, target_word: &str) -> Option<&'a [u8]> {
        let (entry_count, offsets_end) = self.table_bounds()?;
        let target_bytes = target_word.as_bytes();
        let mut low_index = 0usize;
        let mut high_index = entry_count;
        while low_index < high_index {
            let mid_index = low_index + (high_index - low_index) / 2;
            let record_bytes = self.record_slice(mid_index, offsets_end)?;
            let (candidate_word_bytes, after_word) = split_len_prefixed(record_bytes)?;
            match target_bytes.cmp(candidate_word_bytes) {
                Ordering::Equal => return Some(after_word),
                Ordering::Less => high_index = mid_index,
                Ordering::Greater => low_index = mid_index + 1,
            }
        }
        None
    }

    fn table_bounds(&self) -> Option<(usize, usize)> {
        let count_bytes: [u8; HEADER_COUNT_BYTES] =
            self.bytes.get(0..HEADER_COUNT_BYTES)?.try_into().ok()?;
        let entry_count = usize::try_from(u32::from_le_bytes(count_bytes)).ok()?;
        let offsets_byte_len = entry_count.checked_mul(OFFSET_ENTRY_BYTES)?;
        let offsets_end = HEADER_COUNT_BYTES.checked_add(offsets_byte_len)?;
        (offsets_end <= self.bytes.len()).then_some((entry_count, offsets_end))
    }

    fn record_slice(&self, entry_index: usize, offsets_end: usize) -> Option<&'a [u8]> {
        let offset_slot_start =
            HEADER_COUNT_BYTES.checked_add(entry_index.checked_mul(OFFSET_ENTRY_BYTES)?)?;
        let offset_slot_end = offset_slot_start.checked_add(OFFSET_ENTRY_BYTES)?;
        let offset_bytes: [u8; OFFSET_ENTRY_BYTES] = self
            .bytes
            .get(offset_slot_start..offset_slot_end)?
            .try_into()
            .ok()?;
        let record_start = usize::try_from(u32::from_le_bytes(offset_bytes)).ok()?;
        if record_start < offsets_end {
            return None;
        }
        self.bytes.get(record_start..)
    }
}

/// Gold (checked by hand) and silver (gap-filling) spellings, each grown with
/// the capitalised and lowercase variants Misaki adds.
pub(crate) struct Lexicon {
    gold_entries: LexiconTable<'static>,
    silver_entries: LexiconTable<'static>,
}

impl Lexicon {
    /// The compiled American English lexicon, embedded directly in the binary.
    pub(crate) fn american() -> &'static Lexicon {
        &AMERICAN_LEXICON
    }

    /// Whether `word` is spelled out in the gold or silver lexicon itself.
    pub(crate) fn has_entry(&self, word: &str) -> bool {
        self.gold_entries.contains(word) || self.silver_entries.contains(word)
    }

    pub(crate) fn is_known(&self, word: &str) -> bool {
        if self.gold_entries.contains(word)
            || self.silver_entries.contains(word)
            || SYMBOL_WORDS.iter().any(|(symbol, _)| *symbol == word)
        {
            return true;
        }
        if word.is_empty() || !word.chars().all(|letter| letter.is_ascii_alphabetic()) {
            return false;
        }
        if word.len() == 1 {
            return true;
        }
        if word == word.to_uppercase() && self.gold_entries.contains(&word.to_lowercase()) {
            return true;
        }
        word[1..] == word[1..].to_uppercase()
    }

    /// Misaki's `lookup` with no part-of-speech tag.
    pub(crate) fn lookup(
        &self,
        word: &str,
        stress_level: Option<f32>,
        context: Option<WordContext>,
    ) -> Option<String> {
        let lookup_word = if word == word.to_uppercase() && !self.gold_entries.contains(word) {
            word.to_lowercase()
        } else {
            word.to_owned()
        };
        let record = self
            .gold_entries
            .get(&lookup_word)
            .or_else(|| self.silver_entries.get(&lookup_word));
        let Some(spelling) = record.and_then(|record| record_spelling(record, context)) else {
            return self.spelled_letters(&lookup_word);
        };
        Some(apply_stress(&spelling, stress_level))
    }

    /// The default spelling of a gold entry, for the small words whose rules
    /// name one.
    pub(crate) fn gold_default(&self, word: &str) -> Option<String> {
        self.gold_entries
            .get(word)
            .and_then(|record| record_spelling(record, None))
    }

    /// An acronym read letter by letter, the last letter carrying the stress.
    pub(crate) fn spelled_letters(&self, word: &str) -> Option<String> {
        let letters: Vec<char> = word
            .chars()
            .filter(|letter| letter.is_alphabetic())
            .collect();
        if letters.is_empty() {
            return None;
        }
        let mut letter_phonemes = String::new();
        for letter in letters {
            letter_phonemes.push_str(&self.gold_default(&letter.to_uppercase().to_string())?);
        }
        let demoted = apply_stress(&letter_phonemes, Some(0.0));
        Some(match demoted.rsplit_once(SECONDARY_STRESS) {
            Some((before_last, last_letter)) => {
                format!("{before_last}{PRIMARY_STRESS}{last_letter}")
            }
            None => demoted,
        })
    }

    /// The symbol's word ("%" is "percent"), when `word` is one.
    pub(crate) fn symbol_phonemes(&self, word: &str) -> Option<String> {
        let (_, symbol_word) = SYMBOL_WORDS.iter().find(|(symbol, _)| *symbol == word)?;
        self.lookup(symbol_word, None, None)
    }
}

fn split_len_prefixed(cursor: &[u8]) -> Option<(&[u8], &[u8])> {
    let len_bytes: [u8; FIELD_LEN_BYTES] = cursor.get(0..FIELD_LEN_BYTES)?.try_into().ok()?;
    let payload_len = usize::from(u16::from_le_bytes(len_bytes));
    let payload_end = FIELD_LEN_BYTES.checked_add(payload_len)?;
    let payload = cursor.get(FIELD_LEN_BYTES..payload_end)?;
    let remainder = cursor.get(payload_end..)?;
    Some((payload, remainder))
}

fn decode_record_tail(after_word: &[u8]) -> Option<LexiconRecord<'_>> {
    let (&flags, after_flags) = after_word.split_first()?;
    let (default_bytes, after_default) = split_len_prefixed(after_flags)?;
    let (none_bytes, _) = split_len_prefixed(after_default)?;
    let default_spelling = optional_utf8_field(flags & FLAG_HAS_DEFAULT != 0, default_bytes)?;
    let none_spelling = optional_utf8_field(flags & FLAG_HAS_NONE_VALUE != 0, none_bytes)?;
    Some(LexiconRecord {
        default_spelling,
        has_none_tag: flags & FLAG_HAS_NONE_TAG != 0,
        none_spelling,
    })
}

fn optional_utf8_field(is_present: bool, field_bytes: &[u8]) -> Option<Option<&str>> {
    if !is_present {
        return Some(None);
    }
    std::str::from_utf8(field_bytes).ok().map(Some)
}

fn record_spelling(record: LexiconRecord<'_>, context: Option<WordContext>) -> Option<String> {
    let before_a_pause = context.is_some_and(|context| context.next_starts_with_vowel.is_none());
    let spelling = if before_a_pause && record.has_none_tag {
        record.none_spelling
    } else {
        record.default_spelling
    };
    spelling.map(str::to_owned)
}

#[cfg(test)]
pub(super) fn spoken_before_for_tests(
    word: &str,
    next_starts_with_vowel: Option<bool>,
) -> Option<String> {
    Lexicon::american().word_phonemes(
        word,
        WordContext {
            next_starts_with_vowel,
        },
    )
}

#[cfg(test)]
#[path = "lexicon_tests.rs"]
mod tests;
