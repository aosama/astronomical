//! Compiles the vendored Misaki American English JSON lexicons into sorted,
//! compact binary tables in `OUT_DIR` so runtime startup requires zero JSON
//! parsing, zero heap allocation, and zero `OnceLock` initialization cost.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;

use serde_json::Value;

const FLAG_HAS_DEFAULT: u8 = 0b001;
const FLAG_HAS_NONE_TAG: u8 = 0b010;
const FLAG_HAS_NONE_VALUE: u8 = 0b100;
const HEADER_COUNT_BYTES: usize = 4;
const OFFSET_ENTRY_BYTES: usize = 4;

/// Only the fields runtime lookups ever read from a Misaki entry.
#[derive(Clone, Debug)]
struct CompactEntry {
    default_spelling: Option<String>,
    // Tracked separately from `none_spelling` so `"None": null` (explicitly
    // silent before a pause) stays distinct from an absent `"None"` tag.
    has_none_tag: bool,
    none_spelling: Option<String>,
}

fn main() {
    let manifest_dir_os = env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set");
    let out_dir_os = env::var_os("OUT_DIR").expect("OUT_DIR is set");
    let manifest_dir = Path::new(&manifest_dir_os);
    let out_dir = Path::new(&out_dir_os);

    compile_lexicon(manifest_dir, out_dir, "lexicon/us_gold.json", "us_gold.bin");
    compile_lexicon(
        manifest_dir,
        out_dir,
        "lexicon/us_silver.json",
        "us_silver.bin",
    );
}

fn compile_lexicon(
    manifest_dir: &Path,
    out_dir: &Path,
    source_rel_path: &str,
    output_file_name: &str,
) {
    println!("cargo:rerun-if-changed={source_rel_path}");
    let source_path = manifest_dir.join(source_rel_path);
    let lexicon_json = fs::read_to_string(&source_path)
        .unwrap_or_else(|error| panic!("failed to read {source_rel_path}: {error}"));
    let expanded_entries = build_expanded_entries(&lexicon_json, source_rel_path);
    let encoded_table = encode_table(&expanded_entries, source_rel_path);
    let output_path = out_dir.join(output_file_name);
    fs::write(&output_path, encoded_table)
        .unwrap_or_else(|error| panic!("failed to write {}: {error}", output_path.display()));
}

/// Parses one lexicon JSON object and expands Misaki's case variants: a
/// lowercase entry also answers for its Capitalised form and vice versa,
/// without overwriting any key explicitly present in the JSON.
///
/// Using `BTreeMap` keeps entries deterministically sorted by UTF-8 byte order
/// (`Ord for str` compares raw UTF-8 bytes), matching runtime binary search.
fn build_expanded_entries(
    lexicon_json: &str,
    source_label: &str,
) -> BTreeMap<String, CompactEntry> {
    let parsed_entries: serde_json::Map<String, Value> = serde_json::from_str(lexicon_json)
        .unwrap_or_else(|error| {
            panic!("vendored Misaki lexicon {source_label} is invalid JSON: {error}")
        });
    let mut entries: BTreeMap<String, CompactEntry> = BTreeMap::new();
    let mut case_variants: Vec<(String, String)> = Vec::new();
    for (word, spelling_value) in parsed_entries {
        record_case_variant(&word, &mut case_variants);
        if let Some(entry) = parse_compact_entry(&spelling_value) {
            entries.insert(word, entry);
        }
    }
    for (variant_word, source_word) in case_variants {
        if entries.contains_key(&variant_word) {
            continue;
        }
        if let Some(source_entry) = entries.get(&source_word).cloned() {
            entries.insert(variant_word, source_entry);
        }
    }
    entries
}

fn record_case_variant(word: &str, case_variants: &mut Vec<(String, String)>) {
    if word.chars().count() < 2 {
        return;
    }
    let lowercase_word = word.to_lowercase();
    let capitalised_word = capitalised(word);
    if word == lowercase_word && word != capitalised_word {
        case_variants.push((capitalised_word, word.to_owned()));
    } else if word == capitalised(&lowercase_word) {
        case_variants.push((lowercase_word, word.to_owned()));
    }
}

fn parse_compact_entry(spelling_value: &Value) -> Option<CompactEntry> {
    match spelling_value {
        Value::String(spelling) => Some(CompactEntry {
            default_spelling: Some(spelling.clone()),
            has_none_tag: false,
            none_spelling: None,
        }),
        Value::Object(spelling_by_tag) => Some(CompactEntry {
            default_spelling: spelling_by_tag
                .get("DEFAULT")
                .and_then(Value::as_str)
                .map(str::to_owned),
            has_none_tag: spelling_by_tag.contains_key("None"),
            none_spelling: spelling_by_tag
                .get("None")
                .and_then(Value::as_str)
                .map(str::to_owned),
        }),
        _ => None,
    }
}

/// Python's `str.capitalize`: first letter upper, the rest lower.
fn capitalised(word: &str) -> String {
    let mut letters = word.chars();
    match letters.next() {
        Some(first_letter) => first_letter
            .to_uppercase()
            .chain(letters.flat_map(char::to_lowercase))
            .collect(),
        None => String::new(),
    }
}

/// Binary layout (little-endian):
/// `[entry_count: u32][offset_0 .. offset_N: u32][records...]`
/// where each record is:
/// `[word_len: u16][word UTF-8][flags: u8][default_len: u16][default UTF-8][none_len: u16][none UTF-8]`.
fn encode_table(entries: &BTreeMap<String, CompactEntry>, source_label: &str) -> Vec<u8> {
    let entry_count_u32 = u32::try_from(entries.len()).unwrap_or_else(|_| {
        panic!(
            "{source_label} has {} entries, exceeding u32::MAX",
            entries.len()
        )
    });
    let offsets_table_bytes = entries
        .len()
        .checked_mul(OFFSET_ENTRY_BYTES)
        .expect("offset table size fits usize");
    let header_bytes = HEADER_COUNT_BYTES
        .checked_add(offsets_table_bytes)
        .expect("header size fits usize");

    let mut table_bytes = vec![0u8; header_bytes];
    table_bytes[0..HEADER_COUNT_BYTES].copy_from_slice(&entry_count_u32.to_le_bytes());

    for (entry_index, (word, entry)) in entries.iter().enumerate() {
        let record_offset = u32::try_from(table_bytes.len()).unwrap_or_else(|_| {
            panic!("{source_label} binary table exceeds u32::MAX bytes before '{word}'")
        });
        let offset_slot_start = HEADER_COUNT_BYTES + entry_index * OFFSET_ENTRY_BYTES;
        table_bytes[offset_slot_start..offset_slot_start + OFFSET_ENTRY_BYTES]
            .copy_from_slice(&record_offset.to_le_bytes());
        append_record(&mut table_bytes, word, entry, source_label);
    }

    assert!(
        u32::try_from(table_bytes.len()).is_ok(),
        "{source_label} binary table total size {} exceeds u32::MAX bytes",
        table_bytes.len()
    );
    table_bytes
}

fn append_record(table_bytes: &mut Vec<u8>, word: &str, entry: &CompactEntry, source_label: &str) {
    append_len_prefixed(table_bytes, word.as_bytes(), "word", word, source_label);
    table_bytes.push(entry_flags(entry));
    let default_bytes = entry.default_spelling.as_deref().unwrap_or("").as_bytes();
    let none_bytes = entry.none_spelling.as_deref().unwrap_or("").as_bytes();
    append_len_prefixed(table_bytes, default_bytes, "DEFAULT", word, source_label);
    append_len_prefixed(table_bytes, none_bytes, "None", word, source_label);
}

fn append_len_prefixed(
    table_bytes: &mut Vec<u8>,
    field_bytes: &[u8],
    field_label: &str,
    word: &str,
    source_label: &str,
) {
    let field_len = u16::try_from(field_bytes.len()).unwrap_or_else(|_| {
        panic!(
            "{source_label} entry '{word}' field '{field_label}' is {} bytes, exceeding u16::MAX",
            field_bytes.len()
        )
    });
    table_bytes.extend_from_slice(&field_len.to_le_bytes());
    table_bytes.extend_from_slice(field_bytes);
}

fn entry_flags(entry: &CompactEntry) -> u8 {
    let mut flags = 0u8;
    if entry.default_spelling.is_some() {
        flags |= FLAG_HAS_DEFAULT;
    }
    if entry.has_none_tag {
        flags |= FLAG_HAS_NONE_TAG;
    }
    if entry.none_spelling.is_some() {
        flags |= FLAG_HAS_NONE_VALUE;
    }
    flags
}
