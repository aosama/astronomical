use super::{
    FLAG_HAS_DEFAULT, FLAG_HAS_NONE_TAG, FLAG_HAS_NONE_VALUE, Lexicon, LexiconTable, WordContext,
    record_spelling,
};

fn spoken(word: &str) -> Option<String> {
    Lexicon::american().word_phonemes(word, WordContext::default())
}

fn append_test_field(table_bytes: &mut Vec<u8>, field_bytes: &[u8]) {
    let field_len = u16::try_from(field_bytes.len()).expect("field fits u16");
    table_bytes.extend_from_slice(&field_len.to_le_bytes());
    table_bytes.extend_from_slice(field_bytes);
}

fn encode_synthetic_table(entries: &[(&str, u8, &str, &str)]) -> Vec<u8> {
    let entry_count = u32::try_from(entries.len()).expect("test entry count fits u32");
    let header_len = 4 + entries.len() * 4;
    let mut table_bytes = vec![0u8; header_len];
    table_bytes[0..4].copy_from_slice(&entry_count.to_le_bytes());
    for (entry_index, &(word, flags, default_spelling, none_spelling)) in entries.iter().enumerate()
    {
        let record_offset = u32::try_from(table_bytes.len()).expect("test table fits u32");
        let slot_start = 4 + entry_index * 4;
        table_bytes[slot_start..slot_start + 4].copy_from_slice(&record_offset.to_le_bytes());
        append_test_field(&mut table_bytes, word.as_bytes());
        table_bytes.push(flags);
        append_test_field(&mut table_bytes, default_spelling.as_bytes());
        append_test_field(&mut table_bytes, none_spelling.as_bytes());
    }
    table_bytes
}

#[test]
fn should_spell_known_words_from_the_gold_lexicon() {
    assert_eq!(spoken("hello").as_deref(), Some("həlˈO"));
    assert_eq!(spoken("world").as_deref(), Some("wˈɜɹld"));
}

#[test]
fn should_read_a_capitalised_word_like_its_lowercase_entry() {
    assert_eq!(spoken("Hello"), spoken("hello"));
}

#[test]
fn should_take_the_default_reading_of_a_word_with_several() {
    assert_eq!(spoken("read").as_deref(), Some("ɹˈid"));
}

#[test]
fn should_spell_an_unknown_acronym_letter_by_letter_with_final_stress() {
    let spelled = spoken("XQZ").expect("letters are always known");
    assert_eq!(
        spelled.matches('ˈ').count(),
        1,
        "one primary stress on {spelled}"
    );
    let last_letter = Lexicon::american()
        .gold_default("Z")
        .expect("letters are in the gold lexicon");
    assert!(
        spelled.ends_with(&last_letter),
        "{spelled} should end with {last_letter}"
    );
}

// Negative: no letters, nothing to spell.
#[test]
fn should_know_nothing_about_a_word_without_letters() {
    assert_eq!(Lexicon::american().spelled_letters("123"), None);
}

#[test]
fn should_read_symbols_as_words() {
    assert_eq!(
        Lexicon::american().symbol_phonemes("%"),
        Lexicon::american().lookup("percent", None, None)
    );
    assert_eq!(Lexicon::american().symbol_phonemes("#"), None);
}

#[test]
fn should_treat_a_single_ascii_letter_as_known() {
    assert!(Lexicon::american().is_known("q"));
    assert!(!Lexicon::american().is_known("naïve-ish"));
}

#[test]
fn should_use_none_pause_tag_in_gold_lexicon_before_a_pause() {
    let lexicon = Lexicon::american();
    let before_pause = WordContext {
        next_starts_with_vowel: None,
    };
    let before_vowel = WordContext {
        next_starts_with_vowel: Some(true),
    };
    let before_consonant = WordContext {
        next_starts_with_vowel: Some(false),
    };

    assert_eq!(
        lexicon.lookup("be", None, Some(before_pause)).as_deref(),
        Some("bˈi")
    );
    assert_eq!(
        lexicon.lookup("be", None, Some(before_vowel)).as_deref(),
        Some("bi")
    );
    assert_eq!(
        lexicon
            .lookup("be", None, Some(before_consonant))
            .as_deref(),
        Some("bi")
    );
    assert_eq!(lexicon.lookup("be", None, None).as_deref(), Some("bi"));
}

#[test]
fn should_distinguish_null_none_tag_from_missing_none_tag() {
    let table_bytes = encode_synthetic_table(&[
        ("default_only", FLAG_HAS_DEFAULT, "dɛf", ""),
        ("none_null", FLAG_HAS_DEFAULT | FLAG_HAS_NONE_TAG, "nʌl", ""),
        (
            "none_value",
            FLAG_HAS_DEFAULT | FLAG_HAS_NONE_TAG | FLAG_HAS_NONE_VALUE,
            "dɛf",
            "pɔz",
        ),
    ]);
    let table = LexiconTable::new(&table_bytes);
    let pause_context = Some(WordContext {
        next_starts_with_vowel: None,
    });
    let speech_context = Some(WordContext {
        next_starts_with_vowel: Some(true),
    });

    let default_only = table.get("default_only").expect("default_only present");
    assert_eq!(
        record_spelling(default_only, pause_context).as_deref(),
        Some("dɛf")
    );
    assert_eq!(
        record_spelling(default_only, speech_context).as_deref(),
        Some("dɛf")
    );

    let none_null = table.get("none_null").expect("none_null present");
    assert_eq!(record_spelling(none_null, pause_context), None);
    assert_eq!(
        record_spelling(none_null, speech_context).as_deref(),
        Some("nʌl")
    );
    assert_eq!(record_spelling(none_null, None).as_deref(), Some("nʌl"));

    let none_value = table.get("none_value").expect("none_value present");
    assert_eq!(
        record_spelling(none_value, pause_context).as_deref(),
        Some("pɔz")
    );
    assert_eq!(
        record_spelling(none_value, speech_context).as_deref(),
        Some("dɛf")
    );
    assert_eq!(record_spelling(none_value, None).as_deref(), Some("dɛf"));
}

#[test]
fn should_expand_case_variants_without_overwriting_explicit_entries() {
    let lexicon = Lexicon::american();
    // Lowercase-only entry expands to Capitalised.
    assert!(lexicon.has_entry("hello"));
    assert!(lexicon.has_entry("Hello"));
    assert_eq!(lexicon.gold_default("Hello"), lexicon.gold_default("hello"));

    // Capitalised-only entry expands to lowercase.
    assert!(lexicon.has_entry("Aachen"));
    assert!(lexicon.has_entry("aachen"));
    assert_eq!(
        lexicon.gold_default("aachen"),
        lexicon.gold_default("Aachen")
    );

    // Explicit lower and Capitalised entries must preserve distinct readings.
    assert_eq!(lexicon.gold_default("august").as_deref(), Some("ɔɡˈʌst"));
    assert_eq!(lexicon.gold_default("August").as_deref(), Some("ˈɔɡəst"));
    assert_eq!(lexicon.gold_default("celt").as_deref(), Some("sˈɛlt"));
    assert_eq!(lexicon.gold_default("Celt").as_deref(), Some("kˈɛlt"));
}

#[test]
fn should_handle_is_known_boundary_and_negative_cases() {
    let lexicon = Lexicon::american();
    assert!(!lexicon.is_known(""));
    assert!(!lexicon.is_known("12345"));
    assert!(!lexicon.is_known("#"));
    assert!(lexicon.is_known("a"));
    assert!(lexicon.is_known("Z"));
    assert!(lexicon.is_known("HELLO"));
    assert!(lexicon.is_known("XQZ"));
    assert!(lexicon.is_known("%"));
}

#[test]
fn should_return_none_for_empty_and_corrupt_lexicon_tables() {
    let empty_table = LexiconTable::new(&[]);
    assert!(!empty_table.contains("hello"));
    assert_eq!(empty_table.get("hello"), None);

    let zero_entry_bytes = 0u32.to_le_bytes();
    let zero_entries = LexiconTable::new(&zero_entry_bytes);
    assert!(!zero_entries.contains("hello"));
    assert_eq!(zero_entries.get("hello"), None);

    let truncated_header = LexiconTable::new(&[1, 0]);
    assert_eq!(truncated_header.get("hello"), None);

    let overflowing_count_bytes = u32::MAX.to_le_bytes();
    let overflowing_count = LexiconTable::new(&overflowing_count_bytes);
    assert_eq!(overflowing_count.get("hello"), None);

    // Offset points back inside the header (offset 0 < offsets_end 8).
    let mut header_aliasing = Vec::new();
    header_aliasing.extend_from_slice(&1u32.to_le_bytes());
    header_aliasing.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(LexiconTable::new(&header_aliasing).get("a"), None);

    // Offset points past EOF.
    let mut past_eof = Vec::new();
    past_eof.extend_from_slice(&1u32.to_le_bytes());
    past_eof.extend_from_slice(&999u32.to_le_bytes());
    assert_eq!(LexiconTable::new(&past_eof).get("a"), None);

    // Truncated record payload after valid word header.
    let mut truncated_record = encode_synthetic_table(&[("alpha", FLAG_HAS_DEFAULT, "abc", "")]);
    truncated_record.truncate(truncated_record.len() - 2);
    assert_eq!(LexiconTable::new(&truncated_record).get("alpha"), None);

    // Invalid UTF-8 in default field must fail cleanly instead of panicking.
    let mut invalid_utf8 = encode_synthetic_table(&[("beta", FLAG_HAS_DEFAULT, "xy", "")]);
    let last_byte_index = invalid_utf8.len() - 3;
    invalid_utf8[last_byte_index] = 0xFF;
    assert_eq!(LexiconTable::new(&invalid_utf8).get("beta"), None);
}
