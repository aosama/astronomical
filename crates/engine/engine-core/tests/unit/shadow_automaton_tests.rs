use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use engine_core::speculative_decoding::context_copy::{
    IndexedSuffixProposer, IndexedSuffixProposerConfig, SuffixProposalSource,
};
use engine_core::speculative_decoding::shadow_automaton::{
    ShadowKind, ShadowTokenCodec, SuffixAutomaton, prefix_lines_for_diff, shadow_json_escape,
};

/// Toy deterministic word/punctuation codec that shifts token IDs when quotes or
/// diff prefixes are glued onto words — mirroring real BPE boundary shifts.
struct BpeShiftTestCodec {
    pieces: Vec<String>,
    piece_to_id: HashMap<String, u32>,
    decode_calls: AtomicUsize,
}

impl BpeShiftTestCodec {
    fn new(extra_merged_pieces: &[&str]) -> Self {
        let mut pieces = Vec::new();
        let mut piece_to_id = HashMap::new();
        for byte in 0u8..=127 {
            let piece = (byte as char).to_string();
            let id = pieces.len() as u32;
            piece_to_id.insert(piece.clone(), id);
            pieces.push(piece);
        }
        for &merged in extra_merged_pieces {
            if !piece_to_id.contains_key(merged) {
                let id = pieces.len() as u32;
                piece_to_id.insert(merged.to_string(), id);
                pieces.push(merged.to_string());
            }
        }
        Self {
            pieces,
            piece_to_id,
            decode_calls: AtomicUsize::new(0),
        }
    }

    fn encode_greedy(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let bytes = text.as_bytes();
        let mut position = 0usize;
        while position < bytes.len() {
            let mut best_len = 1usize;
            let mut best_id = u32::from(bytes[position]);
            for (piece, &id) in &self.piece_to_id {
                let piece_len = piece.len();
                if piece_len > best_len
                    && position + piece_len <= bytes.len()
                    && &text[position..position + piece_len] == piece
                {
                    best_len = piece_len;
                    best_id = id;
                }
            }
            ids.push(best_id);
            position += best_len;
        }
        ids
    }
}

impl ShadowTokenCodec for BpeShiftTestCodec {
    fn token_piece_bytes(&self, token_id: u32) -> Option<Cow<'_, [u8]>> {
        self.pieces
            .get(token_id as usize)
            .map(|piece| Cow::Borrowed(piece.as_bytes()))
    }

    fn decode_tokens(&self, token_ids: &[u32]) -> Option<String> {
        self.decode_calls.fetch_add(1, Ordering::Relaxed);
        let mut decoded = String::new();
        for &token_id in token_ids {
            decoded.push_str(self.pieces.get(token_id as usize)?);
        }
        Some(decoded)
    }

    fn encode_text(&self, text: &str) -> Option<Vec<u32>> {
        Some(self.encode_greedy(text))
    }
}

#[test]
fn should_escape_json_control_characters_and_preserve_utf8() {
    let raw = "say \"hi\"\\\n\t\x07π";
    assert_eq!(shadow_json_escape(raw), "say \\\"hi\\\"\\\\\\n\\t\\u0007π");
}

#[test]
fn should_prefix_lines_for_unified_diff_and_handle_empty_text() {
    assert_eq!(prefix_lines_for_diff("", '+'), "");
    assert_eq!(prefix_lines_for_diff("a\nb\n", '+'), "\n+a\n+b\n");
    assert_eq!(prefix_lines_for_diff("a\nb", '-'), "\n-a\n-b");
}

#[test]
fn should_match_rightmost_continuation_in_suffix_automaton_without_crossing_sentinel() {
    let tokens = vec![1, 2, 3, 10, u32::MAX, 1, 2, 3, 20, 21];
    let sam = SuffixAutomaton::build(tokens);
    let (match_len, cont_pos) = sam
        .match_suffix(&[99, 1, 2, 3], 3, 16)
        .expect("should match rightmost occurrence");
    assert_eq!(match_len, 3);
    assert_eq!(sam.emit_continuation(cont_pos, 4), vec![20, 21]);
}

#[test]
fn should_stay_lazy_on_plain_prose_and_latex_macros() {
    let codec = Arc::new(BpeShiftTestCodec::new(&[]));
    let prompt_tokens = codec.encode_greedy("fn alpha() {\n    let x = \"ok\";\n}\n");
    let mut proposer = IndexedSuffixProposer::from_prompt(
        &prompt_tokens,
        IndexedSuffixProposerConfig::default(),
        Some(codec.clone()),
        None,
    );
    // LaTeX macros (\nabla, \neq) must NOT trigger JSON shadow building.
    let reply_tokens = codec.encode_greedy("Compute \\nabla f \\neq 0 for plain math.");
    proposer.extend_committed(&reply_tokens);
    let _ = proposer.propose(4);
    assert_eq!(codec.decode_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn should_recover_bpe_shifted_json_escaped_code_copy_on_cue() {
    // Merged pieces ensure raw `"ok"\n` tokenizes differently from escaped `\"ok\"\n`!
    let codec = Arc::new(BpeShiftTestCodec::new(&[
        "let ",
        "value",
        "\"ok\"",
        "\\\"ok\\\"",
        "\\n",
        "return ",
    ]));
    let prompt_text = "let value = \"ok\"\nreturn value\n";
    let prompt_tokens = codec.encode_greedy(prompt_text);
    let mut proposer = IndexedSuffixProposer::from_prompt(
        &prompt_tokens,
        IndexedSuffixProposerConfig {
            minimum_match_length: 3,
            ..IndexedSuffixProposerConfig::default()
        },
        Some(codec.clone()),
        None,
    );

    let reply_prefix = "{\"code\":\"let value = \\\"ok\\\"\\n";
    proposer.extend_committed(&codec.encode_greedy(reply_prefix));
    let proposal = proposer
        .propose(4)
        .expect("JSON shadow automaton should recover escaped continuation");
    assert_eq!(proposal.source, SuffixProposalSource::JsonShadow);
    let expected = codec.encode_greedy("return value\\n");
    assert_eq!(proposal.tokens, expected[..proposal.tokens.len()]);
    assert!(codec.decode_calls.load(Ordering::Relaxed) >= 1);
}

#[test]
fn should_recover_bpe_shifted_unified_diff_copy_and_silence_after_repeated_misses() {
    let codec = Arc::new(BpeShiftTestCodec::new(&[
        "fn ", "+fn ", "-fn ", "compute", "() {", "\n+", "return ",
    ]));
    let prompt_text = "fn compute() {\nreturn 42;\n}\n";
    let prompt_tokens = codec.encode_greedy(prompt_text);
    let mut proposer = IndexedSuffixProposer::from_prompt(
        &prompt_tokens,
        IndexedSuffixProposerConfig {
            minimum_match_length: 3,
            ..IndexedSuffixProposerConfig::default()
        },
        Some(codec.clone()),
        None,
    );

    let diff_prefix = "@@ -1,3 +1,3 @@\n+fn compute() {";
    proposer.extend_committed(&codec.encode_greedy(diff_prefix));
    let proposal = proposer
        .propose(4)
        .expect("diff shadow automaton should recover + line continuation");
    assert_eq!(proposal.source, SuffixProposalSource::DiffShadow);
    assert!(!proposal.tokens.is_empty());

    // After 8 consecutive zero-accept rounds, diff shadow silences itself.
    for _ in 0..8 {
        proposer.observe_outcome(SuffixProposalSource::DiffShadow, 4, 0);
    }
    let silenced = proposer.propose(4);
    assert_ne!(
        silenced.map(|proposal| proposal.source),
        Some(SuffixProposalSource::DiffShadow)
    );
    let _ = ShadowKind::UnifiedDiff;
}

#[test]
fn should_probe_speculative_json_cue_in_propose_after_without_mutating_committed_state() {
    let codec = Arc::new(BpeShiftTestCodec::new(&[
        "let ",
        "value",
        "\"ok\"",
        "\\\"ok\\\"",
        "\\n",
        "return ",
    ]));
    let prompt_tokens = codec.encode_greedy("let value = \"ok\"\nreturn value\n");
    let mut proposer = IndexedSuffixProposer::from_prompt(
        &prompt_tokens,
        IndexedSuffixProposerConfig {
            minimum_match_length: 3,
            ..IndexedSuffixProposerConfig::default()
        },
        Some(codec.clone()),
        None,
    );
    // Committed reply has no JSON cue yet.
    proposer.extend_committed(&codec.encode_greedy("{\"code\":\"let value = "));
    let speculative_tail = codec.encode_greedy("\\\"ok\\\"\\n");
    let chained = proposer
        .propose_after(&speculative_tail, 3)
        .expect("speculative tail cue should trigger JSON shadow match");
    assert_eq!(chained.source, SuffixProposalSource::JsonShadow);
    // Subsequent plain propose() must not trigger JsonShadow because the
    // speculative cue was never committed.
    assert_ne!(
        proposer.propose(3).map(|proposal| proposal.source),
        Some(SuffixProposalSource::JsonShadow)
    );
}
