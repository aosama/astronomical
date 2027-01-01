use engine_core::speculative_decoding::context_copy::{
    IndexedSuffixProposer, IndexedSuffixProposerConfig, SuffixProposalSource,
};
use engine_core::speculative_decoding::edit_realignment::{
    EditRealigner, MAXIMUM_EDIT_GAP_TOKENS, MAXIMUM_REALIGNED_EFFECTIVE_MATCH_LENGTH,
    MINIMUM_ANCHOR_MATCH_LENGTH, REALIGN_MISSES_BEFORE_QUIET, REALIGN_QUIET_ROUNDS,
};

fn distinct_source_prompt(length: usize) -> Vec<u32> {
    (1_000..1_000 + length as u32).collect()
}

#[test]
fn should_realign_after_single_token_substitution_insertion_and_deletion() {
    let prompt = distinct_source_prompt(80);

    // 1. Single-token substitution: copy prompt[0..16], replace prompt[16] with 9999,
    //    then commit prompt[17..19] (2 post-edit tokens) -> immediately proposes prompt[19..26].
    let mut substitution_proposer = IndexedSuffixProposer::from_prompt(
        &prompt,
        IndexedSuffixProposerConfig::default(),
        None,
        None,
    );
    substitution_proposer.extend_committed(&prompt[0..16]);
    let initial = substitution_proposer
        .propose(7)
        .expect("initial raw copy establishes anchor");
    assert_eq!(initial.source, SuffixProposalSource::RawSuffix);
    assert_eq!(initial.match_length, 16);

    substitution_proposer.extend_committed(&[9_999, prompt[17], prompt[18]]);
    let substitution_proposal = substitution_proposer
        .propose(7)
        .expect("realignment should recover after 2 post-substitution tokens");
    assert_eq!(
        substitution_proposal.source,
        SuffixProposalSource::RealignedSuffix
    );
    assert_eq!(substitution_proposal.tokens, prompt[19..26]);
    assert_eq!(
        substitution_proposal.match_length,
        MINIMUM_ANCHOR_MATCH_LENGTH
    );

    // 2. Multi-token insertion: copy prompt[0..16], insert [9001, 9002, 9003],
    //    then resume with prompt[16..18] -> proposes prompt[18..25].
    let mut insertion_proposer = IndexedSuffixProposer::from_prompt(
        &prompt,
        IndexedSuffixProposerConfig::default(),
        None,
        None,
    );
    insertion_proposer.extend_committed(&prompt[0..16]);
    assert!(insertion_proposer.propose(7).is_some());
    insertion_proposer.extend_committed(&[9_001, 9_002, 9_003, prompt[16], prompt[17]]);
    let insertion_proposal = insertion_proposer
        .propose(7)
        .expect("realignment should recover after insertion");
    assert_eq!(
        insertion_proposal.source,
        SuffixProposalSource::RealignedSuffix
    );
    assert_eq!(insertion_proposal.tokens, prompt[18..25]);

    // 3. Multi-token deletion: copy prompt[0..16], delete prompt[16..22],
    //    then emit prompt[22..24] -> proposes prompt[24..31].
    let mut deletion_proposer = IndexedSuffixProposer::from_prompt(
        &prompt,
        IndexedSuffixProposerConfig::default(),
        None,
        None,
    );
    deletion_proposer.extend_committed(&prompt[0..16]);
    assert!(deletion_proposer.propose(7).is_some());
    deletion_proposer.extend_committed(&[prompt[22], prompt[23]]);
    let deletion_proposal = deletion_proposer
        .propose(7)
        .expect("realignment should recover after deletion");
    assert_eq!(
        deletion_proposal.source,
        SuffixProposalSource::RealignedSuffix
    );
    assert_eq!(deletion_proposal.tokens, prompt[24..31]);
}

#[test]
fn should_realign_via_draft_tail_without_mutating_anchor_and_hand_back_to_raw_after_twelve_tokens()
{
    let prompt = distinct_source_prompt(80);
    let mut proposer = IndexedSuffixProposer::from_prompt(
        &prompt,
        IndexedSuffixProposerConfig::default(),
        None,
        None,
    );
    proposer.extend_committed(&prompt[0..16]);
    assert_eq!(
        proposer.propose(7).expect("anchor established").source,
        SuffixProposalSource::RawSuffix
    );

    // One-token substitution + 1 committed post-edit token: not enough alone,
    // but chaining with a neural draft token [prompt[18]] confirms the 2-token re-sync.
    proposer.extend_committed(&[9_999, prompt[17]]);
    assert!(proposer.propose(7).is_none());
    let chained = proposer
        .propose_after(&[prompt[18]], 5)
        .expect("draft-guided realignment should chain across the edit");
    assert_eq!(chained.source, SuffixProposalSource::RealignedSuffix);
    assert_eq!(chained.tokens, prompt[19..24]);

    // Once 12 consecutive post-edit tokens are committed, ordinary RawSuffix takes back over.
    proposer.extend_committed(&prompt[18..29]);
    let resumed_raw = proposer
        .propose(7)
        .expect("12 post-edit tokens should restore raw verbatim lock");
    assert_eq!(resumed_raw.source, SuffixProposalSource::RawSuffix);
    assert_eq!(resumed_raw.match_length, 12);
    assert_eq!(resumed_raw.tokens, prompt[29..36]);
}

#[test]
fn should_reject_ambiguous_matches_inside_source_window_and_prevent_self_overlap() {
    // Source contains two identical 2-grams [500, 501] inside the search window after index 15.
    let mut prompt = distinct_source_prompt(16);
    prompt.extend_from_slice(&[8_001, 500, 501, 8_002, 8_003, 500, 501, 8_004, 8_005, 8_006]);
    let mut proposer = IndexedSuffixProposer::from_prompt(
        &prompt,
        IndexedSuffixProposerConfig::default(),
        None,
        None,
    );
    proposer.extend_committed(&prompt[0..16]);
    assert!(proposer.propose(4).is_some());

    // After edit token 9999, trailing [500, 501] appears twice in the window -> must refuse.
    proposer.extend_committed(&[9_999, 500, 501]);
    assert!(
        proposer.propose(4).is_none(),
        "ambiguous 2-gram inside source window must not realign"
    );

    // Adding the disambiguating next token 8_004 makes length-3 match unique -> realigns cleanly.
    proposer.extend_committed(&[8_004]);
    let disambiguated = proposer
        .propose(2)
        .expect("unique length-3 match should disambiguate");
    assert_eq!(disambiguated.source, SuffixProposalSource::RealignedSuffix);
    assert_eq!(disambiguated.tokens, vec![8_005, 8_006]);
}

#[test]
fn should_enforce_edit_gap_boundary_and_expire_anchor() {
    let prompt = distinct_source_prompt(100);
    let mut realigner = EditRealigner::new();
    let mut history = prompt.clone();
    history.extend_from_slice(&prompt[0..16]);
    let anchor_target_end = history.len() - 1;
    realigner.record_anchor(15, anchor_target_end, 16);

    // Insert 16 unmatched edit tokens, then 1st post-edit token (still waiting for
    // 2nd confirmation), then 2nd post-edit token => unmatched span == 16 (boundary).
    history.extend(90_000..90_000 + MAXIMUM_EDIT_GAP_TOKENS as u32);
    history.push(prompt[16]);
    assert!(realigner.propose(&history, &[], 5, 64).is_none());
    assert!(
        realigner.anchor().is_some(),
        "anchor must survive 1st post-edit confirmation token at exact 16-token edit boundary"
    );
    history.push(prompt[17]);
    let at_boundary = realigner
        .propose(&history, &[], 5, 64)
        .expect("exact MAXIMUM_EDIT_GAP_TOKENS unmatched span should still realign");
    assert_eq!(at_boundary.continuation_tokens, prompt[18..23]);
    assert!(at_boundary.effective_match_length <= MAXIMUM_REALIGNED_EFFECTIVE_MATCH_LENGTH);

    // Separate anchor with 17 unmatched edit tokens exceeds MAXIMUM_EDIT_GAP_TOKENS and expires.
    let mut exceeded_realigner = EditRealigner::new();
    let mut exceeded_history = prompt.clone();
    exceeded_history.extend_from_slice(&prompt[0..16]);
    exceeded_realigner.record_anchor(15, exceeded_history.len() - 1, 16);
    exceeded_history.extend(90_000..90_000 + (MAXIMUM_EDIT_GAP_TOKENS as u32 + 1));
    exceeded_history.extend_from_slice(&prompt[16..18]);
    assert!(
        exceeded_realigner
            .propose(&exceeded_history, &[], 5, 64)
            .is_none()
    );
    assert!(exceeded_realigner.anchor().is_none());
}

#[test]
fn should_sustain_realigned_ramp_across_multi_round_long_insertion_until_raw_lock_returns() {
    let prompt = distinct_source_prompt(100);
    let mut proposer = IndexedSuffixProposer::from_prompt(
        &prompt,
        IndexedSuffixProposerConfig::default(),
        None,
        None,
    );
    proposer.extend_committed(&prompt[0..16]);
    assert_eq!(
        proposer.propose(7).expect("anchor established").source,
        SuffixProposalSource::RawSuffix
    );

    // 12-token insertion + 2 post-edit confirmation tokens -> Round 1 realigns.
    let mut inserted_then_resumed: Vec<u32> = (95_000..95_012).collect();
    inserted_then_resumed.extend_from_slice(&prompt[16..18]);
    proposer.extend_committed(&inserted_then_resumed);
    let round_one = proposer
        .propose(7)
        .expect("round 1 after 12-token insertion should realign");
    assert_eq!(round_one.source, SuffixProposalSource::RealignedSuffix);
    assert_eq!(round_one.tokens, prompt[18..25]);

    // Round 1 commits all 7 accepted tokens (9 consecutive matched tokens total; edit_gap = 21,
    // unmatched span = 12 <= 16) -> Round 2 must remain realigned rather than expiring early.
    proposer.extend_committed(&prompt[18..25]);
    let round_two = proposer
        .propose(7)
        .expect("round 2 mid-ramp after 12-token insertion must still realign");
    assert_eq!(round_two.source, SuffixProposalSource::RealignedSuffix);
    assert_eq!(round_two.tokens, prompt[25..32]);
    assert!(round_two.match_length <= MAXIMUM_REALIGNED_EFFECTIVE_MATCH_LENGTH);

    // Committing 3 more tokens reaches 12 raw matches -> ordinary RawSuffix takes back over.
    proposer.extend_committed(&prompt[25..28]);
    let resumed_raw = proposer
        .propose(7)
        .expect("12 matched tokens should restore raw verbatim lock");
    assert_eq!(resumed_raw.source, SuffixProposalSource::RawSuffix);
    assert_eq!(resumed_raw.match_length, MINIMUM_ANCHOR_MATCH_LENGTH);
    assert_eq!(resumed_raw.tokens, prompt[28..35]);
}

#[test]
fn should_preserve_short_raw_suffix_match_when_no_realignment_anchor_exists() {
    let prompt = distinct_source_prompt(60);
    let mut proposer = IndexedSuffixProposer::from_prompt(
        &prompt,
        IndexedSuffixProposerConfig::default(),
        None,
        None,
    );
    // Commit a 6-token verbatim match (< MINIMUM_ANCHOR_MATCH_LENGTH) with no prior anchor.
    proposer.extend_committed(&prompt[10..16]);
    let short_raw = proposer
        .propose(5)
        .expect("short raw suffix match must not be dropped when realigner returns None");
    assert_eq!(short_raw.source, SuffixProposalSource::RawSuffix);
    assert_eq!(short_raw.match_length, 6);
    assert_eq!(short_raw.tokens, prompt[16..21]);
}

#[test]
fn should_pause_realignment_independently_after_two_misses_and_resume_after_quiet() {
    let prompt = distinct_source_prompt(100);
    let mut proposer = IndexedSuffixProposer::from_prompt(
        &prompt,
        IndexedSuffixProposerConfig::default(),
        None,
        None,
    );
    proposer.extend_committed(&prompt[0..16]);
    assert!(proposer.propose(5).is_some());
    proposer.extend_committed(&[9_999, prompt[17], prompt[18]]);
    for _ in 0..REALIGN_MISSES_BEFORE_QUIET {
        let proposal = proposer.propose(5).expect("realigned proposal active");
        assert_eq!(proposal.source, SuffixProposalSource::RealignedSuffix);
        proposer.observe_outcome(SuffixProposalSource::RealignedSuffix, 5, 0);
    }
    // Realignment is paused for REALIGN_QUIET_ROUNDS, while RawSuffix stays unpaused.
    for _ in 0..REALIGN_QUIET_ROUNDS {
        assert!(proposer.propose(5).is_none());
    }
    proposer.extend_committed(&prompt[40..52]);
    let raw_after_realign_pause = proposer
        .propose(5)
        .expect("raw suffix must not be silenced by realignment misses");
    assert_eq!(
        raw_after_realign_pause.source,
        SuffixProposalSource::RawSuffix
    );
    assert_eq!(raw_after_realign_pause.tokens, prompt[52..57]);

    // After quiet rounds elapsed and a fresh anchor was set, a new edit realigns cleanly.
    proposer.extend_committed(&[9_998, prompt[53], prompt[54]]);
    let realigned_after_quiet = proposer
        .propose(5)
        .expect("realignment should resume after quiet rounds elapse");
    assert_eq!(
        realigned_after_quiet.source,
        SuffixProposalSource::RealignedSuffix
    );
    assert_eq!(realigned_after_quiet.tokens, prompt[55..60]);
}

#[test]
fn should_ignore_short_anchors_empty_inputs_and_zero_token_limits() {
    let mut realigner = EditRealigner::new();
    realigner.record_anchor(10, 50, MINIMUM_ANCHOR_MATCH_LENGTH - 1);
    assert!(realigner.anchor().is_none());
    realigner.record_anchor(50, 50, 20);
    assert!(realigner.anchor().is_none());
    assert!(realigner.propose(&[], &[], 5, 64).is_none());

    let prompt = distinct_source_prompt(40);
    let mut history = prompt.clone();
    history.extend_from_slice(&prompt[0..16]);
    realigner.record_anchor(15, history.len() - 1, 16);
    history.extend_from_slice(&[9_999, prompt[17], prompt[18]]);
    assert!(realigner.propose(&history, &[], 0, 64).is_none());
}
