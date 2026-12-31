use super::{ContextCopyProposer, MAXIMUM_WIDE_COPY_TOKENS};

#[test]
fn should_propose_narrow_then_wide_copy_on_verbatim_repetition() {
    let prompt: Vec<u32> = (100..220).collect();
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, true, None, None);
    // Repeat the first 12 tokens of the prompt: meets standalone threshold.
    proposer.extend_committed(&prompt[0..12]);
    let narrow_proposal = proposer.propose(MAXIMUM_WIDE_COPY_TOKENS);
    assert_eq!(narrow_proposal, prompt[12..19]);

    // Repeat a 16-token prefix and observe a full accept -> widens to 15 tokens.
    proposer.observe_round(7, 7);
    proposer.extend_committed(&prompt[12..16]);
    let wide_proposal = proposer.propose(MAXIMUM_WIDE_COPY_TOKENS);
    assert_eq!(wide_proposal, prompt[16..31]);
}

#[test]
fn should_not_propose_standalone_when_match_is_below_threshold() {
    let prompt: Vec<u32> = (10..60).collect();
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, true, None, None);
    proposer.extend_committed(&prompt[0..11]);
    assert!(proposer.propose(15).is_empty());
}

#[test]
fn should_chain_after_mtp_draft_tail_on_ten_token_match() {
    let prompt: Vec<u32> = (100..140).collect();
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, true, None, None);
    proposer.extend_committed(&prompt[0..8]);
    let extension = proposer
        .propose_after_draft(&prompt[8..10], 5)
        .expect("10-token match through MTP draft tail should chain");
    assert_eq!(extension.tokens, prompt[10..15]);
}

#[test]
fn should_pause_for_quiet_rounds_after_four_zero_accept_misses() {
    let prompt: Vec<u32> = (100..180).collect();
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, false, None, None);
    proposer.extend_committed(&prompt[0..16]);
    assert_eq!(proposer.propose(15).len(), 7);

    for _ in 0..4 {
        proposer.observe_round(0, 7);
    }
    // 8 quiet rounds return empty proposals even though the tail matches.
    for _ in 0..8 {
        assert!(proposer.propose(15).is_empty());
    }
    // 9th round resumes proposing.
    assert_eq!(proposer.propose(15), prompt[16..23]);
}

#[test]
fn should_prefer_most_recent_occurrence_on_tie_and_require_four_tokens_for_dflash_skip() {
    let mut prompt: Vec<u32> = (1..20).collect();
    // Second copy of tokens 1..13 followed by different continuation 900..910.
    prompt.extend(1..13);
    prompt.extend(900..910);
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, false, None, None);
    proposer.extend_committed(&(1..13).collect::<Vec<_>>());
    assert_eq!(proposer.propose(7), (900..907).collect::<Vec<_>>());
    assert!(proposer.propose_for_dflash_skip(3).is_empty());
    assert_eq!(
        proposer.propose_for_dflash_skip(7),
        (900..907).collect::<Vec<_>>()
    );
}

#[test]
fn should_handle_empty_short_prompts_small_limits_and_zero_draft_observation() {
    let mut empty_proposer = ContextCopyProposer::from_prompt(&[], true, None, None);
    assert!(empty_proposer.propose(7).is_empty());
    empty_proposer.extend_committed(&[1, 2]);
    assert!(empty_proposer.propose(7).is_empty());

    let prompt: Vec<u32> = (100..160).collect();
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, true, None, None);
    proposer.extend_committed(&prompt[0..14]);
    assert!(proposer.propose(0).is_empty());
    assert!(proposer.propose(1).is_empty());
    proposer.observe_round(0, 0);
    assert_eq!(proposer.propose(2), prompt[14..16]);
}

#[test]
fn should_recover_standalone_and_dflash_skip_copies_after_short_edit_while_staying_narrow() {
    let prompt: Vec<u32> = (500..640).collect();
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, true, None, None);
    // Establish a 64-token full verbatim streak so wide windowing is armed.
    proposer.extend_committed(&prompt[0..64]);
    assert_eq!(proposer.propose(MAXIMUM_WIDE_COPY_TOKENS), prompt[64..71]);
    proposer.observe_round(7, 7);

    // Perform a 1-token substitution at prompt[64] -> 9_999 followed by 2 resumed tokens.
    proposer.extend_committed(&[9_999, prompt[65], prompt[66]]);
    // Realignment recovers immediately for both standalone and DFlash skip,
    // staying conservatively at NARROW_COPY_TOKENS (7) rather than 15.
    let recovered = proposer.propose(MAXIMUM_WIDE_COPY_TOKENS);
    assert_eq!(recovered, prompt[67..74]);
    let dflash_skip = proposer.propose_for_dflash_skip(MAXIMUM_WIDE_COPY_TOKENS);
    assert_eq!(dflash_skip, prompt[67..74]);
}

#[test]
fn should_realign_chained_mtp_extension_after_one_post_edit_token_plus_draft() {
    let prompt: Vec<u32> = (500..600).collect();
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, true, None, None);
    proposer.extend_committed(&prompt[0..20]);
    assert_eq!(proposer.propose(7), prompt[20..27]);

    // Substitute prompt[20] -> 9_999 and commit only one post-edit token prompt[21].
    proposer.extend_committed(&[9_999, prompt[21]]);
    assert!(proposer.propose(7).is_empty());
    // MTP draft supplies prompt[22], forming the 2-token post-edit confirmation.
    let extension = proposer
        .propose_after_draft(&[prompt[22]], 4)
        .expect("draft-guided realignment should extend past the edit");
    assert_eq!(extension.tokens, prompt[23..27]);
}

#[test]
fn should_bound_remaining_draft_budget_by_output_and_thinking_limits() {
    assert_eq!(ContextCopyProposer::remaining_draft_budget(10, 4, None), 5);
    assert_eq!(
        ContextCopyProposer::remaining_draft_budget(10, 4, Some(2)),
        2
    );
    assert_eq!(
        ContextCopyProposer::remaining_draft_budget(5, 10, Some(3)),
        0
    );
}
