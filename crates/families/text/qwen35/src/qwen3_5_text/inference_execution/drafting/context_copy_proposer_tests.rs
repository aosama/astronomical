use super::{ContextCopyProposer, MAXIMUM_WIDE_COPY_TOKENS};

#[test]
fn should_propose_narrow_then_wide_copy_on_verbatim_repetition() {
    let prompt: Vec<u32> = (100..220).collect();
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, true, None);
    // Repeat the first 12 tokens of the prompt: meets standalone threshold.
    proposer.extend_committed(&prompt[0..12]);
    let narrow_proposal = proposer.propose(MAXIMUM_WIDE_COPY_TOKENS);
    assert_eq!(narrow_proposal, prompt[12..19]);

    // Repeat a full 64-token prefix and observe a full accept -> widens to 15 tokens.
    proposer.observe_round(7, 7);
    proposer.extend_committed(&prompt[12..64]);
    let wide_proposal = proposer.propose(MAXIMUM_WIDE_COPY_TOKENS);
    assert_eq!(wide_proposal, prompt[64..79]);
}

#[test]
fn should_not_propose_standalone_when_match_is_below_threshold() {
    let prompt: Vec<u32> = (10..60).collect();
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, true, None);
    proposer.extend_committed(&prompt[0..11]);
    assert!(proposer.propose(15).is_empty());
}

#[test]
fn should_chain_after_mtp_draft_tail_on_ten_token_match() {
    let prompt: Vec<u32> = (100..140).collect();
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, true, None);
    proposer.extend_committed(&prompt[0..8]);
    let extension = proposer
        .propose_after_draft(&prompt[8..10], 5)
        .expect("10-token match through MTP draft tail should chain");
    assert_eq!(extension.tokens, prompt[10..15]);
}

#[test]
fn should_pause_for_quiet_rounds_after_four_zero_accept_misses() {
    let prompt: Vec<u32> = (100..180).collect();
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, false, None);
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
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, false, None);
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
    let mut empty_proposer = ContextCopyProposer::from_prompt(&[], true, None);
    assert!(empty_proposer.propose(7).is_empty());
    empty_proposer.extend_committed(&[1, 2]);
    assert!(empty_proposer.propose(7).is_empty());

    let prompt: Vec<u32> = (100..160).collect();
    let mut proposer = ContextCopyProposer::from_prompt(&prompt, true, None);
    proposer.extend_committed(&prompt[0..14]);
    assert!(proposer.propose(0).is_empty());
    assert!(proposer.propose(1).is_empty());
    proposer.observe_round(0, 0);
    assert_eq!(proposer.propose(2), prompt[14..16]);
}
