use super::{MtpHeadKind, resolved_mtp_draft_token_count};

#[test]
fn should_draft_nothing_without_a_hosted_head_whatever_is_configured() {
    assert_eq!(resolved_mtp_draft_token_count(Some(3), None), 0);
    assert_eq!(resolved_mtp_draft_token_count(None, None), 0);
}

#[test]
fn should_draft_one_token_a_round_on_flash_next_when_left_open() {
    assert_eq!(
        resolved_mtp_draft_token_count(None, Some(MtpHeadKind::FlashNext)),
        1
    );
}

#[test]
fn should_draft_nothing_on_a_dense_pack_when_left_open() {
    assert_eq!(
        resolved_mtp_draft_token_count(None, Some(MtpHeadKind::DenseQwen3_5)),
        0
    );
}

#[test]
fn should_draft_two_tokens_a_round_on_a_mixture_of_experts_head_when_left_open() {
    assert_eq!(
        resolved_mtp_draft_token_count(None, Some(MtpHeadKind::Qwen35Moe)),
        2
    );
}

#[test]
fn should_draft_the_configured_count_on_a_mixture_of_experts_head() {
    assert_eq!(
        resolved_mtp_draft_token_count(Some(2), Some(MtpHeadKind::Qwen35Moe)),
        2
    );
    assert_eq!(
        resolved_mtp_draft_token_count(Some(0), Some(MtpHeadKind::Qwen35Moe)),
        0
    );
}

#[test]
fn should_draft_the_configured_count_on_either_kind() {
    assert_eq!(
        resolved_mtp_draft_token_count(Some(3), Some(MtpHeadKind::DenseQwen3_5)),
        3
    );
    assert_eq!(
        resolved_mtp_draft_token_count(Some(0), Some(MtpHeadKind::FlashNext)),
        0
    );
}

#[test]
fn should_draft_two_resident_and_one_streamed_on_qwen4_moe_when_left_open() {
    assert_eq!(
        resolved_mtp_draft_token_count(
            None,
            Some(MtpHeadKind::Qwen4Moe {
                experts_fit_resident: true,
            })
        ),
        2
    );
    assert_eq!(
        resolved_mtp_draft_token_count(
            None,
            Some(MtpHeadKind::Qwen4Moe {
                experts_fit_resident: false,
            })
        ),
        1
    );
}

#[test]
fn should_honor_explicit_draft_count_override_on_qwen4_moe() {
    assert_eq!(
        resolved_mtp_draft_token_count(
            Some(0),
            Some(MtpHeadKind::Qwen4Moe {
                experts_fit_resident: true,
            })
        ),
        0
    );
    assert_eq!(
        resolved_mtp_draft_token_count(
            Some(3),
            Some(MtpHeadKind::Qwen4Moe {
                experts_fit_resident: false,
            })
        ),
        3
    );
}
