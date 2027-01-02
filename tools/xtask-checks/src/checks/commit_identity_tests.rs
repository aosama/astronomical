use crate::commit_identity::{
    email_in_angle_brackets, identity_emails_in_raw_commit, is_publishable_identity_email,
    rev_list_arguments_for_pre_push_line, unpublishable_identity_emails,
};

const PUSHED_OBJECT_ID: &str = "1111111111111111111111111111111111111111";
const REMOTE_OBJECT_ID: &str = "2222222222222222222222222222222222222222";
const ABSENT_OBJECT_ID: &str = "0000000000000000000000000000000000000000";

fn raw_commit(author_email: &str, committer_email: &str, message_text: &str) -> String {
    format!(
        "tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n\
         author Example Person <{author_email}> 1700000000 +0000\n\
         committer Example Person <{committer_email}> 1700000000 +0000\n\
         \n\
         {message_text}\n"
    )
}

#[test]
fn should_accept_publishable_noreply_reserved_and_declared_identity_emails() {
    for publishable_email in [
        "583231+octocat@users.noreply.github.com",
        "49699333+dependabot[bot]@users.noreply.github.com",
        "noreply@github.com",
        "NoReply@GitHub.com",
        "noreply@anthropic.com",
        "fixture@astronomical.invalid",
        "fixture@build.test",
        "fixture@host.local",
    ] {
        assert!(
            is_publishable_identity_email(publishable_email, &[]),
            "{publishable_email}"
        );
    }

    let declared_emails = vec!["Relay.Address@mail.example.org".to_owned()];
    assert!(is_publishable_identity_email(
        "relay.address@mail.example.org",
        &declared_emails
    ));
}

#[test]
fn should_reject_personal_login_only_malformed_and_undeclared_identity_emails() {
    for unpublishable_email in [
        "person@mail.example.org",
        "octocat@users.noreply.github.com",
        "OctoCat@Users.NoReply.GitHub.com",
        "12ab+octocat@users.noreply.github.com",
        "+octocat@users.noreply.github.com",
        "583231+@users.noreply.github.com",
        "",
        "no-at-sign",
        "@github.com",
        "person@",
    ] {
        assert!(
            !is_publishable_identity_email(unpublishable_email, &[]),
            "{unpublishable_email}"
        );
    }

    let declared_and_blank = vec![
        "   ".to_owned(),
        "relay.address@mail.example.org".to_owned(),
    ];
    assert!(!is_publishable_identity_email(
        "person@mail.example.org",
        &declared_and_blank
    ));
}

#[test]
fn should_extract_commit_and_trailer_emails_while_ignoring_body_prose() {
    assert_eq!(
        email_in_angle_brackets("Example Person <person@mail.example.org> 1700000000 +0000"),
        Some("person@mail.example.org")
    );
    assert_eq!(email_in_angle_brackets("no brackets here"), None);
    assert_eq!(email_in_angle_brackets("unterminated <bracket"), None);

    let trailer_commit = raw_commit(
        "583231+octocat@users.noreply.github.com",
        "noreply@github.com",
        "Subject\n\nBody\n\nCo-authored-by: Helper <person@mail.example.org>\nco-authored-by: Tool <noreply@anthropic.com>",
    );
    assert_eq!(
        identity_emails_in_raw_commit(&trailer_commit),
        vec![
            "583231+octocat@users.noreply.github.com".to_owned(),
            "noreply@github.com".to_owned(),
            "person@mail.example.org".to_owned(),
            "noreply@anthropic.com".to_owned(),
        ]
    );

    let prose_commit = raw_commit(
        "583231+octocat@users.noreply.github.com",
        "583231+octocat@users.noreply.github.com",
        "Subject mentions <person@mail.example.org> in prose",
    );
    assert!(unpublishable_identity_emails(&prose_commit, &[]).is_empty());

    let mixed_commit = raw_commit(
        "person@mail.example.org",
        "octocat@users.noreply.github.com",
        "Subject\n\nCo-authored-by: Tool <noreply@anthropic.com>",
    );
    assert_eq!(
        unpublishable_identity_emails(&mixed_commit, &[]),
        vec![
            "person@mail.example.org".to_owned(),
            "octocat@users.noreply.github.com".to_owned(),
        ]
    );

    let declared_commit = raw_commit(
        "relay.address@mail.example.org",
        "noreply@github.com",
        "Subject",
    );
    let declared_emails = vec!["relay.address@mail.example.org".to_owned()];
    assert!(unpublishable_identity_emails(&declared_commit, &declared_emails).is_empty());
}

#[test]
fn should_build_rev_list_ranges_for_pre_push_updates_new_branches_and_deletions() {
    // Excluding `--remotes` prevents a branch that merged `main` from re-scanning public commits.
    let updated_branch_line =
        format!("refs/heads/topic {PUSHED_OBJECT_ID} refs/heads/topic {REMOTE_OBJECT_ID}");
    assert_eq!(
        rev_list_arguments_for_pre_push_line(&updated_branch_line),
        Some(vec![
            format!("{REMOTE_OBJECT_ID}..{PUSHED_OBJECT_ID}"),
            "--not".to_owned(),
            "--remotes".to_owned(),
        ])
    );

    let new_branch_line =
        format!("refs/heads/topic {PUSHED_OBJECT_ID} refs/heads/topic {ABSENT_OBJECT_ID}");
    assert_eq!(
        rev_list_arguments_for_pre_push_line(&new_branch_line),
        Some(vec![
            PUSHED_OBJECT_ID.to_owned(),
            "--not".to_owned(),
            "--remotes".to_owned(),
        ])
    );

    let deletion_line = format!("(delete) {ABSENT_OBJECT_ID} refs/heads/topic {REMOTE_OBJECT_ID}");
    assert_eq!(rev_list_arguments_for_pre_push_line(&deletion_line), None);
    assert_eq!(rev_list_arguments_for_pre_push_line(""), None);
    assert_eq!(
        rev_list_arguments_for_pre_push_line("refs/heads/topic only-two"),
        None
    );
}
