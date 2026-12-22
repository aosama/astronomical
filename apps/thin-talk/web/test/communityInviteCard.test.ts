import assert from "node:assert/strict";
import { test } from "node:test";
import { CommunityInviteCard, replyJustFinished } from "../src/sidebar/CommunityInviteCard";
import { DISCORD_INVITE_URL } from "../src/daemon/ProjectLinks";

interface InviteUnderTest {
  invite: CommunityInviteCard;
  openedAddresses: string[];
  answeredCount: () => number;
}

function inviteFor(hasAlreadyAnswered: boolean): InviteUnderTest {
  const anchor = document.createElement("aside");
  document.body.replaceChildren(anchor);
  const openedAddresses: string[] = [];
  let hasAnswered = hasAlreadyAnswered;
  let answeredCount = 0;
  const invite = new CommunityInviteCard({
    document,
    placeAfter: anchor,
    openExternal: (address) => openedAddresses.push(address),
    hasAnswered: () => hasAnswered,
    recordAnswered: () => {
      hasAnswered = true;
      answeredCount += 1;
    },
  });
  return { invite, openedAddresses, answeredCount: () => answeredCount };
}

function press(invite: CommunityInviteCard, testID: string): void {
  (invite.element.querySelector(`[data-testid="${testID}"]`) as HTMLElement).click();
}

test("should_stay_hidden_until_a_reply_has_finished", () => {
  const { invite } = inviteFor(false);
  assert.equal(invite.element.hidden, true);
  assert.equal(invite.element.childElementCount, 0);
});

test("should_invite_after_the_first_finished_reply_and_say_where_the_link_lives", () => {
  const { invite, openedAddresses } = inviteFor(false);
  invite.replyFinished();
  assert.equal(invite.element.hidden, false);
  assert.match(invite.element.textContent ?? "", /Join the Astronomical community on Discord/);
  assert.match(invite.element.textContent ?? "", /Help menu/);
  assert.deepEqual(openedAddresses, []);
});

test("should_open_the_community_remember_the_answer_and_never_return_after_join", () => {
  const { invite, openedAddresses, answeredCount } = inviteFor(false);
  invite.replyFinished();
  press(invite, "community-invite-join");
  assert.deepEqual(openedAddresses, [DISCORD_INVITE_URL]);
  assert.equal(answeredCount(), 1);
  assert.equal(invite.element.hidden, true);
  invite.replyFinished();
  assert.equal(invite.element.hidden, true);
});

test("should_open_nothing_remember_the_answer_and_never_return_after_not_now", () => {
  const { invite, openedAddresses, answeredCount } = inviteFor(false);
  invite.replyFinished();
  press(invite, "community-invite-decline");
  assert.deepEqual(openedAddresses, []);
  assert.equal(answeredCount(), 1);
  invite.replyFinished();
  assert.equal(invite.element.hidden, true);
});

test("should_never_show_for_someone_who_answered_in_an_earlier_launch", () => {
  const { invite } = inviteFor(true);
  invite.replyFinished();
  assert.equal(invite.element.hidden, true);
});

test("should_keep_one_invitation_on_screen_when_more_replies_finish_unanswered", () => {
  const { invite } = inviteFor(false);
  invite.replyFinished();
  invite.replyFinished();
  assert.equal(invite.element.querySelectorAll('[data-testid="community-invite-join"]').length, 1);
});

const FINISHED_WELL = { isStreaming: false, isFailureShown: false, newestIsWrittenReply: true };

test("should_count_a_reply_as_finished_only_when_writing_just_stopped_with_words_and_no_failure", () => {
  assert.equal(replyJustFinished(true, FINISHED_WELL), true);
  assert.equal(replyJustFinished(false, FINISHED_WELL), false, "nothing was being written a moment ago");
  assert.equal(replyJustFinished(true, { ...FINISHED_WELL, isStreaming: true }), false, "still writing");
  assert.equal(replyJustFinished(true, { ...FINISHED_WELL, isFailureShown: true }), false, "the reply failed");
  assert.equal(replyJustFinished(true, { ...FINISHED_WELL, newestIsWrittenReply: false }), false, "stopped before any words");
});

test("should_wait_for_a_later_reply_while_something_more_pressing_is_on_show", () => {
  const anchor = document.createElement("aside");
  document.body.replaceChildren(anchor);
  let isCrowded = true;
  const invite = new CommunityInviteCard({ document, placeAfter: anchor, openExternal: () => undefined, hasAnswered: () => false, recordAnswered: () => undefined, isCrowded: () => isCrowded });
  invite.replyFinished();
  assert.equal(invite.element.hidden, true);
  isCrowded = false;
  invite.replyFinished();
  assert.equal(invite.element.hidden, false);
});
