import assert from "node:assert/strict";
import { test } from "node:test";
import { bootChatClient } from "../src/boot";
import { ChatMessage } from "../src/chat/ChatMessage";
import { ChatRole } from "../src/chat/ChatRole";
import { formatMessageTimestamp, parseValidTimestamp } from "../src/transcript/MessageTimestamp";
import { SessionDocument } from "../src/chat/SessionDocument";
import { SessionSummary } from "../src/chat/SessionSummary";
import { groupSessionsByDate } from "../src/sidebar/SidebarGrouping";
import { installConfig, installDom, waitFor } from "./support/dom";
import { FakeDaemon } from "./support/fakeDaemon";
import { FakeSessionHost } from "./support/fakeHost";
import { DAEMON_BASE_URL, sendUserMessage, waitUntilReady } from "./support/journey";

function localIso(year: number, monthIndex: number, day: number, hour: number, minute: number, second = 0): string {
  return new Date(year, monthIndex, day, hour, minute, second).toISOString();
}

test("should_group_sessions_across_midnight_week_month_and_year_boundaries_and_handle_invalid_dates", () => {
  // Reference "now": 2026-03-15 10:00 local time.
  const now = new Date(2026, 2, 15, 10, 0, 0);
  const sessions = [
    new SessionSummary({ id: "just-after-midnight", title: "Today 00:01", updatedAt: localIso(2026, 2, 15, 0, 1) }),
    new SessionSummary({ id: "just-before-midnight", title: "Yesterday 23:59", updatedAt: localIso(2026, 2, 14, 23, 59) }),
    new SessionSummary({ id: "two-days-ago", title: "2 days ago", updatedAt: localIso(2026, 2, 13, 12, 0) }),
    new SessionSummary({ id: "seven-days-ago", title: "7 days ago", updatedAt: localIso(2026, 2, 8, 12, 0) }),
    new SessionSummary({ id: "eight-days-ago", title: "8 days ago", updatedAt: localIso(2026, 2, 7, 12, 0) }),
    new SessionSummary({ id: "thirty-days-ago", title: "30 days ago", updatedAt: localIso(2026, 1, 13, 12, 0) }),
    new SessionSummary({ id: "same-year-month", title: "January 2026", updatedAt: localIso(2026, 0, 20, 12, 0) }),
    new SessionSummary({ id: "prior-year-month", title: "December 2025", updatedAt: localIso(2025, 11, 20, 12, 0) }),
    new SessionSummary({ id: "missing-date", title: "Missing", updatedAt: "" }),
    new SessionSummary({ id: "corrupt-date", title: "Corrupt", updatedAt: "not-a-date" }),
  ];

  const groups = groupSessionsByDate(sessions, now, "en-US");
  assert.deepEqual(
    groups.map((group) => [group.label, group.sessions.map((session) => session.id)]),
    [
      ["Today", ["just-after-midnight"]],
      ["Yesterday", ["just-before-midnight"]],
      ["Previous 7 days", ["two-days-ago", "seven-days-ago"]],
      ["Previous 30 days", ["eight-days-ago", "thirty-days-ago"]],
      ["January", ["same-year-month"]],
      ["December 2025", ["prior-year-month"]],
      ["Older", ["missing-date", "corrupt-date"]],
    ],
  );
});

test("should_format_message_timestamps_by_locale_and_return_null_for_missing_or_invalid_dates", () => {
  // Negative: missing, blank, or unparseable timestamps yield null (never guessed).
  assert.equal(parseValidTimestamp(undefined), null);
  assert.equal(parseValidTimestamp("   "), null);
  assert.equal(parseValidTimestamp("not-a-timestamp"), null);
  assert.equal(formatMessageTimestamp(null), null);
  assert.equal(formatMessageTimestamp("bogus"), null);

  const now = new Date(2026, 2, 15, 15, 30, 0);
  const todayFormatted = formatMessageTimestamp(localIso(2026, 2, 15, 9, 5), now, "en-US");
  assert.ok(todayFormatted && /9:05/.test(todayFormatted), `expected time-only for today, got ${todayFormatted}`);

  const earlierDayFormatted = formatMessageTimestamp(localIso(2026, 2, 10, 14, 15), now, "en-US");
  assert.ok(earlierDayFormatted && /Mar 10/.test(earlierDayFormatted), `expected short month/day, got ${earlierDayFormatted}`);

  const priorYearFormatted = formatMessageTimestamp(localIso(2025, 11, 25, 18, 0), now, "en-US");
  assert.ok(priorYearFormatted && /2025/.test(priorYearFormatted), `expected year for prior year, got ${priorYearFormatted}`);
});

test("should_round_trip_message_createdAt_and_omit_timestamps_for_older_saved_messages", async () => {
  // Round-trip: new message preserves createdAt; older saved message keeps null.
  const iso = "2026-12-18T14:30:00.000Z";
  const doc = new SessionDocument({
    id: "ts-doc",
    title: "Timestamps",
    createdAt: iso,
    updatedAt: iso,
    messages: [
      new ChatMessage({ id: "u1", role: ChatRole.USER, content: "Hello", createdAt: iso }),
      new ChatMessage({ id: "a1", role: ChatRole.ASSISTANT, content: "Hi there" }),
    ],
  });
  const plain = doc.toPlain() as { messages: Array<Record<string, unknown>> };
  assert.equal(plain.messages[0]?.["createdAt"], iso);
  assert.equal("createdAt" in (plain.messages[1] ?? {}), false);

  const reloaded = SessionDocument.fromPlain(plain);
  assert.equal(reloaded.messages[0]?.createdAt, iso);
  assert.equal(reloaded.messages[1]?.createdAt, null);

  // Journey: pre-existing message without createdAt shows NO timestamp; new sent turn DOES and survives reload.
  const bootOverHost = async (existingHost?: FakeSessionHost): Promise<FakeSessionHost> => {
    installDom();
    installConfig(DAEMON_BASE_URL);
    const host =
      existingHost ??
      new FakeSessionHost(
        (callId, payload) => window.__thintalkBridge?.resolve(callId, payload),
        (callId, message) => window.__thintalkBridge?.reject(callId, message),
      );
    if (!existingHost) {
      const todayIso = new Date().toISOString();
      const yesterday = new Date();
      yesterday.setDate(yesterday.getDate() - 1);
      host.seedSession("legacy-chat", "Legacy chat", todayIso, [
        { id: "old-u1", role: "user", content: "Old question without time" },
        { id: "old-a1", role: "assistant", content: "Old answer without time" },
      ]);
      host.seedSession("yesterday-chat", "Yesterday chat", yesterday.toISOString(), [
        { id: "y-u1", role: "user", content: "Yesterday question" },
      ]);
    }
    host.install();
    new FakeDaemon({ daemonBaseURL: DAEMON_BASE_URL, channel: "development", stateDirectory: "~/.astronomical-dev" }).install();
    bootChatClient();
    await waitUntilReady();
    return host;
  };

  const host = await bootOverHost();
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "legacy chat loaded");

  // Negative: older saved messages show NO timestamp elements.
  assert.equal(document.querySelectorAll('[data-testid="message-timestamp"]').length, 0);

  // Positive: sidebar groups show "Today" and "Yesterday".
  const groupLabels = [...document.querySelectorAll('[data-testid="sidebar-date-group"]')].map((el) => el.textContent);
  assert.deepEqual(groupLabels, ["Today", "Yesterday"]);

  // Positive: sending a new message stamps both the new user message and assistant reply.
  sendUserMessage("Fresh question");
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 4, "new turn finished");
  const timestamps = [...document.querySelectorAll<HTMLTimeElement>('[data-testid="message-timestamp"]')];
  assert.equal(timestamps.length, 2, "only the 2 new messages carry timestamps, not the 2 legacy ones");
  assert.ok(timestamps.every((el) => parseValidTimestamp(el.getAttribute("datetime")) !== null));

  // Reload and confirm the 2 new timestamps persisted while the 2 legacy ones stay absent.
  await bootOverHost(host);
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 4, "reloaded 4 messages");
  assert.equal(document.querySelectorAll('[data-testid="message-timestamp"]').length, 2);
});
