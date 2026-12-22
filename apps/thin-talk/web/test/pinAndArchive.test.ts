import assert from "node:assert/strict";
import { test } from "node:test";
import { bootChatClient } from "../src/boot";
import { partitionSessionsForSidebar } from "../src/sidebar/SidebarGrouping";
import { SessionDocument } from "../src/chat/SessionDocument";
import { SessionSummary } from "../src/chat/SessionSummary";
import { installConfig, installDom, waitFor } from "./support/dom";
import { FakeDaemon } from "./support/fakeDaemon";
import { FakeSessionHost } from "./support/fakeHost";
import { DAEMON_BASE_URL, waitUntilReady } from "./support/journey";

function seededMessage(content: string): { id: string; role: string; content: string } {
  return { id: `m-${content.slice(0, 8)}`, role: "user", content };
}

test("should_round_trip_pin_and_archive_flags_and_default_missing_flags_on_older_files", () => {
  // Negative / backward compatibility: files written before pin/archive flags load cleanly as false.
  const olderDoc = SessionDocument.fromPlain({
    id: "older-chat",
    title: "Older chat",
    createdAt: "2026-01-01T00:00:00Z",
    updatedAt: "2026-01-01T00:00:00Z",
    messages: [],
  });
  assert.equal(olderDoc.pinned, false);
  assert.equal(olderDoc.archived, false);
  const olderPlain = olderDoc.toPlain() as Record<string, unknown>;
  assert.equal("pinned" in olderPlain, false);
  assert.equal("archived" in olderPlain, false);

  // Positive: pinned and archived round-trip cleanly.
  const pinnedDoc = new SessionDocument({
    id: "pinned-chat",
    title: "Pinned chat",
    createdAt: "2026-01-02T00:00:00Z",
    updatedAt: "2026-01-02T00:00:00Z",
    messages: [],
    pinned: true,
  });
  const reloadedPinned = SessionDocument.fromPlain(pinnedDoc.toPlain());
  assert.equal(reloadedPinned.pinned, true);
  assert.equal(reloadedPinned.archived, false);

  // Edge: archived takes precedence over pinned so one conversation never sits in both groups.
  const conflicted = SessionDocument.fromPlain({
    id: "both-flags",
    title: "Both flags",
    createdAt: "2026-01-03T00:00:00Z",
    updatedAt: "2026-01-03T00:00:00Z",
    messages: [],
    pinned: true,
    archived: true,
  });
  assert.equal(conflicted.archived, true);
  assert.equal(conflicted.pinned, false);
});

test("should_partition_sidebar_sessions_into_pinned_regular_and_archived_groups", () => {
  const sessions = [
    new SessionSummary({ id: "s1", title: "Regular 1", updatedAt: "2026-03-04T00:00:00Z" }),
    new SessionSummary({ id: "s2", title: "Pinned 1", updatedAt: "2026-03-03T00:00:00Z", pinned: true }),
    new SessionSummary({ id: "s3", title: "Archived 1", updatedAt: "2026-03-02T00:00:00Z", archived: true }),
    new SessionSummary({ id: "s4", title: "Pinned 2", updatedAt: "2026-03-01T00:00:00Z", pinned: true }),
  ];
  const partitioned = partitionSessionsForSidebar(sessions);
  assert.deepEqual(partitioned.pinned.map((s) => s.id), ["s2", "s4"]);
  assert.deepEqual(partitioned.regular.map((s) => s.id), ["s1"]);
  assert.deepEqual(partitioned.archived.map((s) => s.id), ["s3"]);
});

test("should_pin_unpin_archive_unarchive_persist_and_mark_archived_in_search", async () => {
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
      host.seedSession("hamlet", "Hamlet", "2026-03-03T00:00:00.000Z", [seededMessage("To be or not to be")]);
      host.seedSession("macbeth", "Macbeth", "2026-03-02T00:00:00.000Z", [seededMessage("Out damned spot")]);
      host.seedSession("tempest", "Tempest", "2026-03-01T00:00:00.000Z", [seededMessage("We are such stuff as dreams")]);
    }
    host.install();
    new FakeDaemon({ daemonBaseURL: DAEMON_BASE_URL, channel: "development", stateDirectory: "~/.astronomical-dev" }).install();
    bootChatClient();
    await waitUntilReady();
    return host;
  };

  const visibleRowIDs = (): string[] =>
    [...document.querySelectorAll<HTMLElement>("#session-list [data-testid='session-item']")].map((el) => el.dataset.sessionId ?? "");

  const host = await bootOverHost();
  await waitFor(() => visibleRowIDs().length === 3, "initial three sessions");
  assert.deepEqual(visibleRowIDs(), ["hamlet", "macbeth", "tempest"]);

  // Positive: Pin Tempest -> moves to top Pinned group and persists across relaunch.
  host.conversationMenuChoice = "pin";
  document.querySelector<HTMLButtonElement>('[data-more-for-session-id="tempest"]')?.click();
  await waitFor(() => document.querySelector('[data-testid="sidebar-group-pinned"]') !== null, "Pinned header appears");
  assert.deepEqual(visibleRowIDs(), ["tempest", "hamlet", "macbeth"]);

  // Positive: Archive Macbeth -> leaves main list into collapsed Archived group at bottom.
  host.conversationMenuChoice = "archive";
  document.querySelector<HTMLButtonElement>('[data-more-for-session-id="macbeth"]')?.click();
  await waitFor(() => document.querySelector('[data-testid="sidebar-archived-toggle"]') !== null, "Archived toggle appears");
  assert.deepEqual(visibleRowIDs(), ["tempest", "hamlet"], "archived chat leaves main list while collapsed");
  assert.equal(document.querySelector('[data-testid="sidebar-archived-toggle"]')?.getAttribute("aria-expanded"), "false");

  // Reload from the same host and confirm both Pinned and Archived states persisted.
  await bootOverHost(host);
  await waitFor(() => document.querySelector('[data-testid="sidebar-group-pinned"]') !== null, "reloaded Pinned header");
  assert.deepEqual(visibleRowIDs(), ["tempest", "hamlet"]);
  assert.equal(document.querySelector('[data-testid="sidebar-archived-toggle"]')?.getAttribute("aria-expanded"), "false");

  // Positive: Search still finds archived conversations and marks them with an "Archived" badge.
  const searchInput = document.querySelector<HTMLInputElement>("#sidebar-search")!;
  searchInput.value = "Macbeth";
  searchInput.dispatchEvent(new window.Event("input", { bubbles: true }));
  await waitFor(() => document.querySelector('[data-testid="sidebar-search-archived-badge"]') !== null, "archived badge in search");
  assert.equal(document.querySelector('[data-testid="sidebar-search-archived-badge"]')?.textContent, "Archived");

  // Clear search, expand Archived group, and Unarchive Macbeth.
  searchInput.value = "";
  searchInput.dispatchEvent(new window.Event("input", { bubbles: true }));
  await waitFor(() => document.querySelector('[data-testid="sidebar-archived-toggle"]') !== null, "archived toggle restored");
  document.querySelector<HTMLButtonElement>('[data-testid="sidebar-archived-toggle"]')?.click();
  await waitFor(() => visibleRowIDs().includes("macbeth"), "archived chat visible after expand");

  host.conversationMenuChoice = "unarchive";
  document.querySelector<HTMLButtonElement>('[data-more-for-session-id="macbeth"]')?.click();
  await waitFor(() => document.querySelector('[data-testid="sidebar-archived-toggle"]') === null, "Archived group disappears when empty");
  assert.deepEqual(visibleRowIDs(), ["tempest", "hamlet", "macbeth"]);

  // Unpin Tempest -> Pinned header disappears and chronological order is restored.
  host.conversationMenuChoice = "unpin";
  document.querySelector<HTMLButtonElement>('[data-more-for-session-id="tempest"]')?.click();
  await waitFor(() => document.querySelector('[data-testid="sidebar-group-pinned"]') === null, "Pinned header removed");
  assert.deepEqual(visibleRowIDs(), ["hamlet", "macbeth", "tempest"]);
});
