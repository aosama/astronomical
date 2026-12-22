import assert from "node:assert/strict";
import { test } from "node:test";
import { SidebarView } from "../src/sidebar/SidebarView";
import { SessionSummary } from "../src/chat/SessionSummary";

interface SidebarUnderTest {
  sidebar: SidebarView;
  list: HTMLElement;
  selectedIDs: string[];
  menuIDs: string[];
}

function sidebarUnderTest(): SidebarUnderTest {
  const newChatButton = document.createElement("button");
  const list = document.createElement("ul");
  document.body.replaceChildren(newChatButton, list);
  const selectedIDs: string[] = [];
  const menuIDs: string[] = [];
  const sidebar = new SidebarView({
    newChatButton,
    sessionList: list,
    onSelect: (id) => selectedIDs.push(id),
    onNewChat: () => undefined,
    onConversationMenu: (id) => menuIDs.push(id),
    onRename: () => undefined,
  });
  sidebar.render({
    sessions: [new SessionSummary({ id: "rome", title: "Essay on Rome", updatedAt: "2026-11-30T12:00:00Z" }), new SessionSummary({ id: "untitled", title: "", updatedAt: "2026-11-29T12:00:00Z" })],
    activeSessionID: "rome",
  });
  return { sidebar, list, selectedIDs, menuIDs };
}

test("should_give_every_conversation_a_more_button_that_names_it", () => {
  const { list } = sidebarUnderTest();
  const moreLabels = Array.from(list.querySelectorAll('[data-testid="session-more"]')).map((moreButton) => moreButton.getAttribute("aria-label"));
  assert.deepEqual(moreLabels, [
    "More for Essay on Rome: pin, archive, rename, export or delete",
    "More for New chat: pin, archive, rename, export or delete",
  ]);
});

test("should_open_the_conversation_menu_from_the_more_button_without_selecting_the_row", () => {
  const { list, selectedIDs, menuIDs } = sidebarUnderTest();
  (list.querySelectorAll<HTMLElement>('[data-testid="session-more"]')[1] as HTMLElement).click();
  assert.deepEqual(menuIDs, ["untitled"]);
  assert.deepEqual(selectedIDs, []);
});

test("should_still_select_a_conversation_when_its_title_is_pressed", () => {
  const { list, selectedIDs, menuIDs } = sidebarUnderTest();
  (list.querySelectorAll<HTMLElement>('[data-testid="session-item"]')[1] as HTMLElement).click();
  assert.deepEqual(selectedIDs, ["untitled"]);
  assert.deepEqual(menuIDs, []);
});

test("should_hide_the_more_button_while_a_row_is_renamed_and_bring_it_back_after", () => {
  const { sidebar, list } = sidebarUnderTest();
  sidebar.beginRename("rome");
  assert.equal(list.querySelectorAll('[data-testid="session-more"]').length, 1, "the row being renamed shows only its field");
  list.querySelector<HTMLInputElement>('[data-testid="session-rename"]')?.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  assert.equal(list.querySelectorAll('[data-testid="session-more"]').length, 2);
});
