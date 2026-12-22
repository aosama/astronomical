import assert from "node:assert/strict";
import { test } from "node:test";
import { SidebarCornerMenu, nameInitial, nextItemIndex } from "../src/sidebar/SidebarCornerMenu";
import { DAEMON_BASE_URL, bootJourney, waitUntilReady } from "./support/journey";

interface CornerUnderTest {
  corner: SidebarCornerMenu;
  pressedActions: string[];
}

function cornerUnderTest(): CornerUnderTest {
  const pressedActions: string[] = [];
  const corner = new SidebarCornerMenu({
    document,
    actions: {
      openSettings: () => pressedActions.push("settings"),
      openModelsPage: () => pressedActions.push("models"),
      askGroundControl: () => pressedActions.push("ground-control"),
      openCommunity: () => pressedActions.push("community"),
      reportProblem: () => pressedActions.push("report"),
      openHelp: () => pressedActions.push("help"),
    },
  });
  document.body.replaceChildren(corner.element, document.createElement("main"));
  return { corner, pressedActions };
}

function part(corner: SidebarCornerMenu, testID: string): HTMLElement {
  return corner.element.querySelector(`[data-testid="${testID}"]`) as HTMLElement;
}

function pressKey(target: HTMLElement, key: string): void {
  target.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
}

test("should_show_the_name_and_its_first_letter_once_the_person_gave_one", () => {
  const { corner } = cornerUnderTest();
  corner.showName("  Ahmed ");
  const row = part(corner, "sidebar-corner");
  assert.equal(row.querySelector(".sidebar-corner__label")?.textContent, "Ahmed");
  assert.equal(row.querySelector(".sidebar-corner__badge")?.textContent, "A");
  assert.equal(row.getAttribute("aria-label"), "Ahmed: settings and help");
});

test("should_show_a_gear_and_settings_and_help_without_a_name", () => {
  const { corner } = cornerUnderTest();
  for (const nickname of ["", "   "]) {
    corner.showName(nickname);
    const row = part(corner, "sidebar-corner");
    assert.equal(row.querySelector(".sidebar-corner__label")?.textContent, "Settings and help");
    assert.notEqual(row.querySelector(".sidebar-corner__badge svg"), null);
    assert.equal(row.querySelector(".sidebar-corner__badge--named"), null);
  }
});

test("should_take_the_first_whole_character_of_a_name", () => {
  assert.equal(nameInitial("ahmed"), "A");
  assert.equal(nameInitial("élodie"), "É");
  assert.equal(nameInitial("🌙 Luna"), "🌙");
  assert.equal(nameInitial(""), "");
  assert.equal(nameInitial("  "), "");
});

test("should_open_upward_with_six_items_and_focus_the_first", () => {
  const { corner } = cornerUnderTest();
  const row = part(corner, "sidebar-corner");
  assert.equal(corner.isOpen, false);
  row.click();
  assert.equal(corner.isOpen, true);
  assert.equal(row.getAttribute("aria-expanded"), "true");
  const itemLabels = Array.from(corner.element.querySelectorAll('[role="menuitem"]')).map((menuItem) => menuItem.querySelector(".sidebar-corner__item-label")?.textContent);
  assert.deepEqual(itemLabels, ["Settings", "Get more models", "Chat for setup help", "Join the community", "Report a problem", "Help on the web"]);
  assert.equal(document.activeElement, part(corner, "corner-menu-settings"));
  assert.equal(corner.element.querySelectorAll('[role="separator"]').length, 1);
});

test("should_close_and_run_the_chosen_item", () => {
  const testIDsAndActions: Array<[string, string]> = [
    ["corner-menu-settings", "settings"],
    ["corner-menu-models", "models"],
    ["corner-menu-ground-control", "ground-control"],
    ["corner-menu-community", "community"],
    ["corner-menu-report", "report"],
    ["corner-menu-help", "help"],
  ];
  for (const [testID, expectedAction] of testIDsAndActions) {
    const { corner, pressedActions } = cornerUnderTest();
    part(corner, "sidebar-corner").click();
    part(corner, testID).click();
    assert.deepEqual(pressedActions, [expectedAction]);
    assert.equal(corner.isOpen, false);
  }
});

test("should_close_on_a_second_click_escape_or_a_press_elsewhere_without_acting", () => {
  const { corner, pressedActions } = cornerUnderTest();
  const row = part(corner, "sidebar-corner");
  row.click();
  row.click();
  assert.equal(corner.isOpen, false);

  row.click();
  pressKey(part(corner, "corner-menu-settings"), "Escape");
  assert.equal(corner.isOpen, false);
  assert.equal(document.activeElement, row, "Escape gives the keyboard back to the row");

  row.click();
  document.querySelector("main")?.dispatchEvent(new Event("pointerdown", { bubbles: true }));
  assert.equal(corner.isOpen, false);
  assert.deepEqual(pressedActions, []);
});

test("should_stay_open_when_pressed_inside_its_own_menu", () => {
  const { corner } = cornerUnderTest();
  part(corner, "sidebar-corner").click();
  part(corner, "sidebar-corner-menu").dispatchEvent(new Event("pointerdown", { bubbles: true }));
  assert.equal(corner.isOpen, true);
});

test("should_move_between_items_with_the_arrow_keys_and_wrap_around", () => {
  const { corner } = cornerUnderTest();
  part(corner, "sidebar-corner").click();
  const settingsItem = part(corner, "corner-menu-settings");
  pressKey(settingsItem, "ArrowDown");
  assert.equal(document.activeElement, part(corner, "corner-menu-models"));
  pressKey(settingsItem, "End");
  assert.equal(document.activeElement, part(corner, "corner-menu-help"));
  pressKey(part(corner, "corner-menu-help"), "ArrowDown");
  assert.equal(document.activeElement, settingsItem, "Down from the last item wraps to the first");
});

test("should_find_the_next_item_for_each_key", () => {
  assert.equal(nextItemIndex("ArrowDown", 0, 5), 1);
  assert.equal(nextItemIndex("ArrowDown", 4, 5), 0);
  assert.equal(nextItemIndex("ArrowUp", 0, 5), 4);
  assert.equal(nextItemIndex("ArrowDown", -1, 5), 0);
  assert.equal(nextItemIndex("ArrowUp", -1, 5), 4);
  assert.equal(nextItemIndex("Home", 3, 5), 0);
  assert.equal(nextItemIndex("End", 0, 5), 4);
  assert.equal(nextItemIndex("a", 2, 5), null);
  assert.equal(nextItemIndex("ArrowDown", 0, 0), null);
});

test("should_open_the_engines_models_page_from_the_corner_menu_in_the_real_window", async () => {
  const { host } = bootJourney();
  await waitUntilReady();
  const actionsBefore = host.receivedActions.length;

  (document.querySelector('[data-testid="sidebar-corner"]') as HTMLElement).click();
  (document.querySelector('[data-testid="corner-menu-models"]') as HTMLElement).click();

  const openActions = host.receivedActions.slice(actionsBefore).map((action) => JSON.stringify(action));
  assert.equal(openActions.length, 1, openActions.join("\n"));
  assert.match(openActions[0] as string, /openExternal/);
  assert.ok((openActions[0] as string).includes(`${DAEMON_BASE_URL}/download-models`), openActions[0]);
}, { timeout: 30_000 });
