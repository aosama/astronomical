import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { SessionPreferences } from "../src/chat/SessionPreferences";
import {
  DEFAULT_DESK_MODE,
  DESK_MODE_OFFERS,
  applyDeskMode,
  friendlyModelLabel,
  parseDeskMode,
} from "../src/themes/DeskMode";
import { waitFor } from "./support/dom";
import { bootJourney, MET_ASTRO_PROFILE } from "./support/journey";

function element<T extends HTMLElement>(testID: string): T {
  const found = document.querySelector<T>(`[data-testid="${testID}"]`);
  if (found === null) {
    throw new Error(`no element with data-testid="${testID}"`);
  }
  return found;
}

test("should_parse_all_known_desk_modes_and_reject_unknown_or_malformed_values", () => {
  assert.equal(DEFAULT_DESK_MODE, "studio");
  for (const offer of DESK_MODE_OFFERS) {
    assert.equal(parseDeskMode(offer.id), offer.id);
  }
  for (const invalidValue of ["", "teacher", "STUDIO", " everyday ", null, undefined, 99, {}, []]) {
    assert.equal(parseDeskMode(invalidValue), "studio");
  }
});

test("should_round_trip_desk_mode_through_session_preferences_and_default_older_files", () => {
  assert.equal(SessionPreferences.default().deskMode, "studio");
  assert.equal(SessionPreferences.fromPlain({ modelID: "chat" }).deskMode, "studio");
  assert.equal(SessionPreferences.fromPlain({ deskMode: "unknown-desk" }).deskMode, "studio");

  for (const mode of ["studio", "everyday", "reading-corner"] as const) {
    const saved = new SessionPreferences({ deskMode: mode });
    assert.equal(SessionPreferences.fromPlain(saved.toPlain()).deskMode, mode);
  }
});

test("should_format_friendly_model_labels_for_everyday_mode_and_handle_edge_cases", () => {
  assert.equal(friendlyModelLabel("example-org/Ternary-Bonsai-2.5-27B-MLX-2bit-vision-DFLASH2"), "Bonsai 2.5 · 27B");
  assert.equal(friendlyModelLabel("Qwen4-35B-A3B-oQ4e-vision-DFLASH2"), "Qwen 4 · 35B");
  assert.equal(friendlyModelLabel("Ternary-Bonsai-2-2B-ANE"), "Bonsai 2 · 2B · Apple Neural Engine");
  assert.equal(
    friendlyModelLabel("Ternary-Bonsai-2-4B-ANE-vision-DFLASH2"),
    "Bonsai 2 · 4B · Apple Neural Engine",
  );
  assert.equal(
    friendlyModelLabel("Ternary-Bonsai-2-9B-ANE-vision-DFLASH2"),
    "Bonsai 2 · 9B · Apple Neural Engine",
  );
  assert.equal(friendlyModelLabel("Ternary-Bonsai-2-4B-MLX-2bit-vision-DFLASH2"), "Bonsai 2 · 4B");
  assert.equal(friendlyModelLabel("gemma-4-31b-it-4bit"), "Gemma 4 · 31B");
  assert.equal(friendlyModelLabel("Llama-3.3-70B-Q4_K_M"), "Llama 3.3 · 70B");
  assert.equal(friendlyModelLabel("custom-writer"), "Custom Writer");
  // Boundary and negative inputs.
  assert.equal(friendlyModelLabel(""), "Model");
  assert.equal(friendlyModelLabel("   "), "Model");
  assert.equal(friendlyModelLabel("org/"), "Model");
  assert.equal(friendlyModelLabel("org/MLX-4bit"), "MLX-4bit");
});

test("should_apply_desk_mode_to_root_and_handle_missing_root_safely", () => {
  applyDeskMode(null, "everyday");
  applyDeskMode(undefined, "reading-corner");
  const root = document.createElement("html");
  applyDeskMode(root, "everyday");
  assert.equal(root.dataset.desk, "everyday");
  applyDeskMode(root, "everyday");
  assert.equal(root.dataset.desk, "everyday");
});

test("should_switch_desk_mode_live_in_settings_adapt_model_label_and_persist_without_duplicate_saves", async () => {
  const technicalModelID = "example-org/Ternary-Bonsai-2.5-27B-MLX-2bit-vision-DFLASH2";
  const journey = bootJourney(undefined, {
    astroProfile: MET_ASTRO_PROFILE,
    models: [{ id: technicalModelID, supports_tools: true, supports_vision: true, context_window: 131072 }],
  });
  await waitFor(() => element("composer-model-label").textContent === technicalModelID, "studio model label");
  await waitFor(() => journey.host.receivedRequests.some((request) => request.op === "loadAstroProfile"), "profile loaded");
  assert.equal(document.documentElement.dataset.desk, "studio");

  // Open the tuning popover in Studio before switching so we verify leaving Studio closes it.
  element<HTMLButtonElement>("composer-tuning").click();
  assert.equal(element("composer-tuning-panel").hidden, false);

  window.__thintalkCommands?.run({ name: "openSettings" });
  await waitFor(() => !element("settings").hidden && element("settings").dataset.step === "page", "settings page");

  const studioCard = element<HTMLButtonElement>("settings-desk-mode-studio");
  const everydayCard = element<HTMLButtonElement>("settings-desk-mode-everyday");
  assert.equal(studioCard.getAttribute("aria-checked"), "true");
  assert.equal(everydayCard.getAttribute("aria-checked"), "false");

  const savesBefore = journey.host.receivedRequests.filter((request) => request.op === "savePrefs").length;
  everydayCard.click();
  await waitFor(() => document.documentElement.dataset.desk === "everyday", "everyday mode applied");
  await waitFor(
    () => journey.host.receivedRequests.filter((request) => request.op === "savePrefs").length > savesBefore,
    "desk mode saved",
  );
  assert.equal(element("composer-model-label").textContent, "Bonsai 2.5 · 27B");
  assert.equal(element("composer-model").title, technicalModelID, "full ID remains in tooltip");
  assert.equal(element("composer-tuning-panel").hidden, true, "studio tuning popover closes when leaving Studio");

  // Re-clicking active Desk Mode must not fire a duplicate savePrefs write.
  const savesAfterFirstPick = journey.host.receivedRequests.filter((request) => request.op === "savePrefs").length;
  element<HTMLButtonElement>("settings-desk-mode-everyday").click();
  assert.equal(
    journey.host.receivedRequests.filter((request) => request.op === "savePrefs").length,
    savesAfterFirstPick,
  );

  // Keyboard ArrowRight moves Everyday -> Reading Corner -> Studio (wrap), restoring exact ID.
  const activeEveryday = element<HTMLButtonElement>("settings-desk-mode-everyday");
  activeEveryday.focus();
  activeEveryday.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true }));
  assert.equal(document.documentElement.dataset.desk, "reading-corner");
  assert.equal(document.activeElement?.id, "settings-desk-mode-reading-corner");

  element<HTMLButtonElement>("settings-desk-mode-reading-corner").dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true }),
  );
  assert.equal(document.documentElement.dataset.desk, "studio");
  assert.equal(element("composer-model-label").textContent, technicalModelID);
});

test("should_restore_saved_desk_mode_on_boot_and_reflect_it_in_settings", async () => {
  const journey = bootJourney(undefined, {
    astroProfile: MET_ASTRO_PROFILE,
    seedPreferences: { deskMode: "reading-corner" },
  });
  await waitFor(() => document.documentElement.dataset.desk === "reading-corner", "saved desk mode restored");
  await waitFor(() => journey.host.receivedRequests.some((request) => request.op === "loadAstroProfile"), "profile loaded");

  window.__thintalkCommands?.run({ name: "openSettings" });
  await waitFor(() => !element("settings").hidden && element("settings").dataset.step === "page", "settings page");
  assert.equal(element<HTMLButtonElement>("settings-desk-mode-reading-corner").getAttribute("aria-checked"), "true");
  assert.equal(element<HTMLButtonElement>("settings-desk-mode-studio").getAttribute("aria-checked"), "false");
});

test("should_keep_desk_mode_css_progressive_disclosure_rules_in_sync", () => {
  const stylesheet = fs.readFileSync(path.join(__dirname, "..", "src", "desk-modes.css"), "utf8");
  for (const selector of [
    ':root[data-desk="everyday"] .composer__work-folder',
    ':root[data-desk="everyday"] .skill-launchers',
    ':root[data-desk="everyday"] .composer__menu-anchor--context',
    ':root[data-desk="everyday"] .composer__menu-anchor--reasoning',
    ':root[data-desk="everyday"] .composer__menu-anchor--tuning',
    ':root[data-desk="reading-corner"] .composer__menu-anchor--model',
    ':root[data-desk="reading-corner"] .reasoning',
  ]) {
    assert.ok(stylesheet.includes(selector), `desk-modes.css must declare ${selector}`);
  }
  assert.equal(
    stylesheet.includes(':root[data-desk="everyday"] .composer__menu-anchor--model'),
    false,
    "Everyday mode keeps the friendly model picker accessible",
  );
});
