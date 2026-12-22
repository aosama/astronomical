import assert from "node:assert/strict";
import { test } from "node:test";
import { SessionPreferences } from "../src/chat/SessionPreferences";
import {
  DEFAULT_STYLE_THEME,
  STYLE_THEME_OFFERS,
  applyStyleTheme,
  parseStyleTheme,
} from "../src/themes/StyleTheme";
import { waitFor } from "./support/dom";
import { bootJourney, MET_ASTRO_PROFILE } from "./support/journey";

function element<T extends HTMLElement>(testID: string): T {
  const found = document.querySelector<T>(`[data-testid="${testID}"]`);
  if (found === null) {
    throw new Error(`no element with data-testid="${testID}"`);
  }
  return found;
}

test("should_parse_all_known_style_themes_and_reject_unknown_or_malformed_values", () => {
  assert.equal(DEFAULT_STYLE_THEME, "observatory");
  for (const offer of STYLE_THEME_OFFERS) {
    assert.equal(parseStyleTheme(offer.id), offer.id);
  }
  // Negative and boundary inputs must fall back safely to Celestial Observatory.
  for (const invalidValue of ["", "neon", "ATELIER", " atelier ", null, undefined, 42, {}, []]) {
    assert.equal(parseStyleTheme(invalidValue), "observatory");
  }
});

test("should_round_trip_style_theme_through_session_preferences_and_default_older_files", () => {
  assert.equal(SessionPreferences.default().styleTheme, "observatory");
  assert.equal(SessionPreferences.fromPlain({ modelID: "chat" }).styleTheme, "observatory");
  assert.equal(SessionPreferences.fromPlain({ styleTheme: "unknown-theme" }).styleTheme, "observatory");

  for (const theme of ["observatory", "atelier", "storybook"] as const) {
    const saved = new SessionPreferences({ styleTheme: theme });
    assert.equal(SessionPreferences.fromPlain(saved.toPlain()).styleTheme, theme);
  }
});

test("should_apply_style_theme_to_root_and_handle_missing_root_safely", () => {
  applyStyleTheme(null, "atelier");
  applyStyleTheme(undefined, "storybook");
  const root = document.createElement("html");
  applyStyleTheme(root, "atelier");
  assert.equal(root.dataset.style, "atelier");
  applyStyleTheme(root, "atelier");
  assert.equal(root.dataset.style, "atelier");
});

test("should_switch_style_theme_live_in_settings_and_persist_without_duplicate_saves", async () => {
  const journey = bootJourney(undefined, { astroProfile: MET_ASTRO_PROFILE });
  await waitFor(() => journey.host.receivedRequests.some((request) => request.op === "loadPrefs"), "prefs to load");
  await waitFor(() => journey.host.receivedRequests.some((request) => request.op === "loadAstroProfile"), "profile to load");
  assert.equal(document.documentElement.dataset.style, "observatory");

  window.__thintalkCommands?.run({ name: "openSettings" });
  await waitFor(() => !element("settings").hidden && element("settings").dataset.step === "page", "settings page");

  const observatoryCard = element<HTMLButtonElement>("settings-style-theme-observatory");
  const atelierCard = element<HTMLButtonElement>("settings-style-theme-atelier");
  const storybookCard = element<HTMLButtonElement>("settings-style-theme-storybook");
  assert.equal(observatoryCard.getAttribute("aria-checked"), "true");
  assert.equal(atelierCard.getAttribute("aria-checked"), "false");
  assert.equal(storybookCard.getAttribute("aria-checked"), "false");

  // Switching to Warm Atelier updates the root attribute live and persists once.
  const savesBefore = journey.host.receivedRequests.filter((request) => request.op === "savePrefs").length;
  atelierCard.click();
  await waitFor(() => document.documentElement.dataset.style === "atelier", "atelier theme applied");
  await waitFor(
    () => journey.host.receivedRequests.filter((request) => request.op === "savePrefs").length > savesBefore,
    "style theme saved",
  );
  assert.equal(element<HTMLButtonElement>("settings-style-theme-atelier").getAttribute("aria-checked"), "true");
  const lastSaved = [...journey.host.receivedRequests].reverse().find((request) => request.op === "savePrefs")?.payload as {
    styleTheme?: string;
  };
  assert.equal(lastSaved?.styleTheme, "atelier");

  // Re-clicking the already selected theme must not trigger another savePrefs write.
  const savesAfterFirstPick = journey.host.receivedRequests.filter((request) => request.op === "savePrefs").length;
  element<HTMLButtonElement>("settings-style-theme-atelier").click();
  assert.equal(
    journey.host.receivedRequests.filter((request) => request.op === "savePrefs").length,
    savesAfterFirstPick,
  );

  // Keyboard ArrowRight moves to Storybook Studio and wraps back to Celestial Observatory.
  const activeAtelier = element<HTMLButtonElement>("settings-style-theme-atelier");
  activeAtelier.focus();
  activeAtelier.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true }));
  assert.equal(document.documentElement.dataset.style, "storybook");
  assert.equal(document.activeElement?.id, "settings-style-theme-storybook");

  const activeStorybook = element<HTMLButtonElement>("settings-style-theme-storybook");
  activeStorybook.dispatchEvent(new window.KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true }));
  assert.equal(document.documentElement.dataset.style, "observatory");
  assert.equal(document.activeElement?.id, "settings-style-theme-observatory");

  // Home / End navigate to first and last theme options.
  element<HTMLButtonElement>("settings-style-theme-observatory").dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "End", bubbles: true, cancelable: true }),
  );
  assert.equal(document.documentElement.dataset.style, "storybook");
  element<HTMLButtonElement>("settings-style-theme-storybook").dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "Home", bubbles: true, cancelable: true }),
  );
  assert.equal(document.documentElement.dataset.style, "observatory");
});

test("should_restore_saved_style_theme_on_boot_and_reflect_it_in_settings", async () => {
  const journey = bootJourney(undefined, {
    astroProfile: MET_ASTRO_PROFILE,
    seedPreferences: { styleTheme: "storybook" },
  });
  await waitFor(() => document.documentElement.dataset.style === "storybook", "saved style theme restored");
  await waitFor(() => journey.host.receivedRequests.some((request) => request.op === "loadAstroProfile"), "profile loaded");

  window.__thintalkCommands?.run({ name: "openSettings" });
  await waitFor(() => !element("settings").hidden && element("settings").dataset.step === "page", "settings page");
  assert.equal(element<HTMLButtonElement>("settings-style-theme-storybook").getAttribute("aria-checked"), "true");
  assert.equal(element<HTMLButtonElement>("settings-style-theme-observatory").getAttribute("aria-checked"), "false");
});
