import { makeElement } from "./AstroDom";
import { STYLE_THEME_OFFERS } from "../themes/StyleTheme";
import type { StyleTheme, StyleThemeOffer } from "../themes/StyleTheme";
import { DEFAULT_DESK_MODE, DESK_MODE_OFFERS } from "../themes/DeskMode";
import type { DeskMode, DeskModeOffer } from "../themes/DeskMode";

/** What the Appearance section needs to read and change the active Style Theme
 * and Desk Mode. */
export interface AppearanceSettingsHost {
  currentStyleTheme(): StyleTheme;
  setStyleTheme(styleTheme: StyleTheme): void;
  currentDeskMode?(): DeskMode;
  setDeskMode?(deskMode: DeskMode): void;
}

/**
 * Builds the interactive Style Theme swatch picker row for Settings -> Appearance.
 * Uses a WAI-ARIA radio group with roving tabindex and arrow-key navigation so
 * mouse, keyboard, and VoiceOver users can switch themes live without rebuilding
 * surrounding Settings sections.
 */
export function buildStyleThemeRow(
  document: Document,
  host: AppearanceSettingsHost,
  onSelect: (styleTheme: StyleTheme) => void,
): HTMLElement {
  const row = makeElement(document, "div", "settings__row settings__row--stacked");
  const label = makeElement(document, "span", "settings__row-label", "Style theme");
  label.id = "settings-style-theme-label";
  const radioGroup = makeElement(document, "div", "settings__theme-grid");
  radioGroup.setAttribute("role", "radiogroup");
  radioGroup.setAttribute("aria-labelledby", label.id);
  radioGroup.dataset.testid = "settings-style-theme-group";

  const cards: HTMLButtonElement[] = [];
  const selectTheme = (chosenTheme: StyleTheme): void => {
    syncCardSelection(cards, chosenTheme, "themeOption", ".settings__theme-check");
    onSelect(chosenTheme);
  };
  const activeTheme = host.currentStyleTheme();
  for (const offer of STYLE_THEME_OFFERS) {
    cards.push(buildThemeCard(document, offer, offer.id === activeTheme, () => selectTheme(offer.id)));
  }
  radioGroup.addEventListener("keydown", (keyEvent) =>
    handleRadioGroupKey(keyEvent, cards, STYLE_THEME_OFFERS, "settings-style-theme-", selectTheme),
  );
  radioGroup.append(...cards);
  row.append(label, radioGroup);
  return row;
}

/** Builds the orthogonal Desk Mode picker row for Settings -> Appearance. */
export function buildDeskModeRow(
  document: Document,
  host: AppearanceSettingsHost,
  onSelect: (deskMode: DeskMode) => void,
): HTMLElement {
  const row = makeElement(document, "div", "settings__row settings__row--stacked");
  const label = makeElement(document, "span", "settings__row-label", "Desk mode");
  label.id = "settings-desk-mode-label";
  const radioGroup = makeElement(document, "div", "settings__desk-grid");
  radioGroup.setAttribute("role", "radiogroup");
  radioGroup.setAttribute("aria-labelledby", label.id);
  radioGroup.dataset.testid = "settings-desk-mode-group";

  const cards: HTMLButtonElement[] = [];
  const selectMode = (chosenMode: DeskMode): void => {
    syncCardSelection(cards, chosenMode, "deskOption", ".settings__theme-check");
    onSelect(chosenMode);
  };
  const activeMode = host.currentDeskMode?.() ?? DEFAULT_DESK_MODE;
  for (const offer of DESK_MODE_OFFERS) {
    cards.push(buildDeskCard(document, offer, offer.id === activeMode, () => selectMode(offer.id)));
  }
  radioGroup.addEventListener("keydown", (keyEvent) =>
    handleRadioGroupKey(keyEvent, cards, DESK_MODE_OFFERS, "settings-desk-mode-", selectMode),
  );
  radioGroup.append(...cards);
  row.append(label, radioGroup);
  return row;
}

function syncCardSelection(
  cards: readonly HTMLButtonElement[],
  selectedID: string,
  datasetKey: "themeOption" | "deskOption",
  checkSelector: string,
): void {
  for (const card of cards) {
    const isSelected = card.dataset[datasetKey] === selectedID;
    card.setAttribute("aria-checked", String(isSelected));
    card.tabIndex = isSelected ? 0 : -1;
    const check = card.querySelector<HTMLElement>(checkSelector);
    if (check !== null) {
      check.textContent = isSelected ? "✓" : "";
    }
  }
}

function buildThemeCard(
  document: Document,
  offer: StyleThemeOffer,
  isSelected: boolean,
  onActivate: () => void,
): HTMLButtonElement {
  const card = makeElement(document, "button", "settings__theme-card");
  card.type = "button";
  card.id = card.dataset.testid = `settings-style-theme-${offer.id}`;
  card.dataset.themeOption = offer.id;
  card.setAttribute("role", "radio");
  card.setAttribute("aria-checked", String(isSelected));
  card.tabIndex = isSelected ? 0 : -1;

  const swatch = buildThemeSwatch(document, offer);
  const header = makeElement(document, "span", "settings__theme-header");
  const title = makeElement(document, "span", "settings__theme-name", offer.title);
  title.dataset.stylePreview = offer.id;
  const check = makeElement(document, "span", "settings__theme-check", isSelected ? "✓" : "");
  check.setAttribute("aria-hidden", "true");
  header.append(title, check);
  const subtitle = makeElement(document, "span", "settings__theme-subtitle", offer.subtitle);

  card.append(swatch, header, subtitle);
  card.addEventListener("click", onActivate);
  return card;
}

function buildDeskCard(
  document: Document,
  offer: DeskModeOffer,
  isSelected: boolean,
  onActivate: () => void,
): HTMLButtonElement {
  const card = makeElement(document, "button", "settings__theme-card settings__desk-card");
  card.type = "button";
  card.id = card.dataset.testid = `settings-desk-mode-${offer.id}`;
  card.dataset.deskOption = offer.id;
  card.setAttribute("role", "radio");
  card.setAttribute("aria-checked", String(isSelected));
  card.tabIndex = isSelected ? 0 : -1;

  const header = makeElement(document, "span", "settings__theme-header");
  const title = makeElement(document, "span", "settings__theme-name", offer.title);
  const check = makeElement(document, "span", "settings__theme-check", isSelected ? "✓" : "");
  check.setAttribute("aria-hidden", "true");
  header.append(title, check);
  const audience = makeElement(document, "span", "settings__desk-audience", offer.audience);
  const summary = makeElement(document, "span", "settings__theme-subtitle", offer.summary);

  card.append(header, audience, summary);
  card.addEventListener("click", onActivate);
  return card;
}

function buildThemeSwatch(document: Document, offer: StyleThemeOffer): HTMLElement {
  const swatch = makeElement(document, "span", "settings__theme-swatch");
  swatch.setAttribute("aria-hidden", "true");
  swatch.style.setProperty("--swatch-light-ground", offer.lightGround);
  swatch.style.setProperty("--swatch-light-surface", offer.lightSurface);
  swatch.style.setProperty("--swatch-light-accent", offer.lightAccent);
  swatch.style.setProperty("--swatch-dark-ground", offer.darkGround);
  swatch.style.setProperty("--swatch-dark-surface", offer.darkSurface);
  swatch.style.setProperty("--swatch-dark-accent", offer.darkAccent);

  const daylightHalf = makeElement(document, "span", "settings__theme-half settings__theme-half--light");
  daylightHalf.append(
    makeElement(document, "span", "settings__theme-mini-card"),
    makeElement(document, "span", "settings__theme-mini-dot"),
  );
  const nightHalf = makeElement(document, "span", "settings__theme-half settings__theme-half--dark");
  nightHalf.append(
    makeElement(document, "span", "settings__theme-mini-card"),
    makeElement(document, "span", "settings__theme-mini-dot"),
  );
  swatch.append(daylightHalf, nightHalf);
  return swatch;
}

function handleRadioGroupKey<T extends string>(
  keyEvent: KeyboardEvent,
  cards: readonly HTMLButtonElement[],
  offers: ReadonlyArray<{ readonly id: T }>,
  idPrefix: string,
  onSelect: (chosenID: T) => void,
): void {
  const currentIndex = cards.findIndex((card) => card === keyEvent.target);
  if (currentIndex < 0) {
    return;
  }
  const nextIndex = nextRadioIndex(keyEvent.key, currentIndex, cards.length);
  if (nextIndex === null) {
    return;
  }
  keyEvent.preventDefault();
  const nextOffer = offers[nextIndex];
  if (!nextOffer) {
    return;
  }
  const ownerDocument = (keyEvent.currentTarget as HTMLElement | null)?.ownerDocument;
  onSelect(nextOffer.id);
  ownerDocument?.getElementById(`${idPrefix}${nextOffer.id}`)?.focus();
}

function nextRadioIndex(key: string, currentIndex: number, count: number): number | null {
  if (count === 0) {
    return null;
  }
  switch (key) {
    case "ArrowRight":
    case "ArrowDown":
      return (currentIndex + 1) % count;
    case "ArrowLeft":
    case "ArrowUp":
      return (currentIndex - 1 + count) % count;
    case "Home":
      return 0;
    case "End":
      return count - 1;
    default:
      return null;
  }
}
