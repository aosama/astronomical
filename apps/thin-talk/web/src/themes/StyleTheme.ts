/**
 * Thin Talk's selectable visual design languages. Each theme works in both
 * Daylight and Night macOS appearances, carries its own surface craft and
 * display typography, and keeps at least 4.5:1 text contrast on every ground.
 *
 * Style themes are orthogonal to Desk Mode so teachers, young creators, and
 * developers can pair any look with any workflow density.
 */
export type StyleTheme = "observatory" | "atelier" | "storybook";

export const DEFAULT_STYLE_THEME: StyleTheme = "observatory";

export interface StyleThemeOffer {
  readonly id: StyleTheme;
  readonly title: string;
  readonly subtitle: string;
  readonly lightGround: string;
  readonly lightSurface: string;
  readonly lightAccent: string;
  readonly darkGround: string;
  readonly darkSurface: string;
  readonly darkAccent: string;
}

export const STYLE_THEME_OFFERS: readonly StyleThemeOffer[] = [
  {
    id: "observatory",
    title: "Celestial Observatory",
    subtitle: "Lunar alabaster & midnight indigo",
    lightGround: "#f6f6fb",
    lightSurface: "#ffffff",
    lightAccent: "#6a3fc4",
    darkGround: "#0f111c",
    darkSurface: "#181c2e",
    darkAccent: "#a68cff",
  },
  {
    id: "atelier",
    title: "Warm Atelier",
    subtitle: "Archival cream & New York serif",
    lightGround: "#faf7f0",
    lightSurface: "#fffdf9",
    lightAccent: "#6a3fc4",
    darkGround: "#151310",
    darkSurface: "#221e19",
    darkAccent: "#b394ff",
  },
  {
    id: "storybook",
    title: "Storybook Studio",
    subtitle: "Sunlit cream & rounded craft",
    lightGround: "#fcfbf8",
    lightSurface: "#ffffff",
    lightAccent: "#6c42cc",
    darkGround: "#15121f",
    darkSurface: "#221d31",
    darkAccent: "#b396ff",
  },
];

const VALID_STYLE_THEMES = new Set<string>(STYLE_THEME_OFFERS.map((offer) => offer.id));

/** Parses a stored preference value into a known StyleTheme, defaulting safely
 * to Celestial Observatory for older or malformed preference files. */
export function parseStyleTheme(rawValue: unknown): StyleTheme {
  return typeof rawValue === "string" && VALID_STYLE_THEMES.has(rawValue)
    ? (rawValue as StyleTheme)
    : DEFAULT_STYLE_THEME;
}

/** Stamps the active style theme onto the document root so themes.css switches
 * palettes, typography, and surface craft immediately without a reload. */
export function applyStyleTheme(rootElement: HTMLElement | null | undefined, styleTheme: StyleTheme): void {
  if (!rootElement) {
    return;
  }
  if (rootElement.dataset.style !== styleTheme) {
    rootElement.dataset.style = styleTheme;
  }
}
