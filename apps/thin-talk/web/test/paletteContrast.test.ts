import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";

/**
 * tokens.css and themes.css promise that every text colour holds at least
 * 4.5:1 on every ground across all three Style Themes (Celestial Observatory,
 * Warm Atelier, Storybook Studio) in both Daylight and Night appearances.
 */

const MINIMUM_TEXT_CONTRAST = 4.5;
const DARK_APPEARANCE_MARKER = "@media (prefers-color-scheme: dark)";
const TEXT_TOKENS = ["--ink", "--ink-2", "--ink-3", "--accent-text", "--danger", "--warm"];
const GROUND_TOKENS = ["--ground", "--sidebar", "--surface", "--sunk"];

const tokensStylesheet = fs.readFileSync(path.join(__dirname, "..", "src", "tokens.css"), "utf8");
const themesStylesheet = fs.readFileSync(path.join(__dirname, "..", "src", "themes.css"), "utf8");
const darkAppearanceStart = tokensStylesheet.indexOf(DARK_APPEARANCE_MARKER);
const baseLightPalette = hexTokensIn(tokensStylesheet.slice(0, darkAppearanceStart));
const baseDarkPalette = hexTokensIn(tokensStylesheet.slice(darkAppearanceStart));

function hexTokensIn(stylesheetPart: string): Map<string, string> {
  const hexByToken = new Map<string, string>();
  for (const declaration of stylesheetPart.matchAll(/(--[a-z0-9-]+):\s*(#[0-9a-f]{6});/g)) {
    hexByToken.set(declaration[1]!, declaration[2]!);
  }
  return hexByToken;
}

/** Extracts the CSS declarations inside a selector block for a given theme in
 * either the Daylight (top-level) or Night (`prefers-color-scheme: dark`) slice
 * of themes.css, merged over the base default palette. */
function themePalette(themeID: "observatory" | "atelier" | "storybook", appearance: "light" | "dark"): Map<string, string> {
  const base = new Map(appearance === "light" ? baseLightPalette : baseDarkPalette);
  const selectorPattern =
    themeID === "observatory"
      ? /:root,\s*:root\[data-style="observatory"\]\s*\{([^}]*)\}/g
      : new RegExp(`:root\\[data-style="${themeID}"\\]\\s*\\{([^}]*)\\}`, "g");
  const matches = [...themesStylesheet.matchAll(selectorPattern)];
  assert.equal(matches.length, 2, `themes.css must declare both light and dark blocks for ${themeID}`);
  const blockBody = appearance === "light" ? matches[0]![1]! : matches[1]![1]!;
  for (const [token, hex] of hexTokensIn(blockBody)) {
    base.set(token, hex);
  }
  return base;
}

function relativeLuminance(hexColour: string): number {
  const linearChannels = [1, 3, 5].map((channelStart) => {
    const channel = parseInt(hexColour.slice(channelStart, channelStart + 2), 16) / 255;
    return channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * linearChannels[0]! + 0.7152 * linearChannels[1]! + 0.0722 * linearChannels[2]!;
}

function contrastRatio(firstHexColour: string, secondHexColour: string): number {
  const luminances = [relativeLuminance(firstHexColour), relativeLuminance(secondHexColour)];
  return (Math.max(...luminances) + 0.05) / (Math.min(...luminances) + 0.05);
}

function pairsBelowMinimum(palette: Map<string, string>): string[] {
  const failingPairs: string[] = [];
  const checkedPairs: Array<[string, string]> = [
    ["--accent-ink", "--accent"],
    ["--ink", "--bubble-user"],
    ["--ink", "--accent-soft"],
    ["--ink-2", "--accent-soft"],
    ["--accent-text", "--accent-soft"],
    ["--warm", "--warm-soft"],
  ];
  for (const textToken of TEXT_TOKENS) {
    for (const groundToken of GROUND_TOKENS) {
      checkedPairs.push([textToken, groundToken]);
    }
  }
  for (const [textToken, groundToken] of checkedPairs) {
    const textHex = palette.get(textToken);
    const groundHex = palette.get(groundToken);
    assert.ok(textHex && groundHex, `${textToken} and ${groundToken} must both be hex tokens`);
    const ratio = contrastRatio(textHex, groundHex);
    if (ratio < MINIMUM_TEXT_CONTRAST) {
      failingPairs.push(`${textToken} on ${groundToken}: ${ratio.toFixed(2)}`);
    }
  }
  return failingPairs;
}

test("should_keep_every_text_colour_readable_on_every_ground_in_all_six_theme_palettes", () => {
  for (const themeID of ["observatory", "atelier", "storybook"] as const) {
    for (const appearance of ["light", "dark"] as const) {
      assert.deepEqual(
        pairsBelowMinimum(themePalette(themeID, appearance)),
        [],
        `${themeID} (${appearance}) must keep >= 4.5:1 contrast across every text/ground pair`,
      );
    }
  }
});

test("should_report_the_icon_violet_as_too_weak_for_text_on_the_dark_ground", () => {
  // The reason dark appearance has its own lifted accent.
  const iconVioletOnDarkGround = contrastRatio(baseLightPalette.get("--accent")!, baseDarkPalette.get("--ground")!);
  assert.ok(iconVioletOnDarkGround < MINIMUM_TEXT_CONTRAST);
});

test("should_measure_the_extremes_of_contrast_as_one_and_twenty_one", () => {
  assert.equal(contrastRatio("#777777", "#777777"), 1);
  assert.ok(Math.abs(contrastRatio("#000000", "#ffffff") - 21) < 0.001);
});
