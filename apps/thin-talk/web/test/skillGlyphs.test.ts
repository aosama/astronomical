import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { SkillCardKind } from "../src/astro/SkillCard";
import { SKILL_GLYPH_PATHS, WORK_FOLDER_GLYPH_PATH } from "../src/astro/SkillGlyphs";

/**
 * Each skill has one glyph: the composer's launcher for a skill must draw the
 * same picture as that skill's idea on Astro's home, or a picture would mean
 * "attach a photo" in one place and "make a picture" in another.
 */
function launcherGlyphPath(skill: string): string {
  const indexPath = process.env["THINTALK_INDEX_HTML"];
  assert.ok(indexPath, "THINTALK_INDEX_HTML must point at the real index.html");
  const pageMarkup = readFileSync(indexPath, "utf8");
  const launcherPattern = new RegExp(`data-skill="${skill}"[^>]*>\\s*<svg[^>]*><path d="([^"]+)"`);
  const launcherMatch = launcherPattern.exec(pageMarkup);
  assert.ok(launcherMatch, `the composer should have a ${skill} launcher drawn with one path`);
  return launcherMatch[1] as string;
}

test("should_draw_each_composer_launcher_with_its_skill_cards_glyph", () => {
  for (const skill of [SkillCardKind.LOOK, SkillCardKind.READ]) {
    assert.equal(launcherGlyphPath(skill), SKILL_GLYPH_PATHS[skill], `${skill} must look the same in both places`);
  }
  const indexPath = process.env["THINTALK_INDEX_HTML"];
  assert.ok(indexPath, "THINTALK_INDEX_HTML must point at the real index.html");
  assert.doesNotMatch(readFileSync(indexPath, "utf8"), /data-skill="pictures"/, "the composer does not render a Draw button");
});

test("should_draw_homes_folder_idea_with_the_work_folder_buttons_glyph", () => {
  const indexPath = process.env["THINTALK_INDEX_HTML"];
  assert.ok(indexPath, "THINTALK_INDEX_HTML must point at the real index.html");
  const buttonMatch = /id="composer-work-folder"[^>]*>\s*<svg[^>]*><path d="([^"]+)"/.exec(readFileSync(indexPath, "utf8"));
  assert.ok(buttonMatch, "the composer should have a work folder button drawn with one path");
  assert.equal(buttonMatch[1], WORK_FOLDER_GLYPH_PATH);
});

test("should_give_every_skill_a_different_glyph", () => {
  const glyphPaths = [...Object.values(SKILL_GLYPH_PATHS), WORK_FOLDER_GLYPH_PATH];
  assert.equal(new Set(glyphPaths).size, glyphPaths.length);
});
