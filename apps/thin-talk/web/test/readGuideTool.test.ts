import assert from "node:assert/strict";
import { test } from "node:test";
import { ReadGuideTool } from "../src/groundcontrol/ReadGuideTool";
import { GUIDE_FILES, guideAnswer, scriptedGuide } from "./support/scriptedGuide";

test("should_return_a_guide_file_and_name_the_files_when_one_is_unknown", async () => {
  const { guide } = scriptedGuide([guideAnswer()]);
  const readGuide = new ReadGuideTool(guide);
  assert.equal(await readGuide.execute({ file: "references/troubleshooting.md" }), GUIDE_FILES[1]?.text);
  await assert.rejects(readGuide.execute({ file: "references/nowhere.md" }), /nowhere\.md.*SKILL\.md, references\/troubleshooting\.md/);
  await assert.rejects(readGuide.execute({}), /Its files are/);
});
