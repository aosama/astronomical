import assert from "node:assert/strict";
import { test } from "node:test";
import { DAEMON_BASE_URL } from "./support/scriptedChatFetch";
import { GUIDE_FILES, guideAnswer, scriptedGuide } from "./support/scriptedGuide";

test("should_read_the_guide_once_and_find_a_file_by_its_path", async () => {
  const { guide, requestedURLs } = scriptedGuide([guideAnswer()]);
  assert.equal(await guide.fileText("references/troubleshooting.md"), GUIDE_FILES[1]?.text);
  assert.equal(await guide.fileText("./SKILL.md"), GUIDE_FILES[0]?.text);
  assert.equal(await guide.fileText("references/unknown.md"), null);
  assert.deepEqual(requestedURLs, [`${DAEMON_BASE_URL}/v1/skill`]);
});

test("should_try_the_guide_again_after_a_failed_read", async () => {
  const { guide, requestedURLs } = scriptedGuide([new Response("", { status: 503 }), guideAnswer()]);
  await assert.rejects(guide.files(), /503/);
  assert.equal((await guide.files()).length, 2);
  assert.equal(requestedURLs.length, 2);
});

test("should_refuse_a_guide_answer_without_files_and_skip_malformed_entries", async () => {
  const { guide: emptyGuide } = scriptedGuide([new Response(JSON.stringify({}), { status: 200 })]);
  await assert.rejects(emptyGuide.files(), /no files/);
  const { guide: mixedGuide } = scriptedGuide([new Response(JSON.stringify({ files: [{ path: 4 }, null, GUIDE_FILES[0]] }), { status: 200 })]);
  assert.deepEqual(await mixedGuide.files(), [GUIDE_FILES[0]]);
});
