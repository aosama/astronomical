import assert from "node:assert/strict";
import { test } from "node:test";
import { MAX_INLINE_ATTACHMENT_CHARACTERS } from "../src/chat/MessageAttachment";
import type { SessionBridge } from "../src/bridge/SessionBridge";
import { fileNameOfPath, readHandedOverFile } from "../src/workfolder/HandedOverFileReader";

type ReadCall = Record<string, unknown>;

function bridgeAnsweringReads(answers: Array<Record<string, string>>, calls: ReadCall[] = []): SessionBridge {
  return {
    useWorkFolderTool: async (toolName: string, toolArguments: Record<string, unknown>) => {
      assert.equal(toolName, "read");
      calls.push(toolArguments);
      return answers.shift() ?? { outcome: "failed", reason: "no more pages" };
    },
  } as unknown as SessionBridge;
}

test("should_page_through_the_hosts_read_and_strip_its_continue_notes", async () => {
  const calls: ReadCall[] = [];
  const bridge = bridgeAnsweringReads(
    [
      { outcome: "done", text: "Page one words\n\n[Showing lines 1-200 of 400 (50%). 200 lines remain — call read with offset=201 to continue until line 400.]" },
      { outcome: "done", text: "Page two words" },
    ],
    calls,
  );

  const content = await readHandedOverFile(bridge, "conversation", "~/Downloads/paper.pdf");

  assert.deepEqual(content, {
    kind: "text",
    fileName: "paper.pdf",
    text: "Page one words\nPage two words",
    isTruncated: false,
    inlineLineCount: 2,
    totalLineCount: 400,
  });
  assert.deepEqual(calls, [{ path: "~/Downloads/paper.pdf" }, { path: "~/Downloads/paper.pdf", offset: 201 }]);
});

test("should_stop_at_the_inline_cap_and_mark_the_text_truncated", async () => {
  const longPage = "x".repeat(MAX_INLINE_ATTACHMENT_CHARACTERS);
  const bridge = bridgeAnsweringReads([
    { outcome: "done", text: `${longPage}\n\n[Showing lines 1-9 of 99. Use offset=10 to continue.]` },
    { outcome: "done", text: "never read" },
  ]);
  const content = await readHandedOverFile(bridge, "conversation", "~/big.txt");
  assert.equal(content.kind, "text");
  if (content.kind === "text") {
    assert.equal(content.text.length, MAX_INLINE_ATTACHMENT_CHARACTERS);
    assert.equal(content.isTruncated, true);
    assert.equal(content.totalLineCount, 99);
  }

  // Edge: one enormous line is cut by the host; the note goes, the cut is reported.
  const longLine = await readHandedOverFile(
    bridgeAnsweringReads([{ outcome: "done", text: "minified\n\n[Line 1 is longer than 60 KB; this is its beginning. Use bash to see the rest of it.]" }]),
    "conversation",
    "~/bundle.js",
  );
  assert.deepEqual(longLine, {
    kind: "text",
    fileName: "bundle.js",
    text: "minified",
    isTruncated: true,
    didCutMidLine: true,
    inlineLineCount: 1,
    totalLineCount: null,
  });
});

test("should_return_a_picture_as_image_bytes_and_report_failures_and_empty_text", async () => {
  const picture = await readHandedOverFile(
    bridgeAnsweringReads([{ outcome: "done", text: "The picture is attached.", imageBase64: "AAAA", imageMimeType: "image/jpeg" }]),
    "conversation",
    "~/Pictures/cat.jpg",
  );
  assert.deepEqual(picture, { kind: "image", fileName: "cat.jpg", base64: "AAAA", mimeType: "image/jpeg" });

  const refused = await readHandedOverFile(
    bridgeAnsweringReads([{ outcome: "failed", reason: "the file is over 20 MB" }]),
    "conversation",
    "~/huge.bin",
  );
  assert.deepEqual(refused, { kind: "failed", fileName: "huge.bin", reason: "the file is over 20 MB" });

  const blank = await readHandedOverFile(bridgeAnsweringReads([{ outcome: "done", text: "  \n " }]), "conversation", "~/scan.pdf");
  assert.deepEqual(blank, { kind: "failed", fileName: "scan.pdf", reason: "it has no readable text" });

  assert.equal(fileNameOfPath("~/Downloads/2608.16157v1.pdf"), "2608.16157v1.pdf");
  assert.equal(fileNameOfPath("plain.txt"), "plain.txt");

  // Edge: a blank line at the end of page 1 is preserved when joined with page 2.
  const joined = await readHandedOverFile(
    bridgeAnsweringReads([
      { outcome: "done", text: "Line one\n\n\n[Showing lines 1-2 of 3 (67%). 1 lines remain — call read with offset=3 to continue until line 3.]" },
      { outcome: "done", text: "Line three" },
    ]),
    "conversation",
    "~/Downloads/notes.txt",
  );
  assert.equal(joined.kind, "text");
  if (joined.kind === "text") {
    assert.equal(joined.text, "Line one\n\nLine three");
  }
});
