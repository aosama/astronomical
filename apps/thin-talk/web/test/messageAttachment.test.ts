import assert from "node:assert/strict";
import { test } from "node:test";
import {
  formatFileAttachmentPromptContext,
  MAX_INLINE_ATTACHMENT_CHARACTERS,
  MessageAttachment,
  persistPendingAttachments,
  sliceInlineTextAtLineBoundary,
} from "../src/chat/MessageAttachment";
import type { SessionBridge } from "../src/bridge/SessionBridge";

function bridgeAnsweringWrites(writeOutcome: string | "throws", writes: string[] = []): SessionBridge {
  return {
    useWorkFolderTool: async (_toolName: string, toolArguments: Record<string, unknown>) => {
      writes.push(String(toolArguments["path"]));
      if (writeOutcome === "throws") {
        throw new Error("host gone");
      }
      return { outcome: writeOutcome };
    },
    storeGeneratedImage: async () => ({ imageName: "11111111-2222-3333-4444-555555555555.png" }),
  } as unknown as SessionBridge;
}

test("should_inline_file_text_in_a_named_block_and_fall_back_to_a_reference_for_old_attachments", () => {
  const inlineAttachment = new MessageAttachment({
    id: "a",
    kind: "file",
    label: 'report "v2".pdf',
    inlineText: "Revenue rose 4%.",
    handedOverPath: "~/Documents/report.pdf",
  });
  const legacyAttachment = new MessageAttachment({ id: "b", kind: "file", label: "notes.md", workFolderPath: "attachments/notes.md" });
  const imageAttachment = new MessageAttachment({ id: "c", kind: "image", label: "cat.png", storedImageName: "x.png" });

  const promptContext = formatFileAttachmentPromptContext([inlineAttachment, legacyAttachment, imageAttachment]);

  assert.match(promptContext, /<attached_file name="report _v2_.pdf">\nRevenue rose 4%\.\n<\/attached_file>/);
  assert.doesNotMatch(promptContext, /~\/Documents\/report\.pdf/, "a complete inline file does not expose a path to open");
  assert.match(promptContext, /use the read tool to inspect them\):\n- attachments\/notes\.md/);
  assert.doesNotMatch(promptContext, /cat\.png/, "images travel as image parts, not prompt text");
  assert.equal(formatFileAttachmentPromptContext([]), "");
});

test("should_instruct_reading_remaining_lines_for_truncated_files_and_report_when_tools_are_off", () => {
  const truncatedWithWorkFolderCopy = new MessageAttachment({
    id: "a",
    kind: "file",
    label: "book.pdf",
    inlineText: "Chapter 1",
    isInlineTextTruncated: true,
    workFolderPath: "attachments/book.pdf.txt",
    inlineLineCount: 800,
    totalLineCount: 6400,
  });
  const truncatedHandedOver = new MessageAttachment({
    id: "b",
    kind: "file",
    label: "roswell.pdf",
    inlineText: "Introduction",
    isInlineTextTruncated: true,
    handedOverPath: "~/Downloads/roswell.pdf",
    inlineLineCount: 600,
    totalLineCount: 6000,
  });
  const truncatedWithoutCopy = new MessageAttachment({ id: "c", kind: "file", label: "paper.pdf", inlineText: "start", isInlineTextTruncated: true });

  const workFolderPrompt = formatFileAttachmentPromptContext([truncatedWithWorkFolderCopy], { offersFileTools: true });
  assert.match(workFolderPrompt, /INCOMPLETE FILE: Only lines 1-800 of 6400 \(13%\)/);
  assert.match(workFolderPrompt, /read\(path="attachments\/book\.pdf\.txt", offset=801\)/);
  assert.match(workFolderPrompt, /until you reach line 6400 BEFORE summarizing/);

  const handedOverPrompt = formatFileAttachmentPromptContext([truncatedHandedOver], { offersFileTools: true });
  assert.match(handedOverPrompt, /read\(path="~\/Downloads\/roswell\.pdf", offset=601\)/);
  assert.match(handedOverPrompt, /Do NOT summarize only this excerpt/);

  // Negative: when file tools are disabled, tell the model honestly not to summarize as complete.
  const toolsOffPrompt = formatFileAttachmentPromptContext([truncatedHandedOver], { offersFileTools: false });
  assert.match(toolsOffPrompt, /File tools are currently turned off/);
  assert.doesNotMatch(toolsOffPrompt, /read\(path=/);

  const noCopyPrompt = formatFileAttachmentPromptContext([truncatedWithoutCopy], { offersFileTools: true });
  assert.match(noCopyPrompt, /No full copy path is available/);
  assert.doesNotMatch(noCopyPrompt, /work folder/);
});

test("should_slice_inline_text_at_newline_boundaries_and_handle_single_long_lines", () => {
  const shortText = "line 1\nline 2\nline 3";
  assert.deepEqual(sliceInlineTextAtLineBoundary(shortText, 100), {
    inlineText: shortText,
    inlineLineCount: 3,
    totalLineCount: 3,
    totalCharacterCount: shortText.length,
    isTruncated: false,
  });

  const multiLine = "aaaa\nbbbb\ncccc\ndddd\neeee";
  const snapped = sliceInlineTextAtLineBoundary(multiLine, 12);
  assert.equal(snapped.inlineText, "aaaa\nbbbb");
  assert.equal(snapped.inlineLineCount, 2);
  assert.equal(snapped.totalLineCount, 5);
  assert.equal(snapped.isTruncated, true);

  // Edge: a single enormous line with no newline slices cleanly at the character cap.
  const singleLine = "x".repeat(50);
  const slicedSingle = sliceInlineTextAtLineBoundary(singleLine, 20);
  assert.equal(slicedSingle.inlineText.length, 20);
  assert.equal(slicedSingle.inlineLineCount, 1);
  assert.equal(slicedSingle.totalLineCount, 1);
  assert.equal(slicedSingle.isTruncated, true);
});

test("should_round_trip_inline_text_and_drop_file_entries_with_neither_text_nor_safe_path", () => {
  const original = new MessageAttachment({
    id: "a",
    kind: "file",
    label: "paper.pdf",
    inlineText: "Abstract.",
    isInlineTextTruncated: true,
    handedOverPath: "~/Downloads/paper.pdf",
    inlineLineCount: 40,
    totalLineCount: 400,
    totalCharacterCount: 95_000,
  });
  const reloaded = MessageAttachment.fromPlain(original.toPlain());
  assert.equal(reloaded?.inlineText, "Abstract.");
  assert.equal(reloaded?.isInlineTextTruncated, true);
  assert.equal(reloaded?.workFolderPath, null);
  assert.equal(reloaded?.handedOverPath, "~/Downloads/paper.pdf");
  assert.equal(reloaded?.inlineLineCount, 40);
  assert.equal(reloaded?.totalLineCount, 400);
  assert.equal(reloaded?.totalCharacterCount, 95_000);

  // Negative: nothing a model could read, or an unsafe path with no text.
  assert.equal(MessageAttachment.fromPlain({ id: "b", kind: "file", label: "x.txt" }), null);
  assert.equal(MessageAttachment.fromPlain({ id: "c", kind: "file", label: "x.txt", workFolderPath: "../secrets.txt" }), null);
  // Edge: unsafe workFolderPath / handedOverPath are dropped while readable inline text keeps the entry.
  const unsafePathWithText = MessageAttachment.fromPlain({
    id: "d",
    kind: "file",
    label: "x.txt",
    workFolderPath: "/etc/passwd",
    handedOverPath: "~/Downloads/../.ssh/id_rsa",
    inlineText: "hi",
  });
  assert.equal(unsafePathWithText?.workFolderPath, null);
  assert.equal(unsafePathWithText?.handedOverPath, null);
  assert.equal(unsafePathWithText?.inlineText, "hi");
  // Edge: an oversized saved text is capped and marked truncated.
  const oversized = MessageAttachment.fromPlain({ id: "e", kind: "file", label: "x.txt", inlineText: "x".repeat(MAX_INLINE_ATTACHMENT_CHARACTERS + 5) });
  assert.equal(oversized?.inlineText?.length, MAX_INLINE_ATTACHMENT_CHARACTERS);
  assert.equal(oversized?.isInlineTextTruncated, true);
});

test("should_keep_the_work_folder_path_only_when_the_copy_was_saved_and_never_fail_the_send", async () => {
  const pendingFile = {
    id: "f1", kind: "file" as const, label: "notes.md", workFolderPath: "attachments/notes.md", textContent: "# Notes", byteCount: 7,
  };
  const [savedCopy] = await persistPendingAttachments([pendingFile], bridgeAnsweringWrites("done"), "conversation");
  assert.equal(savedCopy?.workFolderPath, "attachments/notes.md");
  assert.equal(savedCopy?.inlineText, "# Notes");

  const [refusedCopy] = await persistPendingAttachments([pendingFile], bridgeAnsweringWrites("unavailable"), "conversation");
  assert.equal(refusedCopy?.workFolderPath, null, "a refused copy is not referenced");
  assert.equal(refusedCopy?.inlineText, "# Notes");

  const [failedHost] = await persistPendingAttachments([pendingFile], bridgeAnsweringWrites("throws"), "conversation");
  assert.equal(failedHost?.inlineText, "# Notes", "a host error does not lose the attachment");

  const writes: string[] = [];
  const readOnlyFile = {
    ...pendingFile,
    workFolderPath: null,
    handedOverPath: "~/Downloads/book.pdf",
    textContent: "x".repeat(MAX_INLINE_ATTACHMENT_CHARACTERS + 1),
    inlineLineCount: 500,
    totalLineCount: 2500,
  };
  const [readOnly] = await persistPendingAttachments([readOnlyFile], bridgeAnsweringWrites("done", writes), "conversation");
  assert.deepEqual(writes, [], "a read-only file is never written");
  assert.equal(readOnly?.isInlineTextTruncated, true);
  assert.equal(readOnly?.handedOverPath, "~/Downloads/book.pdf");
  assert.equal(readOnly?.totalLineCount, 2500);
  assert.equal(readOnly?.inlineText?.length, MAX_INLINE_ATTACHMENT_CHARACTERS);
});

test("should_ignore_trailing_newline_in_line_counts_and_resume_mid_line_cuts_without_skipping", () => {
  const withTrailingNewline = "line 1\nline 2\n";
  const shortSlice = sliceInlineTextAtLineBoundary(withTrailingNewline, 100);
  assert.equal(shortSlice.totalLineCount, 2);
  assert.equal(shortSlice.inlineLineCount, 2);

  // Short line 1 followed by an overlong line 2 forces a mid-line cut on line 2.
  const midLineInput = `hdr\n${"z".repeat(80)}\nline 3`;
  const midLineSlice = sliceInlineTextAtLineBoundary(midLineInput, 20);
  assert.equal(midLineSlice.isTruncated, true);
  assert.equal(midLineSlice.didCutMidLine, true);
  assert.equal(midLineSlice.inlineLineCount, 2);
  assert.equal(midLineSlice.totalLineCount, 3);

  const attachment = new MessageAttachment({
    id: "mid",
    kind: "file",
    label: "wide.txt",
    workFolderPath: "attachments/wide.txt",
    inlineText: midLineSlice.inlineText,
    isInlineTextTruncated: true,
    isInlineCutMidLine: true,
    inlineLineCount: midLineSlice.inlineLineCount,
    totalLineCount: midLineSlice.totalLineCount,
  });
  const prompt = formatFileAttachmentPromptContext([attachment], { offersFileTools: true });
  assert.match(prompt, /offset=2\)/, "mid-line cut on line 2 must resume at offset=2 instead of skipping to line 3");
});
