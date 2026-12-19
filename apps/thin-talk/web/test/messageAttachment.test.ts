import assert from "node:assert/strict";
import { test } from "node:test";
import {
  formatFileAttachmentPromptContext,
  MAX_INLINE_ATTACHMENT_CHARACTERS,
  MessageAttachment,
  persistPendingAttachments,
} from "../src/MessageAttachment";
import type { SessionBridge } from "../src/SessionBridge";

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
  const inlineAttachment = new MessageAttachment({ id: "a", kind: "file", label: 'report "v2".pdf', inlineText: "Revenue rose 4%." });
  const legacyAttachment = new MessageAttachment({ id: "b", kind: "file", label: "notes.md", workFolderPath: "attachments/notes.md" });
  const imageAttachment = new MessageAttachment({ id: "c", kind: "image", label: "cat.png", storedImageName: "x.png" });

  const promptContext = formatFileAttachmentPromptContext([inlineAttachment, legacyAttachment, imageAttachment]);

  assert.match(promptContext, /<attached_file name="report _v2_.pdf">\nRevenue rose 4%\.\n<\/attached_file>/);
  assert.match(promptContext, /use the read tool to inspect them\):\n- attachments\/notes\.md/);
  assert.doesNotMatch(promptContext, /cat\.png/, "images travel as image parts, not prompt text");
  assert.equal(formatFileAttachmentPromptContext([]), "");
});

test("should_note_truncation_and_point_to_the_full_copy_only_when_one_was_saved", () => {
  const truncatedWithCopy = new MessageAttachment({
    id: "a", kind: "file", label: "big.log", inlineText: "start", isInlineTextTruncated: true, workFolderPath: "attachments/big.log",
  });
  const truncatedWithoutCopy = new MessageAttachment({ id: "b", kind: "file", label: "paper.pdf", inlineText: "start", isInlineTextTruncated: true });

  assert.match(formatFileAttachmentPromptContext([truncatedWithCopy]), /Only the beginning of this file is shown\. The full file is at attachments\/big\.log/);
  assert.match(formatFileAttachmentPromptContext([truncatedWithoutCopy]), /Only the beginning of this file is shown\.\]/);
  assert.doesNotMatch(formatFileAttachmentPromptContext([truncatedWithoutCopy]), /work folder/);
});

test("should_round_trip_inline_text_and_drop_file_entries_with_neither_text_nor_safe_path", () => {
  const original = new MessageAttachment({ id: "a", kind: "file", label: "paper.pdf", inlineText: "Abstract.", isInlineTextTruncated: true });
  const reloaded = MessageAttachment.fromPlain(original.toPlain());
  assert.equal(reloaded?.inlineText, "Abstract.");
  assert.equal(reloaded?.isInlineTextTruncated, true);
  assert.equal(reloaded?.workFolderPath, null);

  // Negative: nothing a model could read, or an unsafe path with no text.
  assert.equal(MessageAttachment.fromPlain({ id: "b", kind: "file", label: "x.txt" }), null);
  assert.equal(MessageAttachment.fromPlain({ id: "c", kind: "file", label: "x.txt", workFolderPath: "../secrets.txt" }), null);
  // Edge: an unsafe path is dropped but readable inline text keeps the entry.
  const unsafePathWithText = MessageAttachment.fromPlain({ id: "d", kind: "file", label: "x.txt", workFolderPath: "/etc/passwd", inlineText: "hi" });
  assert.equal(unsafePathWithText?.workFolderPath, null);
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
  const readOnlyFile = { ...pendingFile, workFolderPath: null, textContent: "x".repeat(MAX_INLINE_ATTACHMENT_CHARACTERS + 1) };
  const [readOnly] = await persistPendingAttachments([readOnlyFile], bridgeAnsweringWrites("done", writes), "conversation");
  assert.deepEqual(writes, [], "a read-only file is never written");
  assert.equal(readOnly?.isInlineTextTruncated, true);
  assert.equal(readOnly?.inlineText?.length, MAX_INLINE_ATTACHMENT_CHARACTERS);
});
