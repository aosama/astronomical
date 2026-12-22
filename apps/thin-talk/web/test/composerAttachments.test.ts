import assert from "node:assert/strict";
import { test } from "node:test";
import { classifyAttachmentFile, sanitizeAttachmentWorkFolderPath } from "../src/composer/AttachmentFileClassifier";
import {
  computeDownscaledDimensions,
  MAX_ATTACHMENT_IMAGE_DIMENSION_PX,
  prepareImageAttachment,
} from "../src/composer/ImageAttachmentScaler";
import { waitFor } from "./support/dom";
import { bootJourney, waitUntilReady } from "./support/journey";

const TINY_PNG_BYTES = Uint8Array.from(
  atob("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="),
  (character) => character.charCodeAt(0),
);

function makeTestFile(name: string, type: string, content: Uint8Array | string): File {
  return new File([content], name, { type });
}

test("should_classify_supported_and_unsupported_files_and_downscale_large_images", async () => {
  // Positive: image and text/code files pass.
  assert.deepEqual(classifyAttachmentFile({ name: "photo.png", type: "image/png", size: 2048 }), { ok: true, kind: "image" });
  assert.deepEqual(classifyAttachmentFile({ name: "notes.md", type: "text/markdown", size: 512 }), { ok: true, kind: "file" });
  assert.deepEqual(classifyAttachmentFile({ name: "script.py", type: "", size: 120 }), { ok: true, kind: "file" });

  // Negative: unsupported binary types and oversized files are refused with a clear reason.
  const zipCheck = classifyAttachmentFile({ name: "archive.zip", type: "application/zip", size: 1024 });
  assert.equal(zipCheck.ok, false);
  assert.match(zipCheck.ok ? "" : zipCheck.reason, /isn't a supported attachment type/);

  const hugeImage = classifyAttachmentFile({ name: "raw.png", type: "image/png", size: 12 * 1024 * 1024 });
  assert.equal(hugeImage.ok, false);
  assert.match(hugeImage.ok ? "" : hugeImage.reason, /larger than 10 MB/);

  const hugeText = classifyAttachmentFile({ name: "dump.log", type: "text/plain", size: 12 * 1024 * 1024 });
  assert.equal(hugeText.ok, false);
  assert.match(hugeText.ok ? "" : hugeText.reason, /larger than 10 MB/);

  // Edge: path traversal is stripped from work-folder attachment names.
  assert.equal(sanitizeAttachmentWorkFolderPath("../../etc/passwd.txt"), "attachments/passwd.txt");

  // Edge: large images are downscaled proportionally while small images stay unchanged.
  assert.deepEqual(computeDownscaledDimensions(4000, 2000), {
    width: MAX_ATTACHMENT_IMAGE_DIMENSION_PX,
    height: Math.round(MAX_ATTACHMENT_IMAGE_DIMENSION_PX / 2),
    wasScaled: true,
  });
  assert.deepEqual(computeDownscaledDimensions(800, 600), { width: 800, height: 600, wasScaled: false });

  // Edge: prepareImageAttachment downscales via injected decoder when dimensions exceed the cap.
  let drawnSize: { width: number; height: number; mimeType: string } | null = null;
  const prepared = await prepareImageAttachment(makeTestFile("huge.png", "image/png", TINY_PNG_BYTES), async () => ({
    width: 3136,
    height: 1568,
    drawToDataURL: (width, height, mimeType) => {
      drawnSize = { width, height, mimeType };
      return "data:image/jpeg;base64,AA==";
    },
  }));
  assert.equal(prepared.kind, "image");
  assert.deepEqual(drawnSize, { width: 1568, height: 784, mimeType: "image/jpeg" });
  if (prepared.kind === "image") {
    assert.equal(prepared.mimeType, "image/jpeg");
    assert.equal(prepared.base64, "AA==");
  }

  // Edge: images picked from macOS WKWebView with an empty File.type infer MIME from filename.
  let observedDataURLPrefix = "";
  const preparedEmptyMimePng = await prepareImageAttachment(makeTestFile("capture.png", "", TINY_PNG_BYTES), async (dataURL) => {
    observedDataURLPrefix = dataURL.slice(0, 22);
    return {
      width: 64,
      height: 64,
      drawToDataURL: () => "data:image/png;base64,AA==",
    };
  });
  assert.equal(observedDataURLPrefix, "data:image/png;base64,");
  assert.equal(preparedEmptyMimePng.kind, "image");
  if (preparedEmptyMimePng.kind === "image") {
    assert.equal(preparedEmptyMimePng.mimeType, "image/png");
  }

  // Positive: macOS/iOS HEIC photos are accepted and transcoded to JPEG.
  assert.deepEqual(classifyAttachmentFile({ name: "IMG_1024.HEIC", type: "", size: 4096 }), { ok: true, kind: "image" });
  const preparedHeic = await prepareImageAttachment(makeTestFile("IMG_1024.HEIC", "", TINY_PNG_BYTES), async () => ({
    width: 800,
    height: 600,
    drawToDataURL: (_width, _height, mimeType) => `data:${mimeType};base64,BB==`,
  }));
  assert.equal(preparedHeic.kind, "image");
  if (preparedHeic.kind === "image") {
    assert.equal(preparedHeic.mimeType, "image/jpeg");
    assert.equal(preparedHeic.base64, "BB==");
  }

  // Negative: corrupt PNG/JPEG decode errors are surfaced rather than silently swallowed.
  await assert.rejects(
    prepareImageAttachment(makeTestFile("corrupt.png", "image/png", TINY_PNG_BYTES), async () => {
      throw new Error("image decode failed");
    }),
    /Could not decode “corrupt\.png”/,
  );
});

test("should_refuse_image_on_text_only_model_switch_to_vision_send_image_url_and_reload", async () => {
  const textModel = {
    id: "text-only-model",
    input_modalities: ["text"],
    supported_endpoints: ["/v1/chat/completions"],
    supports_tool_calls: true,
  };
  const visionModel = {
    id: "vision-model",
    input_modalities: ["text", "image"],
    supported_endpoints: ["/v1/chat/completions"],
    supports_tool_calls: true,
  };
  const journey = bootJourney(undefined, { models: [textModel, visionModel] });
  await waitUntilReady();

  // Negative: attaching an image while text-only model is selected is refused up front with a Switch button.
  const fileInput = document.querySelector<HTMLInputElement>('[data-testid="composer-file-input"]')!;
  const pngFile = makeTestFile("diagram.png", "image/png", TINY_PNG_BYTES);
  Object.defineProperty(fileInput, "files", { value: [pngFile], configurable: true });
  fileInput.dispatchEvent(new window.Event("change", { bubbles: true }));

  await waitFor(() => document.querySelector('[data-testid="attachment-switch-vision"]') !== null, "vision switch button");
  assert.equal(document.querySelectorAll('[data-testid="composer-attachment-chip"]').length, 0);
  assert.match(document.querySelector('[data-testid="composer-attachment-notice"]')?.textContent ?? "", /doesn't support images/);

  // Positive: clicking Switch selects vision-model and automatically attaches the deferred image.
  document.querySelector<HTMLButtonElement>('[data-testid="attachment-switch-vision"]')?.click();
  await waitFor(() => document.querySelectorAll('[data-testid="composer-attachment-chip"]').length === 1, "image chip attached after switch");

  // Send with attached image and verify the request body carries an inline image_url part.
  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  composerField.value = "What is in this image?";
  composerField.dispatchEvent(new window.Event("input", { bubbles: true }));
  document.querySelector<HTMLButtonElement>('[data-testid="composer-send"]')?.click();

  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "turn with image finished");
  const chatRequest = journey.daemon.requests.find((request) => request.url.endsWith("/v1/chat/completions"));
  assert.ok(chatRequest?.body);
  const decodedBody = JSON.parse(chatRequest.body) as { messages: Array<{ role: string; content: unknown }> };
  const userMessageInRequest = decodedBody.messages.find((message) => message.role === "user");
  assert.ok(Array.isArray(userMessageInRequest?.content), "vision request carries multipart content array");
  const contentParts = userMessageInRequest.content as Array<{ type: string; image_url?: { url: string } }>;
  assert.ok(contentParts.some((part) => part.type === "image_url" && part.image_url?.url.startsWith("data:image/png;base64,")));

  // Transcript shows the attachment strip, and reloading the session preserves it.
  assert.equal(document.querySelectorAll('[data-testid="attachment-strip"] img').length, 1);
  bootJourney(journey, { models: [textModel, visionModel] });
  await waitUntilReady();
  await waitFor(() => document.querySelectorAll('[data-testid="attachment-strip"] img').length === 1, "reloaded image attachment");
});

test("should_write_non_image_files_to_work_folder_and_refuse_unsupported_files", async () => {
  const journey = bootJourney();
  await waitUntilReady();

  // Negative: unsupported file via drop shows a clear refusal notice.
  const mainPane = document.getElementById("main")!;
  const unsupportedDrop = new window.Event("drop", { bubbles: true, cancelable: true }) as Event & {
    dataTransfer: { files: File[]; types: string[] };
  };
  unsupportedDrop.dataTransfer = { files: [makeTestFile("app.dmg", "application/octet-stream", "bin")], types: ["Files"] };
  mainPane.dispatchEvent(unsupportedDrop);
  await waitFor(() => document.querySelector('[data-testid="composer-attachment-notice"]')?.hidden === false, "unsupported notice");
  assert.match(document.querySelector('[data-testid="composer-attachment-notice"]')?.textContent ?? "", /isn't a supported attachment type/);

  // Positive: pasting a text file attaches a removable chip, writes to work folder on send, and passes path context to the model.
  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  const pasteEvent = new window.Event("paste", { bubbles: true, cancelable: true }) as Event & {
    clipboardData: { files: File[] };
  };
  pasteEvent.clipboardData = {
    files: [
      makeTestFile("notes.md", "text/markdown", "# Sprint notes\nShip attachments."),
      makeTestFile("notes.md", "text/markdown", "# Second notes"),
    ],
  };
  composerField.dispatchEvent(pasteEvent);

  await waitFor(() => document.querySelectorAll('[data-testid="composer-attachment-chip"]').length === 2, "two file chips attached");
  composerField.value = "Summarize the notes";
  composerField.dispatchEvent(new window.Event("input", { bubbles: true }));
  document.querySelector<HTMLButtonElement>('[data-testid="composer-send"]')?.click();

  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "turn with file finished");
  const writePaths = journey.host.receivedRequests
    .filter((request) => request.op === "useWorkFolderTool" && (request.payload as Record<string, unknown>)?.["toolName"] === "write")
    .map((request) => ((request.payload as Record<string, unknown>)["arguments"] as Record<string, unknown>)["path"]);
  assert.deepEqual(writePaths, ["attachments/notes.md", "attachments/notes-2.md"]);
  // The fake host, like a sandboxed build, keeps no work folder: the copies
  // are refused, yet the words still reach the model inline.
  const chatRequest = journey.daemon.requests.find((request) => request.url.endsWith("/v1/chat/completions"));
  assert.match(chatRequest?.body ?? "", /<attached_file name=\\"notes.md\\">/);
  assert.match(chatRequest?.body ?? "", /# Sprint notes/);
  assert.match(chatRequest?.body ?? "", /# Second notes/);
  assert.doesNotMatch(chatRequest?.body ?? "", /use the read tool/, "no reference to a copy that was never saved");
  assert.match(document.querySelector('[data-testid="attachment-strip"]')?.textContent ?? "", /notes\.md/);
  assert.equal(document.querySelector('[data-testid="attachment-badge"]')?.textContent, "2 files");
});

test("should_attach_a_pdf_with_the_paperclip_by_extracting_its_words_and_explain_an_unreadable_one", async () => {
  const journey = bootJourney();
  journey.host.workFolderWriteOutcome = "done";
  await waitUntilReady();
  const fileInput = document.querySelector<HTMLInputElement>('[data-testid="composer-file-input"]')!;

  // Negative: a scanned PDF with no text layer is refused with the host's reason.
  journey.host.extractedDocumentAnswer = { outcome: "failed", reason: "“scan.pdf” has no readable text." };
  Object.defineProperty(fileInput, "files", { value: [makeTestFile("scan.pdf", "application/pdf", "%PDF-1.4")], configurable: true });
  fileInput.dispatchEvent(new window.Event("change", { bubbles: true }));
  await waitFor(() => /has no readable text/.test(document.querySelector('[data-testid="composer-attachment-notice"]')?.textContent ?? ""), "unreadable notice");
  assert.equal(document.querySelectorAll('[data-testid="composer-attachment-chip"]').length, 0);

  // Positive: a text PDF becomes a chip, and its words (not its bytes) are sent.
  journey.host.extractedDocumentAnswer = { outcome: "done", text: "Section 1. Mixture-of-experts layers stream cold experts from SSD." };
  Object.defineProperty(fileInput, "files", { value: [makeTestFile("paper.pdf", "application/pdf", "%PDF-1.7 binary")], configurable: true });
  fileInput.dispatchEvent(new window.Event("change", { bubbles: true }));
  await waitFor(() => document.querySelectorAll('[data-testid="composer-attachment-chip"]').length === 1, "pdf chip attached");
  const extractRequest = journey.host.receivedRequests.filter((request) => request.op === "extractDocumentText").pop();
  assert.equal((extractRequest?.payload as Record<string, unknown>)["fileName"], "paper.pdf");
  assert.equal((extractRequest?.payload as Record<string, unknown>)["base64"], btoa("%PDF-1.7 binary"));

  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  composerField.value = "Summarise this";
  composerField.dispatchEvent(new window.Event("input", { bubbles: true }));
  document.querySelector<HTMLButtonElement>('[data-testid="composer-send"]')?.click();
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "turn with pdf finished");
  const chatRequest = journey.daemon.requests.find((request) => request.url.endsWith("/v1/chat/completions"));
  assert.match(chatRequest?.body ?? "", /<attached_file name=\\"paper.pdf\\">/);
  assert.match(chatRequest?.body ?? "", /stream cold experts from SSD/);
  const writes = journey.host.receivedRequests.filter((request) => request.op === "useWorkFolderTool");
  assert.equal(writes.length, 0, "a short extracted document travels inline without cluttering the work folder");
});

test("should_save_full_extracted_text_for_a_long_pdf_and_instruct_the_model_to_read_the_rest", async () => {
  const journey = bootJourney(undefined, {
    models: [{ id: "tool-model", supports_tool_calls: true, supported_endpoints: ["/v1/chat/completions"] }],
  });
  journey.host.workFolderWriteOutcome = "done";
  await waitUntilReady();

  const fullBookText = Array.from({ length: 2_000 }, (_unused, lineIndex) => `Chapter line ${lineIndex + 1} with detailed narrative content.`).join("\n");
  journey.host.extractedDocumentAnswer = { outcome: "done", text: fullBookText };
  const fileInput = document.querySelector<HTMLInputElement>('[data-testid="composer-file-input"]')!;
  Object.defineProperty(fileInput, "files", { value: [makeTestFile("roswell.pdf", "application/pdf", "%PDF-1.7")], configurable: true });
  fileInput.dispatchEvent(new window.Event("change", { bubbles: true }));
  await waitFor(() => document.querySelectorAll('[data-testid="composer-attachment-chip"]').length === 1, "long pdf chip attached");

  const composerField = document.querySelector<HTMLTextAreaElement>("#composer-input")!;
  composerField.value = "Summarise this book";
  composerField.dispatchEvent(new window.Event("input", { bubbles: true }));
  document.querySelector<HTMLButtonElement>('[data-testid="composer-send"]')?.click();
  await waitFor(() => document.querySelectorAll("#transcript article.message").length === 2, "turn with long pdf finished");

  const writeRequests = journey.host.receivedRequests.filter(
    (request) => request.op === "useWorkFolderTool" && (request.payload as Record<string, unknown>)["toolName"] === "write",
  );
  assert.equal(writeRequests.length, 1, "a long PDF persists its complete extracted text to the work folder");
  const writeArguments = (writeRequests[0]?.payload as Record<string, unknown>)["arguments"] as Record<string, unknown>;
  assert.equal(writeArguments["path"], "attachments/roswell.pdf.txt");
  assert.equal(writeArguments["content"], fullBookText, "100% of extracted text is preserved on disk");

  const chatRequest = journey.daemon.requests.find((request) => request.url.endsWith("/v1/chat/completions"));
  assert.match(chatRequest?.body ?? "", /INCOMPLETE FILE: Only lines 1-\d+ of 2000/);
  assert.match(chatRequest?.body ?? "", /read\(path=\\"attachments\/roswell\.pdf\.txt\\", offset=\d+\)/);
  assert.match(chatRequest?.body ?? "", /until you reach line 2000 BEFORE summarizing/);
});

test("should_warn_in_the_composer_when_a_long_file_is_attached_without_tools", async () => {
  const journey = bootJourney(undefined, {
    models: [{ id: "plain-model", supports_tool_calls: false, supported_endpoints: ["/v1/chat/completions"] }],
  });
  await waitUntilReady();

  const fullBookText = "Line of text for a long book.\n".repeat(3_000);
  journey.host.extractedDocumentAnswer = { outcome: "done", text: fullBookText };
  const fileInput = document.querySelector<HTMLInputElement>('[data-testid="composer-file-input"]')!;
  Object.defineProperty(fileInput, "files", { value: [makeTestFile("book.pdf", "application/pdf", "%PDF-1.7")], configurable: true });
  fileInput.dispatchEvent(new window.Event("change", { bubbles: true }));

  await waitFor(() => document.querySelectorAll('[data-testid="composer-attachment-chip"]').length === 1, "chip attached");
  assert.match(
    document.querySelector('[data-testid="composer-attachment-notice"]')?.textContent ?? "",
    /too long for one message — choose a model with Tools so Astro can read all of it/,
  );
});

test("should_preserve_deferred_vision_notice_when_dropping_an_image_and_pdf_together", async () => {
  const textModel = {
    id: "text-only",
    input_modalities: ["text"],
    supports_tool_calls: true,
    supported_endpoints: ["/v1/chat/completions"],
  };
  const visionModel = {
    id: "vision-model",
    input_modalities: ["text", "image"],
    supports_tool_calls: true,
    supported_endpoints: ["/v1/chat/completions"],
  };
  const journey = bootJourney(undefined, { models: [textModel, visionModel] });
  journey.host.extractedDocumentAnswer = { outcome: "done", text: "Quarterly report summary." };
  await waitUntilReady();

  const mainPane = document.getElementById("main")!;
  const mixedDrop = new window.Event("drop", { bubbles: true, cancelable: true }) as Event & {
    dataTransfer: { files: File[]; types: string[] };
  };
  mixedDrop.dataTransfer = {
    files: [
      makeTestFile("photo.png", "image/png", TINY_PNG_BYTES),
      makeTestFile("report.pdf", "application/pdf", "%PDF-1.7"),
    ],
    types: ["Files"],
  };
  mainPane.dispatchEvent(mixedDrop);

  await waitFor(() => document.querySelectorAll('[data-testid="composer-attachment-chip"]').length === 1, "pdf chip attached");
  await waitFor(() => document.querySelector('[data-testid="attachment-switch-vision"]') !== null, "vision switch notice preserved");
  assert.match(
    document.querySelector('[data-testid="composer-attachment-notice"]')?.textContent ?? "",
    /doesn't support images/,
  );
});
