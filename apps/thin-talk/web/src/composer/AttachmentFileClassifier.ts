import type { PendingComposerAttachment } from "../chat/MessageAttachment";

/** Maximum raw input image size accepted from the picker, drop, or clipboard. */
export const MAX_ATTACHMENT_IMAGE_BYTES = 10 * 1024 * 1024;
/** Maximum size for a text/code file copied into the conversation work folder. */
export const MAX_ATTACHMENT_TEXT_FILE_BYTES = 10 * 1024 * 1024;
/** Maximum size for a PDF or Word file whose words the host extracts; the
 * same ceiling the host's own reader keeps. */
export const MAX_ATTACHMENT_DOCUMENT_BYTES = 20 * 1024 * 1024;
/** Maximum attachments allowed on a single message. */
export const MAX_ATTACHMENTS_PER_MESSAGE = 6;

export const SUPPORTED_IMAGE_MIME_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/webp",
  "image/gif",
  "image/heic",
  "image/heif",
]);
const SUPPORTED_IMAGE_EXTENSIONS = new Set(["png", "jpg", "jpeg", "webp", "gif", "heic", "heif"]);
export const IMAGE_MIME_BY_EXTENSION: Readonly<Record<string, string>> = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  webp: "image/webp",
  gif: "image/gif",
  heic: "image/heic",
  heif: "image/heif",
};
const SUPPORTED_TEXT_EXTENSIONS = new Set([
  "txt", "md", "markdown", "json", "yaml", "yml", "toml", "csv", "tsv",
  "xml", "html", "htm", "css", "js", "jsx", "mjs", "cjs", "ts", "tsx",
  "py", "rs", "swift", "go", "java", "kt", "c", "cc", "cpp", "h", "hpp",
  "sh", "bash", "zsh", "sql", "log", "ini", "conf", "svg", "graphql", "rb", "php",
]);
const SUPPORTED_TEXT_MIME_TYPES = new Set([
  "application/json",
  "application/xml",
  "application/javascript",
  "application/x-javascript",
  "application/typescript",
  "application/x-yaml",
  "application/toml",
]);
/** Documents a browser cannot read but macOS can (DocumentTextReader). */
const SUPPORTED_DOCUMENT_EXTENSIONS = new Set(["pdf", "docx", "doc", "rtf", "odt"]);
const SUPPORTED_DOCUMENT_MIME_TYPES = new Set([
  "application/pdf",
  "application/msword",
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  "application/rtf",
  "text/rtf",
  "application/vnd.oasis.opendocument.text",
]);

export type ClassifiedAttachment =
  | { readonly ok: true; readonly kind: "image" | "file" | "document" }
  | { readonly ok: false; readonly reason: string };

/** Checks whether a picked, dropped, or pasted file is a supported image,
 * document, or text/code file within size limits, returning a plain-language
 * reason if not. */
export function classifyAttachmentFile(file: { name: string; type: string; size: number }): ClassifiedAttachment {
  const normalizedMime = file.type.toLowerCase().trim();
  const extension = attachmentFileExtension(file.name);
  const isImage = SUPPORTED_IMAGE_MIME_TYPES.has(normalizedMime) || SUPPORTED_IMAGE_EXTENSIONS.has(extension);
  if (isImage) {
    if (file.size > MAX_ATTACHMENT_IMAGE_BYTES) {
      return { ok: false, reason: `“${file.name}” is larger than 10 MB.` };
    }
    return { ok: true, kind: "image" };
  }
  // Checked before text: an RTF file reports a text/ MIME type but must be
  // read by macOS, or the model would get raw RTF control words.
  if (SUPPORTED_DOCUMENT_EXTENSIONS.has(extension) || SUPPORTED_DOCUMENT_MIME_TYPES.has(normalizedMime)) {
    if (file.size > MAX_ATTACHMENT_DOCUMENT_BYTES) {
      return { ok: false, reason: `“${file.name}” is larger than 20 MB.` };
    }
    return { ok: true, kind: "document" };
  }
  const isText =
    normalizedMime.startsWith("text/") ||
    SUPPORTED_TEXT_MIME_TYPES.has(normalizedMime) ||
    SUPPORTED_TEXT_EXTENSIONS.has(extension);
  if (isText) {
    if (file.size > MAX_ATTACHMENT_TEXT_FILE_BYTES) {
      return { ok: false, reason: `“${file.name}” is larger than 10 MB.` };
    }
    return { ok: true, kind: "file" };
  }
  return {
    ok: false,
    reason: `“${file.name || "This file"}” isn't a supported attachment type. Attach an image, a PDF or Word document, or a text/code file.`,
  };
}

/** Produces a safe relative path under `attachments/` inside the work folder,
 * stripping directory traversal, leading dots, and control characters. */
export function sanitizeAttachmentWorkFolderPath(originalName: string): string {
  const baseName = originalName.split(/[/\\]/).pop() ?? "attachment.txt";
  const cleaned = baseName
    .replace(/[^\w.\- ]+/g, "_")
    .replace(/^\.+/, "")
    .trim();
  const safeName = cleaned.length > 0 ? cleaned.slice(0, 120) : "attachment.txt";
  return `attachments/${safeName}`;
}

/** Reads a text/code file into a PendingComposerAttachment ready for the work folder. */
export async function prepareTextFileAttachment(file: File): Promise<PendingComposerAttachment> {
  const textContent = await file.text();
  return {
    id: crypto.randomUUID(),
    kind: "file",
    label: file.name || "attachment.txt",
    workFolderPath: sanitizeAttachmentWorkFolderPath(file.name || "attachment.txt"),
    textContent,
    byteCount: file.size,
  };
}

/** Reads a file's bytes as base64 without a data-URL prefix, for handing a
 * document to the host's text extraction. */
export async function readFileAsBase64(file: File): Promise<string> {
  return stripDataURLPrefix(await readFileAsDataURL(file, "application/octet-stream"));
}

export function attachmentFileExtension(fileName: string): string {
  const lastDot = fileName.lastIndexOf(".");
  return lastDot >= 0 ? fileName.slice(lastDot + 1).toLowerCase() : "";
}

export function stripDataURLPrefix(dataURL: string): string {
  const commaIndex = dataURL.indexOf(",");
  return commaIndex >= 0 ? dataURL.slice(commaIndex + 1) : dataURL;
}

export async function readFileAsDataURL(file: File, resolvedMimeType: string): Promise<string> {
  const rawFileBytes = new Uint8Array(await file.arrayBuffer());
  const binaryChunks: string[] = [];
  const CHUNK_SIZE = 0x8000;
  for (let byteOffset = 0; byteOffset < rawFileBytes.length; byteOffset += CHUNK_SIZE) {
    binaryChunks.push(String.fromCharCode(...rawFileBytes.subarray(byteOffset, byteOffset + CHUNK_SIZE)));
  }
  return `data:${resolvedMimeType};base64,${btoa(binaryChunks.join(""))}`;
}
