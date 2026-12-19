import type { PendingComposerAttachment } from "./MessageAttachment";

/** Largest width or height sent to a local vision model: preserves legible text
 * and diagrams while preventing multi-megapixel photos from exhausting memory. */
export const MAX_ATTACHMENT_IMAGE_DIMENSION_PX = 1568;
/** Maximum raw input image size accepted from the picker, drop, or clipboard. */
export const MAX_ATTACHMENT_IMAGE_BYTES = 10 * 1024 * 1024;
/** Maximum size for a text/code file copied into the conversation work folder. */
export const MAX_ATTACHMENT_TEXT_FILE_BYTES = 10 * 1024 * 1024;
/** Maximum size for a PDF or Word file whose words the host extracts; the
 * same ceiling the host's own reader keeps. */
export const MAX_ATTACHMENT_DOCUMENT_BYTES = 20 * 1024 * 1024;
/** Maximum attachments allowed on a single message. */
export const MAX_ATTACHMENTS_PER_MESSAGE = 6;

const SUPPORTED_IMAGE_MIME_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/webp",
  "image/gif",
  "image/heic",
  "image/heif",
]);
const SUPPORTED_IMAGE_EXTENSIONS = new Set(["png", "jpg", "jpeg", "webp", "gif", "heic", "heif"]);
const IMAGE_MIME_BY_EXTENSION: Readonly<Record<string, string>> = {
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
  const extension = fileExtension(file.name);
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

/** Computes target dimensions fitting within `maxDimension` while keeping aspect
 * ratio exact and never upscaling smaller images. */
export function computeDownscaledDimensions(
  width: number,
  height: number,
  maxDimension: number = MAX_ATTACHMENT_IMAGE_DIMENSION_PX,
): { width: number; height: number; wasScaled: boolean } {
  if (width <= 0 || height <= 0 || Math.max(width, height) <= maxDimension) {
    return { width: Math.max(1, Math.round(width)), height: Math.max(1, Math.round(height)), wasScaled: false };
  }
  const scale = maxDimension / Math.max(width, height);
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
    wasScaled: true,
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

export interface DecodedImageSource {
  readonly width: number;
  readonly height: number;
  readonly drawToDataURL: (targetWidth: number, targetHeight: number, mimeType: "image/png" | "image/jpeg") => string;
}

/** Prepares an image file as a downscaled PNG or JPEG PendingComposerAttachment.
 * Accepts an optional `decodeImage` hook for deterministic unit testing without
 * requiring a browser image decoder. */
class ImageDecoderUnavailableError extends Error {
  public constructor() {
    super("image decoder unavailable");
  }
}

export async function prepareImageAttachment(
  file: File,
  decodeImage: (dataURL: string) => Promise<DecodedImageSource> = decodeBrowserImage,
): Promise<PendingComposerAttachment> {
  const effectiveMime = effectiveImageMimeType(file);
  const rawDataURL = await readFileAsDataURL(file, effectiveMime);
  const preferredMime: "image/png" | "image/jpeg" = effectiveMime === "image/png" ? "image/png" : "image/jpeg";
  let outputDataURL = rawDataURL;
  let outputMime: "image/png" | "image/jpeg" = preferredMime;
  try {
    const decoded = await decodeImage(rawDataURL);
    const scaled = computeDownscaledDimensions(decoded.width, decoded.height);
    const mustTranscode = scaled.wasScaled || (effectiveMime !== "image/png" && effectiveMime !== "image/jpeg");
    if (mustTranscode) {
      outputMime = scaled.wasScaled ? "image/jpeg" : preferredMime;
      outputDataURL = decoded.drawToDataURL(scaled.width, scaled.height, outputMime);
    }
  } catch (decodeFailure) {
    // Only skip browser image decoding in headless environments without `Image`
    // (such as Node unit tests) and only for already-native PNG/JPEG bytes.
    const canBypassInHeadlessHost =
      decodeFailure instanceof ImageDecoderUnavailableError &&
      (effectiveMime === "image/png" || effectiveMime === "image/jpeg");
    if (!canBypassInHeadlessHost) {
      throw new Error(`Could not decode “${file.name || "the image"}”.`);
    }
  }
  const base64 = stripDataURLPrefix(outputDataURL);
  return {
    id: crypto.randomUUID(),
    kind: "image",
    label: file.name || "pasted-image.png",
    mimeType: outputMime,
    base64,
    previewDataURL: `data:${outputMime};base64,${base64}`,
    byteCount: Math.floor((base64.length * 3) / 4),
  };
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

function effectiveImageMimeType(file: { name: string; type: string }): string {
  const normalizedMime = file.type.toLowerCase().trim();
  if (SUPPORTED_IMAGE_MIME_TYPES.has(normalizedMime)) {
    return normalizedMime;
  }
  return IMAGE_MIME_BY_EXTENSION[fileExtension(file.name)] ?? (normalizedMime.length > 0 ? normalizedMime : "application/octet-stream");
}

function fileExtension(fileName: string): string {
  const lastDot = fileName.lastIndexOf(".");
  return lastDot >= 0 ? fileName.slice(lastDot + 1).toLowerCase() : "";
}

function stripDataURLPrefix(dataURL: string): string {
  const commaIndex = dataURL.indexOf(",");
  return commaIndex >= 0 ? dataURL.slice(commaIndex + 1) : dataURL;
}

async function readFileAsDataURL(file: File, resolvedMimeType: string): Promise<string> {
  const rawImageBytes = new Uint8Array(await file.arrayBuffer());
  const binaryChunks: string[] = [];
  const CHUNK_SIZE = 0x8000;
  for (let byteOffset = 0; byteOffset < rawImageBytes.length; byteOffset += CHUNK_SIZE) {
    binaryChunks.push(String.fromCharCode(...rawImageBytes.subarray(byteOffset, byteOffset + CHUNK_SIZE)));
  }
  return `data:${resolvedMimeType};base64,${btoa(binaryChunks.join(""))}`;
}

function decodeBrowserImage(dataURL: string): Promise<DecodedImageSource> {
  if (typeof Image === "undefined") {
    return Promise.reject(new ImageDecoderUnavailableError());
  }
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => {
      resolve({
        width: image.naturalWidth,
        height: image.naturalHeight,
        drawToDataURL: (targetWidth, targetHeight, mimeType) => {
          const canvas = document.createElement("canvas");
          canvas.width = targetWidth;
          canvas.height = targetHeight;
          const context = canvas.getContext("2d");
          if (context === null) {
            throw new Error("2D canvas context unavailable for image transcoding");
          }
          if (mimeType === "image/jpeg") {
            // Composite transparent PNGs onto white before JPEG encoding so
            // alpha regions do not turn solid black.
            context.fillStyle = "#ffffff";
            context.fillRect(0, 0, targetWidth, targetHeight);
          }
          context.drawImage(image, 0, 0, targetWidth, targetHeight);
          return canvas.toDataURL(mimeType, mimeType === "image/jpeg" ? 0.88 : undefined);
        },
      });
    };
    image.onerror = () => reject(new Error("image decode failed"));
    image.src = dataURL;
  });
}
