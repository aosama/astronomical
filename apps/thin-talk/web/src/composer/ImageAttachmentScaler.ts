import {
  attachmentFileExtension,
  IMAGE_MIME_BY_EXTENSION,
  readFileAsDataURL,
  stripDataURLPrefix,
  SUPPORTED_IMAGE_MIME_TYPES,
} from "./AttachmentFileClassifier";
import type { PendingComposerAttachment } from "../chat/MessageAttachment";

/** Largest width or height sent to a local vision model: preserves legible text
 * and diagrams while preventing multi-megapixel photos from exhausting memory. */
export const MAX_ATTACHMENT_IMAGE_DIMENSION_PX = 1568;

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

export interface DecodedImageSource {
  readonly width: number;
  readonly height: number;
  readonly drawToDataURL: (targetWidth: number, targetHeight: number, mimeType: "image/png" | "image/jpeg") => string;
}

class ImageDecoderUnavailableError extends Error {
  public constructor() {
    super("image decoder unavailable");
  }
}

/** Prepares an image file as a downscaled PNG or JPEG PendingComposerAttachment.
 * Accepts an optional `decodeImage` hook for deterministic unit testing without
 * requiring a browser image decoder. */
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

function effectiveImageMimeType(file: { name: string; type: string }): string {
  const normalizedMime = file.type.toLowerCase().trim();
  if (SUPPORTED_IMAGE_MIME_TYPES.has(normalizedMime)) {
    return normalizedMime;
  }
  return (
    IMAGE_MIME_BY_EXTENSION[attachmentFileExtension(file.name)] ??
    (normalizedMime.length > 0 ? normalizedMime : "application/octet-stream")
  );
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
