import type { ToolCallContext, ToolOutput } from "../agent/ConversationTool";
import type { ImageDescriber } from "./ImageDescriber";

/** What a finished work folder tool use gives the model, and how the picture
 * it read, if any, reaches a model that can see it. */
export interface PictureRouting {
  readonly imageDescriber: ImageDescriber;
  /** Where the picture is, as the person reads it. */
  readonly placeName: string;
  /** What the person wants to know about the picture; a general description
   * is asked for when empty. */
  readonly question: string;
}

/**
 * The model's view of a host answer whose outcome is `done`: its text, a
 * failed command marked as such, or a picture attached for a chat model that
 * can see and described in words for one that cannot.
 */
export async function workFolderToolOutput(
  hostAnswer: Record<string, string>,
  pictureRouting: PictureRouting,
  context: ToolCallContext,
  signal: AbortSignal,
): Promise<string | ToolOutput> {
  const resultText = hostAnswer["text"] ?? "";
  const imageBase64 = hostAnswer["imageBase64"];
  const imageMimeType = hostAnswer["imageMimeType"];
  if (hostAnswer["ranUnsuccessfully"] === "true") {
    return { text: resultText, ranUnsuccessfully: true };
  }
  if (imageBase64 === undefined || imageMimeType === undefined) {
    return resultText;
  }
  const pictureAsText = await pictureRouting.imageDescriber.textInsteadOfPicture(
    { base64: imageBase64, mimeType: imageMimeType, placeName: pictureRouting.placeName },
    context.modelID,
    pictureRouting.question,
    signal,
  );
  if (pictureAsText !== null) {
    return pictureAsText;
  }
  return { text: resultText, imageForModel: { base64: imageBase64, mimeType: imageMimeType } };
}
