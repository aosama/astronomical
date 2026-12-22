import type { DaemonClient } from "../daemon/DaemonClient";

/** The question a vision model is asked when the person asked nothing more
 * particular about the picture. */
export const DEFAULT_PICTURE_QUESTION = "Describe this image in detail.";

/** A picture a file tool read, as the host sends it. */
export interface ReadPicture {
  readonly base64: string;
  readonly mimeType: string;
  /** Where the picture is, as the person reads it, for the description's
   * first line. */
  readonly placeName: string;
}

/** What the describer needs from the daemon client. */
export type VisionModelClient = Pick<DaemonClient, "fetchVisionModelIDs" | "describeImage">;

/**
 * Gets a picture to a model that can see it.
 *
 * A file tool that reads a picture attaches it for the chat model. A chat
 * model that cannot see would answer from nothing, so the picture goes
 * instead to the first installed vision model with the question, and its
 * description comes back as text, naming the model that looked. Shared by
 * `read` and `choose_file`, so a picture reaches a seeing model whichever
 * way the file was handed over.
 */
export class ImageDescriber {
  private readonly client: VisionModelClient;

  public constructor(client: VisionModelClient) {
    this.client = client;
  }

  /** The picture as text for a chat model that cannot see, or null when
   * `chatModelID` can see it and the picture should be attached as it is. */
  public async textInsteadOfPicture(
    picture: ReadPicture,
    chatModelID: string,
    question: string,
    signal: AbortSignal,
  ): Promise<string | null> {
    const visionModelIDs = await this.client.fetchVisionModelIDs(signal);
    if (visionModelIDs.includes(chatModelID)) {
      return null;
    }
    const visionModelID = visionModelIDs[0];
    if (visionModelID === undefined) {
      return `${picture.placeName} is a picture, and no model on this Mac can look at pictures. Tell the person they can add a vision model from the Models page in the Observatory.`;
    }
    const description = await this.client.describeImage(
      { modelID: visionModelID, question: question.trim().length > 0 ? question : DEFAULT_PICTURE_QUESTION, mimeType: picture.mimeType, base64: picture.base64 },
      signal,
    );
    return `What ${visionModelID} sees in ${picture.placeName}:\n\n${description}`;
  }
}
