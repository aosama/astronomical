import assert from "node:assert/strict";
import { test } from "node:test";
import { ImageDescriber } from "../src/workfolder/ImageDescriber";
import type { ImageDescriptionRequest } from "../src/daemon/DaemonClient";

const NO_STOP = new AbortController().signal;
const CHART = { base64: "iVBO", mimeType: "image/png", placeName: "~/Desktop/chart.png" };

function describerWith(visionModelIDs: string[]): { describer: ImageDescriber; descriptionRequests: ImageDescriptionRequest[] } {
  const descriptionRequests: ImageDescriptionRequest[] = [];
  const describer = new ImageDescriber({
    fetchVisionModelIDs: async () => visionModelIDs,
    describeImage: async (request) => {
      descriptionRequests.push(request);
      return "A bar chart of rainfall.";
    },
  });
  return { describer, descriptionRequests };
}

test("should_leave_the_picture_attached_for_a_chat_model_that_can_see", async () => {
  const { describer, descriptionRequests } = describerWith(["other-vision-model", "seeing-chat-model"]);
  assert.equal(await describer.textInsteadOfPicture(CHART, "seeing-chat-model", "", NO_STOP), null);
  assert.deepEqual(descriptionRequests, [], "no second model is asked");
});

test("should_ask_the_first_vision_model_the_persons_question_for_a_model_that_cannot_see", async () => {
  const { describer, descriptionRequests } = describerWith(["first-vision-model", "second-vision-model"]);
  const pictureAsText = await describer.textInsteadOfPicture(CHART, "blind-chat-model", "Which month was wettest?", NO_STOP);
  assert.equal(pictureAsText, "What first-vision-model sees in ~/Desktop/chart.png:\n\nA bar chart of rainfall.");
  assert.deepEqual(descriptionRequests, [
    { modelID: "first-vision-model", question: "Which month was wettest?", mimeType: "image/png", base64: "iVBO" },
  ]);
});

test("should_ask_for_a_general_description_when_the_question_is_empty_or_blank", async () => {
  const { describer, descriptionRequests } = describerWith(["first-vision-model"]);
  await describer.textInsteadOfPicture(CHART, "blind-chat-model", "   ", NO_STOP);
  assert.equal(descriptionRequests[0]?.question, "Describe this image in detail.");
});

test("should_say_where_to_add_a_vision_model_when_none_is_installed", async () => {
  const { describer, descriptionRequests } = describerWith([]);
  const pictureAsText = await describer.textInsteadOfPicture(CHART, "blind-chat-model", "", NO_STOP);
  assert.match(pictureAsText ?? "", /^~\/Desktop\/chart\.png is a picture, and no model on this Mac can look at pictures\..*Models page in the Observatory/);
  assert.deepEqual(descriptionRequests, []);
});
