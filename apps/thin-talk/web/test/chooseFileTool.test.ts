import assert from "node:assert/strict";
import { test } from "node:test";
import type { ToolOutput } from "../src/ConversationTool";
import type { SessionBridge } from "../src/SessionBridge";
import { ChooseFileTool } from "../src/workfolder/ChooseFileTool";
import { ImageDescriber } from "../src/workfolder/ImageDescriber";

const NO_STOP = new AbortController().signal;
const IN_A_CONVERSATION = { conversationID: "c1", modelID: "blind-chat-model" };

interface BridgeTraffic {
  handOvers: { conversationID: string; kind: string }[];
  reads: { toolName: string; toolArguments: Record<string, unknown> }[];
}

/** A bridge whose panel answers `handOverAnswer` and whose `read` answers
 * `readAnswer`. */
function scriptedBridge(handOverAnswer: Record<string, string>, readAnswer: Record<string, string>): { bridge: SessionBridge; traffic: BridgeTraffic } {
  const traffic: BridgeTraffic = { handOvers: [], reads: [] };
  const bridge = {
    chooseFileToHandOver: async (conversationID: string, kind: string) => {
      traffic.handOvers.push({ conversationID, kind });
      return handOverAnswer;
    },
    useWorkFolderTool: async (toolName: string, toolArguments: Record<string, unknown>) => {
      traffic.reads.push({ toolName, toolArguments });
      return readAnswer;
    },
  } as unknown as SessionBridge;
  return { bridge, traffic };
}

function chooseFileTool(bridge: SessionBridge, visionModelIDs: string[] = []): ChooseFileTool {
  return new ChooseFileTool(bridge, new ImageDescriber({
    fetchVisionModelIDs: async () => visionModelIDs,
    describeImage: async (request) => `(${request.question}) A cat on a windowsill.`,
  }));
}

test("should_hand_over_the_picked_file_then_read_it_and_name_its_place", async () => {
  const { bridge, traffic } = scriptedBridge(
    { outcome: "chosen", path: "~/Documents/English/essay.docx" },
    { outcome: "done", text: "My summer holiday was" },
  );
  const output = await chooseFileTool(bridge).execute({}, NO_STOP, IN_A_CONVERSATION);
  assert.equal(output, "The person chose ~/Documents/English/essay.docx. Use that path to read further. A PDF or Word document cannot be changed: give any changed words in your reply.\n\nMy summer holiday was");
  assert.deepEqual(traffic.handOvers, [{ conversationID: "c1", kind: "file" }]);
  assert.deepEqual(traffic.reads, [{ toolName: "read", toolArguments: { path: "~/Documents/English/essay.docx" } }]);
});

test("should_send_a_picked_photo_to_a_vision_model_with_the_question_for_a_model_that_cannot_see", async () => {
  const { bridge } = scriptedBridge(
    { outcome: "chosen", path: "~/Pictures/cat.jpg" },
    { outcome: "done", text: "The picture is attached.", imageBase64: "/9j/", imageMimeType: "image/jpeg" },
  );
  const output = await chooseFileTool(bridge, ["fake-vision-model"]).execute({ question: "What colour is the cat?" }, NO_STOP, IN_A_CONVERSATION);
  assert.equal(output, "The person chose ~/Pictures/cat.jpg. Use that path to read further. A PDF or Word document cannot be changed: give any changed words in your reply.\n\nWhat fake-vision-model sees in ~/Pictures/cat.jpg:\n\n(What colour is the cat?) A cat on a windowsill.");
});

test("should_attach_a_picked_photo_for_a_model_that_can_see_and_keep_the_place_line", async () => {
  const { bridge } = scriptedBridge(
    { outcome: "chosen", path: "~/Pictures/cat.jpg" },
    { outcome: "done", text: "The picture is attached.", imageBase64: "/9j/", imageMimeType: "image/jpeg" },
  );
  const output = (await chooseFileTool(bridge, ["blind-chat-model"]).execute({}, NO_STOP, IN_A_CONVERSATION)) as ToolOutput;
  assert.equal(output.text, "The person chose ~/Pictures/cat.jpg. Use that path to read further. A PDF or Word document cannot be changed: give any changed words in your reply.\n\nThe picture is attached.");
  assert.deepEqual(output.imageForModel, { base64: "/9j/", mimeType: "image/jpeg" });
});

test("should_read_nothing_when_the_panel_is_cancelled_stopped_or_unavailable", async () => {
  for (const [handOverAnswer, expectedError] of [
    [{ outcome: "nothingChosen" }, /did not choose anything/],
    [{ outcome: "cancelled" }, /was stopped/],
    [{ outcome: "unavailable", reason: "the conversation window is closed" }, /not available right now \(the conversation window is closed\)/],
    [{}, /did not work/],
    [{ outcome: "chosen" }, /did not work/],
  ] as const) {
    const { bridge, traffic } = scriptedBridge(handOverAnswer, { outcome: "done", text: "x" });
    await assert.rejects(chooseFileTool(bridge).execute({}, NO_STOP, IN_A_CONVERSATION), expectedError);
    assert.deepEqual(traffic.reads, [], JSON.stringify(handOverAnswer));
  }
});

test("should_pass_on_why_a_picked_file_could_not_be_read", async () => {
  const { bridge } = scriptedBridge({ outcome: "chosen", path: "~/Downloads/archive.zip" }, { outcome: "failed", reason: "archive.zip is not text, a document or a picture." });
  await assert.rejects(chooseFileTool(bridge).execute({}, NO_STOP, IN_A_CONVERSATION), /archive\.zip is not text, a document or a picture\./);
});

test("should_never_open_the_panel_without_a_conversation", async () => {
  const { bridge, traffic } = scriptedBridge({ outcome: "chosen", path: "~/a.txt" }, { outcome: "done", text: "x" });
  await assert.rejects(chooseFileTool(bridge).execute({}, NO_STOP, { conversationID: null, modelID: "m" }), /no conversation is open/);
  assert.deepEqual(traffic.handOvers, []);
});
