import assert from "node:assert/strict";
import { test } from "node:test";
import type { ToolOutput } from "../src/agent/ConversationTool";
import type { SessionBridge } from "../src/bridge/SessionBridge";
import { astroInstructions } from "../src/astro/AstroRole";
import { ImageDescriber } from "../src/workfolder/ImageDescriber";
import { WorkFolderControl } from "../src/workfolder/WorkFolderControl";
import { COMMAND_TOOL_NAME, workFolderTools } from "../src/workfolder/WorkFolderTools";

interface SentToolUse {
  toolName: string;
  toolArguments: Record<string, unknown>;
  conversationID: string;
}

/** A bridge whose host answers every tool use with one record. */
function answeringBridge(hostAnswer: Record<string, string>): { bridge: SessionBridge; sentToolUses: SentToolUse[] } {
  const sentToolUses: SentToolUse[] = [];
  const bridge = {
    useWorkFolderTool: async (toolName: string, toolArguments: Record<string, unknown>, conversationID: string) => {
      sentToolUses.push({ toolName, toolArguments, conversationID });
      return hostAnswer;
    },
  } as unknown as SessionBridge;
  return { bridge, sentToolUses };
}

const NO_STOP = new AbortController().signal;
const IN_A_CONVERSATION = { conversationID: "c1", modelID: "fake-chat-model" };

/** A describer whose daemon has these vision models and describes every
 * picture the same way. */
function describerWith(visionModelIDs: string[]): ImageDescriber {
  return new ImageDescriber({
    fetchVisionModelIDs: async () => visionModelIDs,
    describeImage: async (request) => `${request.question} A bar chart.`,
  });
}

function toolNamed(toolName: string, bridge: SessionBridge, visionModelIDs: string[] = ["fake-chat-model"]) {
  const tool = workFolderTools(bridge, describerWith(visionModelIDs)).find((offeredTool) => offeredTool.name === toolName);
  assert.ok(tool, `the ${toolName} tool is offered`);
  return tool;
}

test("should_offer_the_seven_tools_by_the_names_models_already_know_and_the_file_picker", () => {
  const tools = workFolderTools(answeringBridge({}).bridge, describerWith([]));
  assert.deepEqual(tools.map((tool) => tool.name), ["read", "write", "edit", "ls", "grep", "bash", "fetch", "choose_file"]);
  assert.ok(tools.some((tool) => tool.name === COMMAND_TOOL_NAME));
  // Every one runs on its own, so two edits of one file cannot race.
  assert.equal(tools.every((tool) => tool.needsUserAttention === true), true);
  assert.equal(tools.find((tool) => tool.name === "read")?.maxResultCharacters, 64 * 1024);
});

test("should_hand_the_models_arguments_to_the_host_and_return_its_text", async () => {
  const { bridge, sentToolUses } = answeringBridge({ outcome: "done", text: "2\n3\n5" });
  const output = await toolNamed("bash", bridge).execute({ command: "python3 primes.py" }, NO_STOP, IN_A_CONVERSATION);
  assert.equal(output, "2\n3\n5");
  assert.deepEqual(sentToolUses, [{ toolName: "bash", toolArguments: { command: "python3 primes.py" }, conversationID: "c1" }]);
});

test("should_give_the_model_a_broken_commands_output_and_mark_the_step_as_failed", async () => {
  const { bridge } = answeringBridge({ outcome: "done", text: "NameError: x\n\n[Exit code 1]", ranUnsuccessfully: "true" });
  const output = await toolNamed("bash", bridge).execute({ command: "python3 main.py" }, NO_STOP, IN_A_CONVERSATION);
  assert.deepEqual(output, { text: "NameError: x\n\n[Exit code 1]", ranUnsuccessfully: true });
  const outputWithAFalseMarker = await toolNamed("bash", answeringBridge({ outcome: "done", text: "ok", ranUnsuccessfully: "false" }).bridge)
    .execute({ command: "true" }, NO_STOP, IN_A_CONVERSATION);
  assert.equal(outputWithAFalseMarker, "ok", "only the exact marker counts");
});

test("should_show_a_picture_the_host_read_to_a_model_that_can_see", async () => {
  const { bridge } = answeringBridge({ outcome: "done", text: "The picture is attached.", imageBase64: "iVBO", imageMimeType: "image/png" });
  const output = (await toolNamed("read", bridge).execute({ path: "chart.png" }, NO_STOP, IN_A_CONVERSATION)) as ToolOutput;
  assert.deepEqual(output, { text: "The picture is attached.", imageForModel: { base64: "iVBO", mimeType: "image/png" } });
});

test("should_describe_a_picture_the_host_read_in_words_for_a_model_that_cannot_see", async () => {
  const { bridge } = answeringBridge({ outcome: "done", text: "The picture is attached.", imageBase64: "iVBO", imageMimeType: "image/png" });
  const output = await toolNamed("read", bridge, ["fake-vision-model"]).execute({ path: "chart.png" }, NO_STOP, IN_A_CONVERSATION);
  assert.equal(output, "What fake-vision-model sees in chart.png:\n\nDescribe this image in detail. A bar chart.");
});

test("should_report_a_refusal_a_stop_and_a_failure_as_steps_that_did_not_happen", async () => {
  const refused = toolNamed("bash", answeringBridge({ outcome: "refused" }).bridge);
  await assert.rejects(refused.execute({ command: "rm -rf ." }, NO_STOP, IN_A_CONVERSATION), /chose not to allow "Running a command", so it did not happen\..*Do not say or guess what the result would have been/);
  const failed = toolNamed("read", answeringBridge({ outcome: "failed", reason: "There is no file at absent.txt." }).bridge);
  await assert.rejects(failed.execute({ path: "absent.txt" }, NO_STOP, IN_A_CONVERSATION), /There is no file at absent\.txt\./);
  const unavailable = toolNamed("ls", answeringBridge({ outcome: "unavailable", reason: "the conversation window is closed" }).bridge);
  await assert.rejects(unavailable.execute({}, NO_STOP, IN_A_CONVERSATION), /not available right now \(the conversation window is closed\)/);
  await assert.rejects(toolNamed("ls", answeringBridge({ outcome: "cancelled" }).bridge).execute({}, NO_STOP, IN_A_CONVERSATION), /stopped/);
  await assert.rejects(toolNamed("ls", answeringBridge({}).bridge).execute({}, NO_STOP, IN_A_CONVERSATION), /did not work/);
});

test("should_never_reach_the_host_without_a_conversation", async () => {
  const { bridge, sentToolUses } = answeringBridge({ outcome: "done", text: "x" });
  await assert.rejects(toolNamed("ls", bridge).execute({}, NO_STOP, { conversationID: null, modelID: "m" }), /no conversation is open/);
  assert.deepEqual(sentToolUses, []);
});

test("should_tell_astro_about_the_work_folder_only_when_the_turn_has_its_tools", () => {
  const withWorkFolder = astroInstructions(["get_current_time", "bash", "read"]);
  assert.match(withWorkFolder, /has a work folder on this Mac.*read, write and edit files/s);
  assert.match(withWorkFolder, /strictly sandboxed.*choose_file.*read-only/s);
  assert.match(withWorkFolder, /Protected locations.*blocked by design/s);
  assert.match(withWorkFolder, /<attached_file>.*without calling read/s);
  assert.match(withWorkFolder, /INCOMPLETE.*keep calling read.*before summarizing/s);
  assert.doesNotMatch(astroInstructions(["get_current_time", "bash"]), /You cannot run code/);
  assert.match(astroInstructions(["get_current_time"]), /You cannot run code/);
  assert.doesNotMatch(astroInstructions([]), /Your only tools/);
});

test("should_serve_complete_inline_attachment_from_read_tool_without_hitting_work_folder", async () => {
  const { bridge, sentToolUses } = answeringBridge({ outcome: "failed", reason: "There is no file at label.pdf." });
  const readTool = toolNamed("read", bridge);
  const context = {
    conversationID: "c1",
    modelID: "Ternary-Bonsai-2-2B-ANE",
    attachedFiles: [
      {
        label: "shipping-label.pdf",
        workFolderPath: null,
        handedOverPath: null,
        inlineText: "Line 1: USPS Ground Advantage\nLine 2: 0 lb 3 oz\nLine 3: Mailed from 21704",
        isInlineTextTruncated: false,
      },
    ],
  };
  assert.equal(
    await readTool.execute({ path: "shipping-label.pdf" }, NO_STOP, context),
    "Line 1: USPS Ground Advantage\nLine 2: 0 lb 3 oz\nLine 3: Mailed from 21704",
  );
  assert.equal(
    await readTool.execute({ path: "./attachments/shipping-label.pdf", offset: 2, limit: 1 }, NO_STOP, context),
    "Line 2: 0 lb 3 oz",
  );
  // Boundary: offset past EOF falls back to full content so small models still see the file.
  assert.equal(
    await readTool.execute({ path: "shipping-label.pdf", offset: 999 }, NO_STOP, context),
    "Line 1: USPS Ground Advantage\nLine 2: 0 lb 3 oz\nLine 3: Mailed from 21704",
  );
  assert.deepEqual(sentToolUses, [], "complete inline PDF never misses in the work folder");
  // Negative: subdirectory or traversal paths with the same basename are never shadowed by an inline attachment.
  await assert.rejects(readTool.execute({ path: "subdir/shipping-label.pdf" }, NO_STOP, context), /There is no file/);
  await assert.rejects(readTool.execute({ path: "../shipping-label.pdf" }, NO_STOP, context), /There is no file/);
  assert.equal(sentToolUses.length, 2);
});

test("should_still_read_truncated_attachments_from_work_folder_and_respect_user_refusal", async () => {
  const { bridge, sentToolUses } = answeringBridge({ outcome: "done", text: "full 200-page text from work folder" });
  const context = {
    conversationID: "c1",
    modelID: "m",
    attachedFiles: [
      {
        label: "book.pdf",
        workFolderPath: "attachments/book.pdf.txt",
        handedOverPath: null,
        inlineText: "opening excerpt only",
        isInlineTextTruncated: true,
      },
    ],
  };
  assert.equal(
    await toolNamed("read", bridge).execute({ path: "attachments/book.pdf.txt", offset: 10 }, NO_STOP, context),
    "full 200-page text from work folder",
  );
  assert.equal(sentToolUses.length, 1);

  // If the host fails to find the file, fall back to the inline text; if the user refused, never bypass refusal.
  const failingBridge = answeringBridge({ outcome: "failed", reason: "There is no file at attachments/book.pdf.txt." }).bridge;
  assert.equal(await toolNamed("read", failingBridge).execute({ path: "book.pdf" }, NO_STOP, context), "opening excerpt only");

  const refusedBridge = answeringBridge({ outcome: "refused" }).bridge;
  await assert.rejects(toolNamed("read", refusedBridge).execute({ path: "book.pdf" }, NO_STOP, context), /chose not to allow/);
});

/** The two elements the control drives, as plain stand-ins. */
function folderButton(): { button: HTMLButtonElement; label: HTMLElement; press: () => void } {
  let pressHandler: () => void = () => undefined;
  const button = {
    hidden: true,
    title: "",
    attributes: {} as Record<string, string>,
    addEventListener: (_eventName: string, handler: () => void) => {
      pressHandler = handler;
    },
    setAttribute(name: string, value: string) {
      this.attributes[name] = value;
    },
  };
  const label = { hidden: true, textContent: "" };
  return { button: button as unknown as HTMLButtonElement, label: label as unknown as HTMLElement, press: () => pressHandler() };
}

const settled = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

test("should_show_the_chosen_folders_name_and_follow_the_window_between_conversations", async () => {
  const namesByConversation: Record<string, string> = { c1: "essay", c2: "" };
  const bridge = {
    workFolderState: async (conversationID: string) => ({ available: "true", name: namesByConversation[conversationID] ?? "" }),
    showWorkFolderMenu: async () => ({ available: "true", name: "thesis" }),
  } as unknown as SessionBridge;
  const { button, label, press } = folderButton();
  const control = new WorkFolderControl(button, label, bridge);
  control.showConversation("c1");
  await settled();
  assert.equal(button.hidden, false);
  assert.equal(label.textContent, "essay");
  assert.equal(button.title, "Working in essay");
  control.showConversation("c2");
  await settled();
  assert.equal(label.hidden, true);
  assert.equal(button.title, "Work in a folder");
  press();
  await settled();
  assert.equal(label.textContent, "thesis");
});

test("should_hide_the_folder_button_when_the_host_has_no_work_folders_or_does_not_answer", async () => {
  const { button, label } = folderButton();
  const failingBridge = {
    workFolderState: async () => {
      throw new Error("no scripted answer");
    },
  } as unknown as SessionBridge;
  const control = new WorkFolderControl(button, label, failingBridge);
  control.showConversation("c1");
  await settled();
  assert.equal(button.hidden, true);
  control.showConversation(null);
  await settled();
  assert.equal(button.hidden, true);
});
