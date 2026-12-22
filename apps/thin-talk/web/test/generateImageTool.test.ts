import assert from "node:assert/strict";
import { test } from "node:test";
import { AppConfig } from "../src/boot/AppConfig";
import { ChatFailure } from "../src/chat/ChatFailure";
import { ChatFailureKind } from "../src/chat/ChatFailureKind";
import { DaemonClient } from "../src/daemon/DaemonClient";
import { GenerateImageTool } from "../src/agent/GenerateImageTool";
import { PictureModelGuidance } from "../src/agent/PictureModelGuidance";
import { ImageModelDirectory } from "../src/models/ImageModelDirectory";
import { ImageModelSelection } from "../src/models/ImageModelSelection";
import { imageMimeType } from "../src/agent/GeneratedImageReview";
import { SessionBridge } from "../src/bridge/SessionBridge";
import { DAEMON_BASE_URL } from "./support/scriptedChatFetch";

const STORED_IMAGE_NAME = "0f3c2a51-7d7e-4c55-9e1a-2b8d4f6a9c10.png";
const IMAGE_MODEL = { id: "FLUX.2-klein-4B", input_modalities: ["text"], supported_endpoints: ["/v1/images/generations"] };
const CHAT_MODEL = { id: "chat-model", input_modalities: ["text"], supported_endpoints: ["/v1/chat/completions"] };
const VISION_MODEL = { id: "vision-model", input_modalities: ["text", "image"], supported_endpoints: ["/v1/chat/completions"] };
const TOOL_CONTEXT = { conversationID: "conversation-1", modelID: "chat-model" };

interface ImageDaemonScript {
  models: unknown[];
  imageStatus?: number;
  imageBody?: unknown;
  /** What the vision model answers; a number is an HTTP failure status. */
  imageDescription?: string | number;
  describeRequestBodies?: Record<string, unknown>[];
  /** The model list fails after this many successful reads. */
  failModelListAfter?: number;
  /** The Library catalog; without one the endpoint is not found. */
  libraryCatalog?: unknown;
  /** Model lists for successive reads, the last repeating; overrides `models`. */
  modelsByListRead?: unknown[][];
}

/** A daemon that lists models and answers image requests, recording each
 * image request body. */
function installImageDaemon(script: ImageDaemonScript): Record<string, unknown>[] {
  const imageRequestBodies: Record<string, unknown>[] = [];
  let modelListRequestCount = 0;
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/v1/models")) {
      modelListRequestCount += 1;
      if (script.failModelListAfter != null && modelListRequestCount > script.failModelListAfter) {
        return Response.json({ error: { message: "server_capacity: busy" } }, { status: 503 });
      }
      const scriptedModels = script.modelsByListRead?.[Math.min(modelListRequestCount, script.modelsByListRead.length) - 1];
      return Response.json({ data: scriptedModels ?? script.models });
    }
    if (url.endsWith("/v1/library/catalog") && script.libraryCatalog !== undefined) {
      return Response.json(script.libraryCatalog);
    }
    if (url.endsWith("/v1/images/generations")) {
      imageRequestBodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
      const imageBody = script.imageBody !== undefined ? script.imageBody : { data: [{ b64_json: "iVBORw0KGgo=", mime_type: "image/png" }] };
      return Response.json(imageBody, { status: script.imageStatus ?? 200 });
    }
    if (url.endsWith("/v1/chat/completions")) {
      script.describeRequestBodies?.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
      const imageDescription = script.imageDescription ?? "A red rose on a stone balcony.";
      if (typeof imageDescription === "number") {
        return Response.json({ error: { message: "server_capacity: busy" } }, { status: imageDescription });
      }
      return Response.json({ choices: [{ message: { role: "assistant", content: imageDescription }, finish_reason: "stop" }] });
    }
    return new Response("not found", { status: 404 });
  }) as typeof fetch;
  return imageRequestBodies;
}

/** A bridge whose host stores every image under one known name. */
function storingBridge(storedImages: string[]): SessionBridge {
  const bridge = new SessionBridge((request) => {
    if (request.op === "storeGeneratedImage") {
      storedImages.push((request.payload as { base64: string }).base64);
      queueMicrotask(() => window.__thintalkBridge?.resolve(request.callId, { imageName: STORED_IMAGE_NAME }));
    }
  });
  return bridge;
}

/** The app waits a second before it reads the model list again; tests that
 * only need the second read to happen wait a few milliseconds instead. */
const SHORT_RECHECK_DELAY_MILLISECONDS = 5;

function imageTool(
  storedImages: string[] = [],
  imageModelSelection = new ImageModelSelection(),
  pictureModelGuidance = new PictureModelGuidance(),
  imageModelRecheckDelayMilliseconds = SHORT_RECHECK_DELAY_MILLISECONDS,
): GenerateImageTool {
  const client = new DaemonClient(
    new AppConfig({ daemonBaseURL: DAEMON_BASE_URL, expectedChannel: "development", expectedStateDirectory: "~/.astronomical-dev" }),
  );
  return new GenerateImageTool(client, storingBridge(storedImages), new ImageModelDirectory(client), imageModelSelection, pictureModelGuidance, imageModelRecheckDelayMilliseconds);
}

const FOUR_BIT_IMAGE_MODEL = { id: "flux2-klein-4b-4bit", input_modalities: ["text"], supported_endpoints: ["/v1/images/generations"] };
const PICTURES_LIBRARY = {
  entries: [
    { role: "image_generation", get_started: false, requestable_model_id: "FLUX.2-klein-4B" },
    { role: "image_generation", get_started: true, requestable_model_id: "flux2-klein-4b-4bit" },
  ],
};

test("should_draw_with_the_library_pictures_pick_and_name_it_by_its_id", async () => {
  const imageRequestBodies = installImageDaemon({ models: [CHAT_MODEL, IMAGE_MODEL, FOUR_BIT_IMAGE_MODEL], libraryCatalog: PICTURES_LIBRARY });

  const toolOutput = await imageTool().execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT);

  assert.equal(imageRequestBodies[0]?.["model"], "flux2-klein-4b-4bit");
  assert.equal(toolOutput.generatedImageModelName, "flux2-klein-4b-4bit");
  assert.match(toolOutput.text, /with flux2-klein-4b-4bit and showed it/);
});

test("should_leave_the_shared_selection_naming_the_model_that_drew", async () => {
  installImageDaemon({ models: [CHAT_MODEL, IMAGE_MODEL, FOUR_BIT_IMAGE_MODEL], libraryCatalog: PICTURES_LIBRARY });
  const imageModelSelection = new ImageModelSelection();
  const notifiedSelections: (string | null)[] = [];
  imageModelSelection.onChange(() => notifiedSelections.push(imageModelSelection.current()?.id ?? null));

  const toolOutput = await imageTool([], imageModelSelection).execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT);

  // The composer's pill reads the same selection, so it shows what drew.
  assert.equal(imageModelSelection.current()?.id, toolOutput.generatedImageModelName);
  assert.deepEqual(notifiedSelections, ["flux2-klein-4b-4bit"]);
});

test("should_draw_with_the_model_the_person_chose", async () => {
  const imageRequestBodies = installImageDaemon({ models: [CHAT_MODEL, IMAGE_MODEL, FOUR_BIT_IMAGE_MODEL], libraryCatalog: PICTURES_LIBRARY });

  const toolOutput = await imageTool([], new ImageModelSelection("FLUX.2-klein-4B"))
    .execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT);

  assert.equal(imageRequestBodies[0]?.["model"], "FLUX.2-klein-4B");
  assert.equal(toolOutput.generatedImageModelName, "FLUX.2-klein-4B");
});

test("should_still_draw_when_the_library_cannot_be_read", async () => {
  const imageRequestBodies = installImageDaemon({ models: [CHAT_MODEL, IMAGE_MODEL] });

  const toolOutput = await imageTool().execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT);

  assert.equal(imageRequestBodies[0]?.["model"], "FLUX.2-klein-4B");
  assert.equal(toolOutput.generatedImageModelName, "FLUX.2-klein-4B", "the id is the name with or without the Library");
});

test("should_generate_with_the_only_image_model_store_the_image_and_report_it", async () => {
  const imageRequestBodies = installImageDaemon({ models: [CHAT_MODEL, IMAGE_MODEL] });
  const storedImages: string[] = [];
  const toolOutput = await imageTool(storedImages).execute({ prompt: "A rose in Verona at dusk", shape: "landscape" }, new AbortController().signal, TOOL_CONTEXT);
  assert.deepEqual(imageRequestBodies, [{
    model: "FLUX.2-klein-4B", prompt: "A rose in Verona at dusk", width: 1024, height: 768, response_format: "b64_json", n: 1,
  }]);
  assert.deepEqual(storedImages, ["iVBORw0KGgo="]);
  assert.equal(toolOutput.generatedImageName, STORED_IMAGE_NAME);
  assert.match(toolOutput.text, /1024×768 image with FLUX\.2-klein-4B/);
  assert.match(toolOutput.text, new RegExp(`thintalk-asset://generated/${STORED_IMAGE_NAME.replace(/\./g, "\\.")}`));
  assert.doesNotMatch(toolOutput.text, /File path:/);
  assert.match(toolOutput.text, /do not describe/);
});

test("should_include_file_path_in_generate_image_report_when_host_provides_it", async () => {
  installImageDaemon({ models: [CHAT_MODEL, IMAGE_MODEL] });
  const expectedPath = `/tmp/generated-images/${STORED_IMAGE_NAME}`;
  const bridge = new SessionBridge((request) => {
    if (request.op === "storeGeneratedImage") {
      queueMicrotask(() => window.__thintalkBridge?.resolve(request.callId, { imageName: STORED_IMAGE_NAME, filePath: expectedPath }));
    }
  });
  const client = new DaemonClient(
    new AppConfig({ daemonBaseURL: DAEMON_BASE_URL, expectedChannel: "development", expectedStateDirectory: "~/.astronomical-dev" }),
  );
  const tool = new GenerateImageTool(client, bridge, new ImageModelDirectory(client), new ImageModelSelection(), new PictureModelGuidance(), SHORT_RECHECK_DELAY_MILLISECONDS);
  const toolOutput = await tool.execute({ prompt: "A lantern" }, new AbortController().signal, TOOL_CONTEXT);
  assert.match(toolOutput.text, new RegExp(`File path: ${expectedPath.replace(/[/.]/g, "\\$&")}`));
});

test("should_fall_back_to_a_square_image_for_an_unknown_shape", async () => {
  const imageRequestBodies = installImageDaemon({ models: [IMAGE_MODEL] });
  await imageTool().execute({ prompt: "A crown", shape: "hexagon" }, new AbortController().signal, TOOL_CONTEXT);
  assert.equal(imageRequestBodies[0]?.["width"], 1024);
  assert.equal(imageRequestBodies[0]?.["height"], 1024);
});

test("should_support_size_presets_and_snapped_explicit_dimensions", async () => {
  const imageRequestBodies = installImageDaemon({ models: [IMAGE_MODEL] });
  await imageTool().execute({ prompt: "A crown", shape: "landscape", size: "small" }, new AbortController().signal, TOOL_CONTEXT);
  assert.equal(imageRequestBodies[0]?.["width"], 512);
  assert.equal(imageRequestBodies[0]?.["height"], 384);

  await imageTool().execute({ prompt: "A crown", shape: "portrait", size: "medium" }, new AbortController().signal, TOOL_CONTEXT);
  assert.equal(imageRequestBodies[1]?.["width"], 576);
  assert.equal(imageRequestBodies[1]?.["height"], 768);

  await imageTool().execute({ prompt: "A crown", width: 500, height: 375 }, new AbortController().signal, TOOL_CONTEXT);
  assert.equal(imageRequestBodies[2]?.["width"], 496);
  assert.equal(imageRequestBodies[2]?.["height"], 368);

  await imageTool().execute({ prompt: "A crown", shape: "landscape", width: 640 }, new AbortController().signal, TOOL_CONTEXT);
  assert.equal(imageRequestBodies[3]?.["width"], 640);
  assert.equal(imageRequestBodies[3]?.["height"], 480);

  await imageTool().execute({ prompt: "A crown", width: 10, height: 9999 }, new AbortController().signal, TOOL_CONTEXT);
  assert.equal(imageRequestBodies[4]?.["width"], 64);
  assert.equal(imageRequestBodies[4]?.["height"], 1024);

  await assert.rejects(() => imageTool().execute({ prompt: "A crown", size: "tiny" }, new AbortController().signal, TOOL_CONTEXT), /small, medium, large/);
  await assert.rejects(() => imageTool().execute({ prompt: "A crown", width: 0 }, new AbortController().signal, TOOL_CONTEXT), /positive number/);
});

test("should_refuse_an_empty_prompt_without_calling_the_daemon", async () => {
  const imageRequestBodies = installImageDaemon({ models: [IMAGE_MODEL] });
  await assert.rejects(imageTool().execute({ prompt: "   " }, new AbortController().signal, TOOL_CONTEXT), /needs a description/);
  assert.equal(imageRequestBodies.length, 0);
});

test("should_point_to_download_models_when_no_picture_model_is_installed_in_classic_thin_talk", async () => {
  installImageDaemon({ models: [CHAT_MODEL] });
  await assert.rejects(
    imageTool().execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT),
    (failure: Error) => /No picture model is installed/.test(failure.message) && /the Models page in the Observatory/.test(failure.message) && !/Pictures card/.test(failure.message),
  );
});

test("should_point_to_the_pictures_card_when_no_picture_model_is_installed_with_astro_shown", async () => {
  installImageDaemon({ models: [CHAT_MODEL] });
  const astroGuidance = new PictureModelGuidance();
  astroGuidance.setAstroShown(true);
  await assert.rejects(
    imageTool([], new ImageModelSelection(), astroGuidance).execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT),
    (failure: Error) => /Pictures card in a new chat/.test(failure.message) && !/Observatory/.test(failure.message),
  );
});

test("should_draw_when_a_picture_model_appears_on_the_second_read", async () => {
  const imageRequestBodies = installImageDaemon({ models: [], modelsByListRead: [[CHAT_MODEL], [CHAT_MODEL, IMAGE_MODEL]] });
  const toolOutput = await imageTool().execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT);
  assert.equal(imageRequestBodies.length, 1, "one drawing after the recheck");
  assert.match(toolOutput.text, /Generated a/);
});

test("should_stop_waiting_for_the_recheck_when_the_turn_is_stopped_during_the_pause", async () => {
  installImageDaemon({ models: [CHAT_MODEL] });
  const stopTurn = new AbortController();
  const longRecheckDelayMilliseconds = 5_000;
  const pendingDrawing = imageTool([], new ImageModelSelection(), new PictureModelGuidance(), longRecheckDelayMilliseconds)
    .execute({ prompt: "A crown" }, stopTurn.signal, TOOL_CONTEXT);
  // The first list read finishes within a few event-loop turns; the stop then
  // lands inside the long pause before the second read.
  await new Promise((resolve) => setTimeout(resolve, 50));
  const stoppedAt = Date.now();
  stopTurn.abort(new Error("stopped by the person"));
  await assert.rejects(pendingDrawing, /stopped by the person/);
  assert.ok(Date.now() - stoppedAt < 500, "the pause ends at the stop, not after the full delay");
});

test("should_report_a_daemon_refusal_and_a_response_without_an_image", async () => {
  installImageDaemon({ models: [IMAGE_MODEL], imageStatus: 503, imageBody: { error: { message: "chat_worker_unavailable" } } });
  await assert.rejects(
    imageTool().execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT),
    (error: unknown) => error instanceof ChatFailure && error.kind === ChatFailureKind.WORKER_UNAVAILABLE,
  );
  installImageDaemon({ models: [IMAGE_MODEL], imageBody: { data: [] } });
  await assert.rejects(
    imageTool().execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT),
    (error: unknown) => error instanceof ChatFailure && error.kind === ChatFailureKind.MALFORMED_MODEL_OUTPUT,
  );
});

test("should_make_a_portrait_image_and_refuse_a_prompt_that_is_not_text", async () => {
  const imageRequestBodies = installImageDaemon({ models: [IMAGE_MODEL] });
  await imageTool().execute({ prompt: "A tall tower", shape: "portrait" }, new AbortController().signal, TOOL_CONTEXT);
  assert.equal(imageRequestBodies[0]?.["width"], 768);
  assert.equal(imageRequestBodies[0]?.["height"], 1024);
  await assert.rejects(imageTool().execute({ prompt: 42 }, new AbortController().signal, TOOL_CONTEXT), /needs a description/);
});

test("should_fail_when_the_host_cannot_store_the_image", async () => {
  installImageDaemon({ models: [IMAGE_MODEL] });
  const client = new DaemonClient(
    new AppConfig({ daemonBaseURL: DAEMON_BASE_URL, expectedChannel: "development", expectedStateDirectory: "~/.astronomical-dev" }),
  );
  const refusingBridge = new SessionBridge((request) => {
    queueMicrotask(() => window.__thintalkBridge?.reject(request.callId, "the disk is full"));
  });
  await assert.rejects(new GenerateImageTool(client, refusingBridge, new ImageModelDirectory(client), new ImageModelSelection()).execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT), /the disk is full/);
});

test("should_pass_a_stop_through_to_the_daemon_request", async () => {
  let imageRequestSignal: AbortSignal | null = null;
  // The stop is sent once the image request is in flight. A fixed wait let a
  // busy machine stop the tool before that request began, and the test then
  // found no signal to check.
  let markImageRequestStarted: () => void = () => {};
  const imageRequestStarted = new Promise<void>((resolve) => { markImageRequestStarted = resolve; });
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    if (String(input).endsWith("/v1/models")) {
      return Response.json({ data: [IMAGE_MODEL] });
    }
    imageRequestSignal = init?.signal ?? null;
    markImageRequestStarted();
    return new Promise<Response>((_resolve, reject) => init?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError"))));
  }) as typeof fetch;
  const stopController = new AbortController();
  const toolRun = imageTool().execute({ prompt: "A crown" }, stopController.signal);
  await imageRequestStarted;
  stopController.abort();
  await assert.rejects(toolRun);
  assert.equal((imageRequestSignal as AbortSignal | null)?.aborted, true);
});

test("should_hand_the_image_itself_to_a_chat_model_that_can_see", async () => {
  const describeRequestBodies: Record<string, unknown>[] = [];
  const seeingChatModel = { ...VISION_MODEL, id: "chat-model" };
  installImageDaemon({ models: [seeingChatModel, IMAGE_MODEL, VISION_MODEL], describeRequestBodies });
  const toolOutput = await imageTool().execute({ prompt: "A rose in Verona at dusk" }, new AbortController().signal, TOOL_CONTEXT);
  assert.deepEqual(toolOutput.imageForModel, { base64: "iVBORw0KGgo=", mimeType: "image/png" });
  assert.match(toolOutput.text, /attached right after this result/);
  assert.equal(describeRequestBodies.length, 0, "no second model describes it: the chat model looks itself");
});

test("should_have_another_vision_model_look_for_a_text_only_chat_model", async () => {
  const describeRequestBodies: Record<string, unknown>[] = [];
  installImageDaemon({ models: [CHAT_MODEL, IMAGE_MODEL, VISION_MODEL], imageDescription: "A rose with three stems.", describeRequestBodies });
  const toolOutput = await imageTool().execute({ prompt: "A rose in Verona at dusk" }, new AbortController().signal, TOOL_CONTEXT);
  assert.equal(toolOutput.imageForModel, undefined, "a text-only model is never sent pixels");
  assert.match(toolOutput.text, /vision-model looked at it for you/);
  assert.match(toolOutput.text, /A rose with three stems\./);
  assert.equal(describeRequestBodies[0]?.["model"], "vision-model");
  const sentContent = JSON.stringify(describeRequestBodies[0]?.["messages"]);
  assert.match(sentContent, /data:image\/png;base64,iVBORw0KGgo=/, "the generated image itself is described");
  assert.match(sentContent, /Prompt: A rose in Verona at dusk/, "the vision model is told what was asked for");
});

test("should_tell_a_text_only_model_it_cannot_see_when_no_vision_model_is_installed", async () => {
  installImageDaemon({ models: [CHAT_MODEL, IMAGE_MODEL] });
  const toolOutput = await imageTool().execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT);
  assert.equal(toolOutput.imageForModel, undefined);
  assert.match(toolOutput.text, /cannot see it; do not describe/);
});

test("should_keep_the_image_and_say_so_when_looking_at_it_fails", async () => {
  const storedImages: string[] = [];
  installImageDaemon({ models: [IMAGE_MODEL, VISION_MODEL], imageDescription: 503 });
  const toolOutput = await imageTool(storedImages).execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT);
  assert.equal(toolOutput.generatedImageName, STORED_IMAGE_NAME, "the image the user sees is still reported");
  assert.match(toolOutput.text, /Looking at the image failed/);
  assert.match(toolOutput.text, /do not describe/);
});

test("should_recognise_a_jpeg_and_default_to_png", () => {
  assert.equal(imageMimeType("/9j/4AAQSkZJRg=="), "image/jpeg");
  assert.equal(imageMimeType("iVBORw0KGgo="), "image/png");
  assert.equal(imageMimeType(""), "image/png");
});

test("should_keep_the_stored_image_when_the_vision_model_list_cannot_be_read", async () => {
  const storedImages: string[] = [];
  installImageDaemon({ models: [CHAT_MODEL, IMAGE_MODEL, VISION_MODEL], failModelListAfter: 1 });
  const toolOutput = await imageTool(storedImages).execute({ prompt: "A crown" }, new AbortController().signal, TOOL_CONTEXT);
  assert.equal(toolOutput.generatedImageName, STORED_IMAGE_NAME, "the image on screen is still reported");
  assert.equal(storedImages.length, 1);
  assert.match(toolOutput.text, /cannot see it; do not describe/);
});
