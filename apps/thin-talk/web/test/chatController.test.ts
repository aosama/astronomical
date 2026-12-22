import { ImageModelDirectory } from "../src/models/ImageModelDirectory";
import { OTHER_COPY_RUNNING_NOTICE } from "../src/chat/OtherCopyAnsweredError";
import { ImageModelSelection } from "../src/models/ImageModelSelection";
import assert from "node:assert/strict";
import { test } from "node:test";
import { AppConfig } from "../src/boot/AppConfig";
import { ChatController } from "../src/chat/ChatController";
import { ENGINE_START_PATIENCE } from "../src/boot/StartUpAttempts";
import { WAITING_FOR_ENGINE_NOTICE } from "../src/models/LoadNotice";
import { ChatMessageState } from "../src/chat/ChatMessageState";
import type { ComposerState } from "../src/composer/ComposerState";
import type { ChatStreamer, ChatStreamRequest } from "../src/chat/ChatStreamer";
import { DaemonClient } from "../src/daemon/DaemonClient";
import { HostChannel } from "../src/bridge/HostChannel";
import { SessionBridge } from "../src/bridge/SessionBridge";
import { SessionStore } from "../src/chat/SessionStore";
import { ToolStep, ToolStepState } from "../src/agent/ToolStep";
import { installDom, waitFor } from "./support/dom";
import { defaultFakeModel, FakeDaemon } from "./support/fakeDaemon";
import type { FakeDaemonOptions } from "./support/fakeDaemon";
import { FAKE_STORED_IMAGE_NAME, FakeSessionHost } from "./support/fakeHost";
import { DAEMON_BASE_URL } from "./support/journey";

/**
 * Controller behaviour that depends on tool steps: stall detection pauses
 * while a tool runs, and deleting a conversation deletes the images its tools
 * generated. A scripted streamer stands in for the agent loop.
 */

const SHORT_STALL_TIMEOUT_MILLISECONDS = 50;

function imageStep(state: ToolStepState): ToolStep {
  return new ToolStep({
    toolCallID: "call-1",
    toolName: "generate_image",
    label: "Image generation",
    argumentsJSON: '{"prompt":"A rose"}',
    resultText: state === ToolStepState.RUNNING ? "" : "Generated.",
    state,
    generatedImageName: state === ToolStepState.SUCCEEDED ? FAKE_STORED_IMAGE_NAME : null,
  });
}

/** A turn whose one tool runs well past the stall timeout, then answers. */
class SlowToolStreamer implements ChatStreamer {
  public readonly stallTimeoutMilliseconds = SHORT_STALL_TIMEOUT_MILLISECONDS;

  public queueUserMessage(): boolean {
    return false;
  }

  public async streamChat(request: ChatStreamRequest): Promise<void> {
    request.onToolStep(imageStep(ToolStepState.RUNNING));
    // The watchdog polls once a second, so this outlasts at least one poll.
    await new Promise((resolve) => setTimeout(resolve, 1_300));
    request.onToolStep(imageStep(ToolStepState.SUCCEEDED));
    request.onText("Here is your rose.");
  }
}

async function bootController(streamer: ChatStreamer = new SlowToolStreamer()): Promise<{ controller: ChatController; host: FakeSessionHost }> {
  installDom();
  const host = new FakeSessionHost(
    (callId, payload) => window.__thintalkBridge?.resolve(callId, payload),
    (callId, message) => window.__thintalkBridge?.reject(callId, message),
  );
  host.install();
  new FakeDaemon({ daemonBaseURL: DAEMON_BASE_URL, channel: "development", stateDirectory: "~/.astronomical-dev" }).install();
  const config = new AppConfig({ daemonBaseURL: DAEMON_BASE_URL, expectedChannel: "development", expectedStateDirectory: "~/.astronomical-dev" });
  const channel = new HostChannel();
  const bridge = new SessionBridge((request) => channel.postSessionCall(request));
  const client = new DaemonClient(config);
  const controller = new ChatController({
    client,
    streamer,
    bridge,
    store: new SessionStore(bridge),
    imageModelDirectory: new ImageModelDirectory(client),
    imageModelSelection: new ImageModelSelection(),
  });
  await controller.load();
  return { controller, host };
}

test("should_not_report_a_stall_while_a_tool_runs_past_the_stall_timeout", async () => {
  const { controller } = await bootController();
  let latestMessages: { state: ChatMessageState; markdown: string }[] = [];
  let latestNotice: string | null = null;
  controller.subscribe((state) => {
    latestMessages = state.transcript.messages.map((message) => ({ state: message.state, markdown: message.markdown }));
    latestNotice = state.composer.failure != null ? state.composer.failure.message : null;
  });
  controller.send("Draw a rose.");
  await waitFor(() => latestMessages[1]?.state === ChatMessageState.COMPLETE, "the answer to complete");
  assert.equal(latestNotice, null, "no stall failure was shown");
  assert.equal(latestMessages[1]?.markdown, "Here is your rose.");
}, { timeout: 30_000 });

/** A turn that waits well past the stall timeout while delivering keep-alive
 * activity callbacks (simulating SSE keep-alives during ANE compilation or
 * long-prompt prefill), then streams its reply. */
class KeepAliveCompilingStreamer implements ChatStreamer {
  public readonly stallTimeoutMilliseconds = SHORT_STALL_TIMEOUT_MILLISECONDS;

  public queueUserMessage(): boolean {
    return false;
  }

  public async streamChat(request: ChatStreamRequest): Promise<void> {
    for (let tick = 0; tick < 6; tick += 1) {
      await new Promise((resolve) => setTimeout(resolve, 20));
      if (request.signal.aborted) {
        return;
      }
      request.onActivity?.();
    }
    request.onText("Compiled and answered.");
  }
}

test("should_not_report_a_stall_while_keep_alive_activity_continues_past_the_timeout", async () => {
  const { controller } = await bootController(new KeepAliveCompilingStreamer());
  let latestMessages: { state: ChatMessageState; markdown: string }[] = [];
  let latestFailure: string | null = null;
  controller.subscribe((state) => {
    latestMessages = state.transcript.messages.map((message) => ({ state: message.state, markdown: message.markdown }));
    latestFailure = state.composer.failure != null ? state.composer.failure.message : null;
  });
  controller.send("hi");
  await waitFor(() => latestMessages[1]?.state === ChatMessageState.COMPLETE, "the keep-alive answer to complete");
  assert.equal(latestFailure, null, "keep-alive activity must keep the stall watchdog alive");
  assert.equal(latestMessages[1]?.markdown, "Compiled and answered.");
}, { timeout: 30_000 });

/** A silent turn that neither emits activity nor tokens, proving genuine
 * stalls still abort and surface the stall banner. */
class SilentHungStreamer implements ChatStreamer {
  public readonly stallTimeoutMilliseconds = SHORT_STALL_TIMEOUT_MILLISECONDS;

  public queueUserMessage(): boolean {
    return false;
  }

  public async streamChat(request: ChatStreamRequest): Promise<void> {
    await new Promise<void>((resolve) => {
      request.signal.addEventListener("abort", () => resolve(), { once: true });
    });
  }
}

test("should_still_report_a_stall_when_a_stream_goes_completely_silent", async () => {
  const { controller } = await bootController(new SilentHungStreamer());
  let latestFailureHeadline: string | null = null;
  controller.subscribe((state) => {
    latestFailureHeadline = state.composer.failure != null ? state.composer.failure.message : null;
  });
  controller.send("hi");
  await waitFor(() => latestFailureHeadline !== null, "a genuinely silent stream to stall");
  assert.equal(latestFailureHeadline, "The reply stopped arriving.");
}, { timeout: 30_000 });

test("should_delete_a_conversations_generated_images_with_it", async () => {
  const { controller, host } = await bootController();
  let activeSessionID: string | null = null;
  let isAnswered = false;
  controller.subscribe((state) => {
    activeSessionID = state.activeSessionID;
    isAnswered = state.transcript.messages[1]?.state === ChatMessageState.COMPLETE;
  });
  controller.send("Draw a rose.");
  await waitFor(() => isAnswered && activeSessionID != null, "the answer to be saved");
  await controller.deleteSession(activeSessionID ?? "");
  assert.deepEqual(host.deletedGeneratedImageNames, [FAKE_STORED_IMAGE_NAME]);
}, { timeout: 30_000 });

/** A turn that answers each request after a short wait and never takes queued
 * messages itself, so the controller must send them as the next turns. */
class DecliningStreamer implements ChatStreamer {
  public readonly stallTimeoutMilliseconds = 60_000;
  public readonly askedQuestions: string[] = [];

  public queueUserMessage(): boolean {
    return false;
  }

  public async streamChat(request: ChatStreamRequest): Promise<void> {
    const question = request.messages[request.messages.length - 1]?.content ?? "";
    this.askedQuestions.push(question);
    await new Promise((resolve) => setTimeout(resolve, 50));
    if (!request.signal.aborted) {
      request.onText(`Answer to ${question}`);
    }
  }
}

function transcriptOf(controller: ChatController): () => { markdown: string; state: ChatMessageState }[] {
  let latestMessages: { markdown: string; state: ChatMessageState }[] = [];
  controller.subscribe((state) => {
    latestMessages = state.transcript.messages.map((message) => ({ markdown: message.markdown, state: message.state }));
  });
  return () => latestMessages;
}

test("should_queue_a_message_sent_while_answering_and_send_it_next", async () => {
  const streamer = new DecliningStreamer();
  const { controller } = await bootController(streamer);
  const currentTranscript = transcriptOf(controller);
  controller.send("First?");
  controller.send("Second?");
  assert.equal(currentTranscript()[2]?.state, ChatMessageState.QUEUED);
  await waitFor(() => currentTranscript().length === 4 && currentTranscript()[3]?.state === ChatMessageState.COMPLETE, "both answers");
  assert.deepEqual(streamer.askedQuestions, ["First?", "Second?"]);
  assert.deepEqual(currentTranscript().map((message) => message.markdown), ["First?", "Answer to First?", "Second?", "Answer to Second?"]);
}, { timeout: 30_000 });

test("should_mark_queued_messages_not_sent_when_the_user_stops", async () => {
  const streamer = new DecliningStreamer();
  const { controller } = await bootController(streamer);
  const currentTranscript = transcriptOf(controller);
  controller.send("First?");
  controller.send("Never mind?");
  await controller.stop();
  assert.deepEqual(streamer.askedQuestions, ["First?"]);
  assert.equal(currentTranscript().find((message) => message.markdown === "Never mind?")?.state, ChatMessageState.FAILED);
}, { timeout: 30_000 });

/** A turn that fails after a moment, as a daemon refusal would. */
class FailingStreamer implements ChatStreamer {
  public readonly stallTimeoutMilliseconds = 60_000;

  public queueUserMessage(): boolean {
    return false;
  }

  public async streamChat(): Promise<void> {
    await new Promise((resolve) => setTimeout(resolve, 30));
    throw new Error("the daemon refused");
  }
}

test("should_mark_queued_messages_not_sent_when_the_answer_fails", async () => {
  const { controller } = await bootController(new FailingStreamer());
  const currentTranscript = transcriptOf(controller);
  controller.send("First?");
  controller.send("Then this?");
  await waitFor(() => currentTranscript().some((message) => message.markdown === "Then this?" && message.state === ChatMessageState.FAILED), "the queued message to be marked not sent");
}, { timeout: 30_000 });

test("should_not_send_queued_messages_after_starting_a_new_chat", async () => {
  const streamer = new DecliningStreamer();
  const { controller } = await bootController(streamer);
  controller.send("First?");
  controller.send("Queued?");
  await controller.newChat();
  await new Promise((resolve) => setTimeout(resolve, 150));
  assert.deepEqual(streamer.askedQuestions, ["First?"]);
}, { timeout: 30_000 });

test("should_ignore_an_image_model_that_is_not_installed_without_saving", async () => {
  const { controller, host } = await bootController();
  const savesBefore = host.receivedRequests.filter((request) => request.op === "savePrefs").length;

  controller.selectImageModel("not-installed");
  await new Promise((resolve) => setTimeout(resolve, 32));

  assert.equal(host.receivedRequests.filter((request) => request.op === "savePrefs").length, savesBefore);
});

/** Boots a controller against an engine the test can silence and wake, with
 * retries short enough to watch several of them within a test. */
function bootControllerWithEngine(
  engineChannel = "development",
  daemonLibrary: Pick<FakeDaemonOptions, "models" | "libraryCatalog"> = {},
): { controller: ChatController; daemon: FakeDaemon } {
  installDom();
  new FakeSessionHost(
    (callId, payload) => window.__thintalkBridge?.resolve(callId, payload),
    (callId, message) => window.__thintalkBridge?.reject(callId, message),
  ).install();
  const daemon = new FakeDaemon({ daemonBaseURL: DAEMON_BASE_URL, channel: engineChannel, stateDirectory: "~/.astronomical-dev", ...daemonLibrary });
  daemon.install();
  const config = new AppConfig({ daemonBaseURL: DAEMON_BASE_URL, expectedChannel: "development", expectedStateDirectory: "~/.astronomical-dev" });
  const channel = new HostChannel();
  const bridge = new SessionBridge((request) => channel.postSessionCall(request));
  const client = new DaemonClient(config);
  const controller = new ChatController({
    client,
    streamer: new SlowToolStreamer(),
    bridge,
    store: new SessionStore(bridge),
    imageModelDirectory: new ImageModelDirectory(client),
    imageModelSelection: new ImageModelSelection(),
  });
  return { controller, daemon };
}

/** Start-up attempts the engine has seen. The handshake is counted because
 * only a start-up makes one; the model list is also read for the picture pill. */
function startUpAttemptCount(daemon: FakeDaemon): number {
  return daemon.requests.filter((request) => request.url.endsWith("/v1/status")).length;
}

async function withQuickEngineRetries(journey: () => Promise<void>): Promise<void> {
  const realPatience = { ...ENGINE_START_PATIENCE };
  Object.assign(ENGINE_START_PATIENCE, { quickRetryMilliseconds: 10, slowRetryMilliseconds: 10 });
  try {
    await journey();
  } finally {
    Object.assign(ENGINE_START_PATIENCE, realPatience);
  }
}

test("should_list_the_models_by_itself_once_a_silent_engine_starts_answering", async () => {
  await withQuickEngineRetries(async () => {
    const { controller, daemon } = bootControllerWithEngine();
    let listedModelCount = 0;
    let notice: string | null = null;
    let silentEngineNoticeAsksForAction: boolean | undefined;
    controller.subscribe((state) => {
      listedModelCount = state.composer.models.length;
      notice = state.transcript.notice;
      silentEngineNoticeAsksForAction = state.transcript.noticeAsksForAction;
    });
    daemon.modelsUnreachable = true;
    await controller.load();
    assert.equal(listedModelCount, 0, "a silent engine lists no model");
    assert.equal(notice, WAITING_FOR_ENGINE_NOTICE, "the window says it is waiting, not the browser's error text");
    assert.equal(silentEngineNoticeAsksForAction, false, "a wait that ends by itself stays in quiet print");

    daemon.modelsUnreachable = false;

    await waitFor(() => listedModelCount > 0, "the models to appear without a relaunch");
    assert.equal(notice, null, "the failure notice goes once the engine answers");
  });
}, { timeout: 30_000 });

test("should_keep_asking_while_the_engine_stays_silent", async () => {
  await withQuickEngineRetries(async () => {
    const { controller, daemon } = bootControllerWithEngine();
    let listedModelCount = 0;
    controller.subscribe((state) => {
      listedModelCount = state.composer.models.length;
    });
    daemon.modelsUnreachable = true;
    await controller.load();

    await waitFor(() => startUpAttemptCount(daemon) >= 4, "several more asks of a silent engine");

    assert.equal(listedModelCount, 0, "no model is listed while the engine stays silent");
    daemon.modelsUnreachable = false;
    await waitFor(() => listedModelCount > 0, "the retries to end with the engine's answer");
  });
}, { timeout: 30_000 });

test("should_stop_asking_once_the_engine_has_answered", async () => {
  await withQuickEngineRetries(async () => {
    const { controller, daemon } = bootControllerWithEngine();
    let listedModelCount = 0;
    controller.subscribe((state) => {
      listedModelCount = state.composer.models.length;
    });
    daemon.modelsUnreachable = true;
    await controller.load();
    daemon.modelsUnreachable = false;
    await waitFor(() => listedModelCount > 0, "the engine's answer");
    const attemptCountWhenAnswered = startUpAttemptCount(daemon);

    await new Promise((resolve) => setTimeout(resolve, 100));

    assert.equal(startUpAttemptCount(daemon), attemptCountWhenAnswered, "an answered window asks no more");
  });
}, { timeout: 30_000 });

test("should_run_one_start_up_when_a_model_lands_while_a_retry_is_due", async () => {
  await withQuickEngineRetries(async () => {
    const { controller, daemon } = bootControllerWithEngine();
    let listedModelCount = 0;
    controller.subscribe((state) => {
      listedModelCount = state.composer.models.length;
    });
    daemon.modelsUnreachable = true;
    await controller.load();
    const attemptCountWhileSilent = startUpAttemptCount(daemon);
    daemon.modelsUnreachable = false;

    await Promise.all([controller.refreshChatModels(), controller.refreshChatModels()]);

    assert.ok(listedModelCount > 0, "the landed model is listed");
    assert.equal(startUpAttemptCount(daemon), attemptCountWhileSilent + 1, "the two callers shared one start-up");
  });
}, { timeout: 30_000 });

test("should_not_retry_a_start_up_that_succeeded_first_time", async () => {
  await withQuickEngineRetries(async () => {
    const { controller, daemon } = bootControllerWithEngine();
    await controller.load();
    const attemptCountAfterLoad = startUpAttemptCount(daemon);

    await new Promise((resolve) => setTimeout(resolve, 100));

    assert.equal(startUpAttemptCount(daemon), attemptCountAfterLoad);
  });
}, { timeout: 30_000 });

test("should_say_another_copy_is_running_and_carry_on_once_it_lets_go_of_the_address", async () => {
  await withQuickEngineRetries(async () => {
    const { controller, daemon } = bootControllerWithEngine();
    let listedModelCount = 0;
    let notice: string | null = null;
    let noticeAsksForAction: boolean | undefined;
    controller.subscribe((state) => {
      listedModelCount = state.composer.models.length;
      notice = state.transcript.notice;
      noticeAsksForAction = state.transcript.noticeAsksForAction;
    });
    // The direct download and the App Store version share one address but
    // keep their files apart, so the other copy reports another folder.
    daemon.reportedStateDirectory = "~/.astronomical";
    await controller.load();
    assert.equal(notice, OTHER_COPY_RUNNING_NOTICE, "the window explains it in plain words");
    assert.equal(noticeAsksForAction, true, "only the person can end this, so the notice is drawn to be read");
    assert.equal(listedModelCount, 0, "the other copy's models are not shown as this one's");

    daemon.reportedStateDirectory = "~/.astronomical-dev";

    await waitFor(() => listedModelCount > 0, "the models to appear once this app's own engine answers");
    assert.equal(notice, null);
    assert.equal(noticeAsksForAction, false);
  });
}, { timeout: 30_000 });

test("should_treat_an_engine_of_another_channel_as_another_copy", async () => {
  await withQuickEngineRetries(async () => {
    const { controller } = bootControllerWithEngine("stable");
    let notice: string | null = null;
    controller.subscribe((state) => {
      notice = state.transcript.notice;
    });
    await controller.load();
    assert.equal(notice, OTHER_COPY_RUNNING_NOTICE);
  });
}, { timeout: 30_000 });

test("should_not_keep_asking_an_engine_whose_answer_makes_no_sense", async () => {
  await withQuickEngineRetries(async () => {
    const { controller, daemon } = bootControllerWithEngine();
    let notice: string | null = null;
    controller.subscribe((state) => {
      notice = state.transcript.notice;
    });
    daemon.answersStatusWithNonsense = true;
    await controller.load();
    const attemptCountAfterLoad = startUpAttemptCount(daemon);

    await new Promise((resolve) => setTimeout(resolve, 100));

    assert.equal(startUpAttemptCount(daemon), attemptCountAfterLoad, "nonsense is answered the same every time");
    assert.match(notice ?? "", /unexpected response/);
  });
}, { timeout: 30_000 });

function selectedChatModelOf(controller: ChatController): () => string | null {
  let selectedModelID: string | null = null;
  controller.subscribe((publishedState) => {
    selectedModelID = publishedState.composer.selectedModelID;
  });
  return () => selectedModelID;
}

test("should_open_on_the_model_the_host_names_even_one_installed_after_the_window_started", async () => {
  const { controller, daemon } = bootControllerWithEngine();
  await controller.load();
  const selectedModelID = selectedChatModelOf(controller);
  (daemon as unknown as { installedModels: unknown[] }).installedModels.push({
    id: "freshly-downloaded-model", input_modalities: ["text"], supported_endpoints: ["/v1/chat/completions"],
  });

  await controller.chooseModelFromHost("freshly-downloaded-model");

  assert.equal(selectedModelID(), "freshly-downloaded-model", "the list is read again, then the model is chosen");
});

test("should_keep_the_current_model_when_the_host_names_one_the_engine_does_not_serve", async () => {
  const { controller } = bootControllerWithEngine();
  await controller.load();
  const selectedModelID = selectedChatModelOf(controller);
  controller.selectModel("fake-chat-model");

  await controller.chooseModelFromHost("not-a-served-model");

  assert.equal(selectedModelID() ?? "fake-chat-model", "fake-chat-model");
});

/** A chat model and an image model, with a Library catalog that names both,
 * so the model descriptions and the image list each have a reason to read it. */
const CHAT_AND_IMAGE_LIBRARY: Pick<FakeDaemonOptions, "models" | "libraryCatalog"> = {
  models: [defaultFakeModel(), { id: "flux2-klein-4b-4bit", input_modalities: ["text"], supported_endpoints: ["/v1/images/generations"] }],
  libraryCatalog: {
    entries: [
      { requestable_model_id: "fake-chat-model", approximate_size_bytes: 1024 * 1024 * 1024 },
      { role: "image_generation", get_started: true, requestable_model_id: "flux2-klein-4b-4bit" },
    ],
  },
};

function catalogReadCount(daemon: FakeDaemon): number {
  return daemon.requests.filter((request) => request.url.endsWith("/v1/library/catalog")).length;
}

/** A controller whose start-up reads have all finished, so a test counts only
 * the reads its own call makes. */
async function settledControllerWithChatAndImageModels(): Promise<{ controller: ChatController; daemon: FakeDaemon }> {
  const booted = bootControllerWithEngine("development", CHAT_AND_IMAGE_LIBRARY);
  await booted.controller.load();
  await booted.controller.refreshImageModels();
  return booted;
}

test("should_read_the_catalog_once_when_the_model_panel_opens", async () => {
  const { controller, daemon } = await settledControllerWithChatAndImageModels();
  const readsBefore = catalogReadCount(daemon);

  await controller.refreshImageModels();

  assert.equal(catalogReadCount(daemon) - readsBefore, 1, "the descriptions and the image list share one read");
});

test("should_read_the_catalog_once_when_a_model_lands", async () => {
  const { controller, daemon } = await settledControllerWithChatAndImageModels();
  const readsBefore = catalogReadCount(daemon);

  await controller.refreshInstalledModels();

  assert.equal(catalogReadCount(daemon) - readsBefore, 1, "chat list, image list and descriptions share one read");
});

test("should_fill_in_model_facts_and_the_image_pick_after_a_model_lands", async () => {
  const { controller } = await settledControllerWithChatAndImageModels();
  let latestComposer: ComposerState | null = null;
  controller.subscribe((publishedState) => { latestComposer = publishedState.composer; });

  await controller.refreshInstalledModels();

  const composer = latestComposer as ComposerState | null;
  assert.deepEqual(composer?.models.map((model) => model.id), ["fake-chat-model"]);
  assert.equal(composer?.modelDescriptions.has("fake-chat-model"), true);
  assert.equal(composer?.imageModels[0]?.isImageGenerationPick, true);
});

test("should_still_read_the_catalog_when_the_model_panel_opens_with_no_image_model", async () => {
  const { controller, daemon } = bootControllerWithEngine();
  await controller.load();
  await controller.refreshImageModels();
  const readsBefore = catalogReadCount(daemon);

  await controller.refreshImageModels();

  assert.equal(catalogReadCount(daemon) - readsBefore, 1, "the descriptions still read it; the image list has nothing to name");
});

test("should_read_the_catalog_once_when_a_model_lands_in_a_window_whose_start_up_failed", async () => {
  const { controller, daemon } = bootControllerWithEngine("development", CHAT_AND_IMAGE_LIBRARY);
  daemon.modelsUnreachable = true;
  await controller.load();
  daemon.modelsUnreachable = false;
  const readsBefore = catalogReadCount(daemon);

  await controller.refreshInstalledModels();
  // The start-up lists the image models without waiting for them; let that finish.
  await new Promise((resolve) => setTimeout(resolve, 32));

  assert.equal(catalogReadCount(daemon), readsBefore + 1);
});

test("should_not_persist_unknown_model_id_from_host_or_abandon_chat_on_failed_archive", async () => {
  const { controller, host } = await bootController();
  const prefsBefore = host.receivedRequests.filter((request) => request.op === "savePrefs").length;
  await controller.chooseModelFromHost("does-not-exist");
  const prefsAfter = host.receivedRequests.filter((request) => request.op === "savePrefs");
  assert.equal(prefsAfter.length, prefsBefore, "unknown model ID must not overwrite saved preferences");

  // Failed archive on the active session must keep the conversation open and surface a failure.
  let latestState: { activeSessionID: string | null; failureMessage: string | null } = {
    activeSessionID: null,
    failureMessage: null,
  };
  controller.subscribe((state) => {
    latestState = {
      activeSessionID: state.activeSessionID,
      failureMessage: state.composer.failure?.message ?? null,
    };
  });
  const failingBridge = {
    list: async () => [],
    load: async () => null,
    save: async () => {
      throw new Error("disk read-only");
    },
    delete: async () => undefined,
    rename: async () => undefined,
    loadPrefs: async () => null,
    savePrefs: async () => undefined,
    storeGeneratedImage: async () => ({ imageName: FAKE_STORED_IMAGE_NAME }),
    deleteGeneratedImages: async () => undefined,
  } as unknown as SessionBridge;
  const failingStore = new SessionStore(failingBridge);
  const config = new AppConfig({ daemonBaseURL: DAEMON_BASE_URL, expectedChannel: "development", expectedStateDirectory: "~/.astronomical-dev" });
  const client = new DaemonClient(config);
  const failingController = new ChatController({
    client,
    streamer: new SlowToolStreamer(),
    bridge: failingBridge,
    store: failingStore,
    imageModelDirectory: new ImageModelDirectory(client),
    imageModelSelection: new ImageModelSelection(),
  });
  failingController.subscribe((state) => {
    latestState = {
      activeSessionID: state.activeSessionID,
      failureMessage: state.composer.failure?.message ?? null,
    };
  });
  await failingController.load();
  const activeID = failingStore.activeSessionID()!;
  await failingController.setSessionArchived(activeID, true);
  assert.equal(failingStore.activeSessionID(), activeID, "failed archive must not reset active conversation");
  assert.ok(latestState.failureMessage !== null, "failed archive must surface an error");
});

test("should_lock_attachment_send_and_clean_up_orphaned_images_when_session_switches", async () => {
  installDom();
  new FakeDaemon({
    daemonBaseURL: DAEMON_BASE_URL,
    channel: "development",
    stateDirectory: "~/.astronomical-dev",
    models: [{ ...defaultFakeModel(), input_modalities: ["text", "image"] }],
  }).install();
  let releaseImageStore!: (stored: { imageName: string }) => void;
  const deletedImages: string[][] = [];
  const bridge = {
    list: async () => [],
    load: async () => null,
    save: async () => undefined,
    delete: async () => undefined,
    rename: async () => undefined,
    loadPrefs: async () => null,
    savePrefs: async () => undefined,
    storeGeneratedImage: () =>
      new Promise<{ imageName: string }>((resolve) => {
        releaseImageStore = resolve;
      }),
    deleteGeneratedImages: async (names: readonly string[]) => {
      deletedImages.push([...names]);
    },
  } as unknown as SessionBridge;
  const config = new AppConfig({ daemonBaseURL: DAEMON_BASE_URL, expectedChannel: "development", expectedStateDirectory: "~/.astronomical-dev" });
  const client = new DaemonClient(config);
  let streamCalls = 0;
  const streamer: ChatStreamer = {
    stallTimeoutMilliseconds: 60_000,
    queueUserMessage: () => false,
    streamChat: async () => {
      streamCalls += 1;
    },
  };
  const controller = new ChatController({
    client,
    streamer,
    bridge,
    store: new SessionStore(bridge),
    imageModelDirectory: new ImageModelDirectory(client),
    imageModelSelection: new ImageModelSelection(),
  });
  await controller.load();

  let acceptedCount = 0;
  const imageAttachment = {
    id: "img-1",
    kind: "image" as const,
    label: "photo.png",
    mimeType: "image/png" as const,
    base64: "AA==",
    previewDataURL: "data:image/png;base64,AA==",
    byteCount: 2,
  };
  assert.equal(controller.send("Look at this", [imageAttachment], () => { acceptedCount += 1; }), true);
  // Second send while first attachment persistence is in flight is refused.
  assert.equal(controller.send("Double send"), false);
  // Switch to a new chat before persistence finishes.
  await controller.newChat();
  releaseImageStore({ imageName: FAKE_STORED_IMAGE_NAME });
  await new Promise((resolve) => setTimeout(resolve, 10));

  assert.equal(acceptedCount, 0, "aborted attachment send must not clear draft");
  assert.equal(streamCalls, 0, "aborted attachment send must not stream into the new chat");
  assert.deepEqual(deletedImages, [[FAKE_STORED_IMAGE_NAME]], "orphaned stored image must be deleted");
});
