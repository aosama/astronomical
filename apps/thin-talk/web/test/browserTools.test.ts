import assert from "node:assert/strict";
import { test } from "node:test";
import { BROWSER_OPEN_TOOL_NAME, browserTools } from "../src/browser/BrowserTools";
import { YOUTUBE_TRANSCRIPT_TOOL_NAME, YouTubeTranscriptTool } from "../src/browser/YouTubeTranscriptTool";
import type { SessionBridge } from "../src/bridge/SessionBridge";
import { astroInstructions } from "../src/astro/AstroRole";
import { handleSessionCall } from "../src/preview/handleSessionCall";
import type { SessionStoreAdapter } from "../src/preview/handleSessionCall";
import { SessionBridgeOp } from "../src/bridge/SessionBridgeOp";
import { HostCommandRouter } from "../src/bridge/HostCommandRouter";

const CONTEXT = { conversationID: "conv-1", modelID: "test-model" };

function fakeBridge(answer: Record<string, string>): { bridge: SessionBridge; calls: Array<{ name: string; args: Record<string, unknown> }> } {
  const calls: Array<{ name: string; args: Record<string, unknown> }> = [];
  const bridge = {
    useBrowserTool: async (name: string, args: Record<string, unknown>) => {
      calls.push({ name, args });
      return answer;
    },
  } as unknown as SessionBridge;
  return { bridge, calls };
}

test("should_expose_six_sequential_browser_tools_and_forward_arguments", async () => {
  const { bridge, calls } = fakeBridge({ outcome: "done", text: "Title: Example" });
  const tools = browserTools(bridge);
  assert.deepEqual(
    tools.map((tool) => tool.name),
    ["browser_open", "browser_read", "browser_click", "browser_type", "browser_scroll", "browser_back"],
  );
  assert.equal(tools.every((tool) => tool.needsUserAttention === true), true);
  assert.equal(tools.find((tool) => tool.name === "browser_read")?.maxResultCharacters, 28 * 1024);

  const openTool = tools[0]!;
  const output = await openTool.execute({ url: "https://example.com" }, new AbortController().signal, CONTEXT);
  assert.equal(output, "Title: Example");
  assert.deepEqual(calls, [{ name: "browser_open", args: { url: "https://example.com" } }]);
});

test("should_surface_unsuccessful_and_rejected_browser_tool_outcomes", async () => {
  const failed = browserTools(fakeBridge({ outcome: "done", ranUnsuccessfully: "true", text: "Element missing" }).bridge)[2]!;
  const failedOutput = await failed.execute({ ref: "e99" }, new AbortController().signal, CONTEXT);
  assert.deepEqual(failedOutput, { text: "Element missing", ranUnsuccessfully: true });

  const refused = browserTools(fakeBridge({ outcome: "refused" }).bridge)[0]!;
  await assert.rejects(() => refused.execute({ url: "https://example.com" }, new AbortController().signal, CONTEXT));

  await assert.rejects(
    () => refused.execute({ url: "https://example.com" }, new AbortController().signal, { conversationID: null, modelID: "m" }),
    /no conversation is open/i,
  );
});

test("should_include_side_browser_guidance_only_when_offered", () => {
  const withoutBrowser = astroInstructions(["get_current_time"]);
  assert.doesNotMatch(withoutBrowser, new RegExp(BROWSER_OPEN_TOOL_NAME));
  assert.match(withoutBrowser, /open web pages/);

  const withBrowserNoWorkFolder = astroInstructions([BROWSER_OPEN_TOOL_NAME]);
  assert.match(withBrowserNoWorkFolder, new RegExp(BROWSER_OPEN_TOOL_NAME));
  assert.match(withBrowserNoWorkFolder, /live internet access/i);
  assert.doesNotMatch(withBrowserNoWorkFolder, /cannot[^.\n]*open web pages/i);
  assert.match(withBrowserNoWorkFolder, /You cannot run code/);

  const withNoTools = astroInstructions([]);
  assert.match(withNoTools, /open web pages/);
  assert.doesNotMatch(withNoTools, /live internet access/i);
});

test("should_report_side_browser_unavailable_in_preview_shim_and_route_close_command", () => {
  const adapter = {} as SessionStoreAdapter;
  const answer = handleSessionCall(SessionBridgeOp.USE_BROWSER_TOOL, { toolName: "browser_open" }, adapter) as Record<string, string>;
  assert.equal(answer["outcome"], "unavailable");
  assert.equal(handleSessionCall(SessionBridgeOp.SET_BROWSER_PANE_OPEN, { isOpen: false }, adapter), null);
  const ytAnswer = handleSessionCall(SessionBridgeOp.GET_YOUTUBE_TRANSCRIPT, {}, adapter) as Record<string, string>;
  assert.equal(ytAnswer["outcome"], "unavailable");

  let closed = false;
  const router = new HostCommandRouter({
    newChat: () => undefined,
    toggleSidebar: () => undefined,
    stopGenerating: () => undefined,
    copyLastAnswer: () => undefined,
    deleteConversation: () => undefined,
    exportConversation: () => undefined,
    focusComposer: () => undefined,
    openSettings: () => undefined,
    toggleAstro: () => undefined,
    fillDraft: () => undefined,
    selectChatModel: () => undefined,
    setTitlebarInset: () => undefined,
    closeDocumentPane: () => {
      closed = true;
    },
  });
  assert.equal(router.run({ name: "closeDocumentPane" }), true);
  assert.equal(closed, true);
});

test("should_forward_youtube_transcript_tool_arguments_and_handle_errors", async () => {
  const calls: Array<Record<string, unknown>> = [];
  const bridge = {
    getYouTubeTranscript: async (args: Record<string, unknown>) => {
      calls.push(args);
      return args["url_or_id"] === "bad"
        ? { outcome: "done", ranUnsuccessfully: "true", text: "Invalid video ID" }
        : { outcome: "done", text: "Title: Demo\n\nHello world" };
    },
  } as unknown as SessionBridge;

  const tool = new YouTubeTranscriptTool(bridge);
  assert.equal(tool.name, YOUTUBE_TRANSCRIPT_TOOL_NAME);
  assert.equal(tool.maxResultCharacters, 140_000);
  const ok = await tool.execute({ url_or_id: "https://youtu.be/RsK_2eLVZH8", language: "en" }, new AbortController().signal, CONTEXT);
  assert.equal(ok, "Title: Demo\n\nHello world");
  assert.deepEqual(calls[0], { url_or_id: "https://youtu.be/RsK_2eLVZH8", language: "en" });

  // Scales default chunk budget to smaller model context windows, caps at 100k, and preserves explicit max_characters.
  await tool.execute({ url_or_id: "RsK_2eLVZH8" }, new AbortController().signal, { ...CONTEXT, contextWindowTokens: 16_384 });
  assert.equal(calls[1]?.["max_characters"], 26_214);
  await tool.execute({ url_or_id: "RsK_2eLVZH8" }, new AbortController().signal, { ...CONTEXT, contextWindowTokens: 262_144 });
  assert.equal(calls[2]?.["max_characters"], 100_000);
  await tool.execute({ url_or_id: "RsK_2eLVZH8", max_characters: 50_000 }, new AbortController().signal, { ...CONTEXT, contextWindowTokens: 16_384 });
  assert.equal(calls[3]?.["max_characters"], 50_000);

  const bad = await tool.execute({ url_or_id: "bad" }, new AbortController().signal, CONTEXT);
  assert.deepEqual(bad, { text: "Invalid video ID", ranUnsuccessfully: true });

  assert.doesNotMatch(astroInstructions(["get_current_time"]), new RegExp(YOUTUBE_TRANSCRIPT_TOOL_NAME));
  assert.match(astroInstructions([YOUTUBE_TRANSCRIPT_TOOL_NAME]), /Status is INCOMPLETE.*until Status is COMPLETE/s);
});
