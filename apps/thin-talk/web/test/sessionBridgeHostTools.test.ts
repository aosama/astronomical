import assert from "node:assert/strict";
import { test } from "node:test";
import type { SessionBridgeRequest } from "../src/bridge/SessionBridgeRequest";
import { scriptedBridge } from "./support/scriptedBridge";

async function hostToolUseFor(hostAnswer: unknown): Promise<unknown> {
  return scriptedBridge({ useHostTool: hostAnswer }).useHostTool("search_conversations", "c1", new AbortController().signal);
}

test("should_read_each_host_outcome", async () => {
  assert.deepEqual(await hostToolUseFor({ outcome: "approved" }), { outcome: "approved" });
  assert.deepEqual(await hostToolUseFor({ outcome: "refused" }), { outcome: "refused" });
  assert.deepEqual(await hostToolUseFor({ outcome: "cancelled" }), { outcome: "cancelled" });
  assert.deepEqual(await hostToolUseFor({ outcome: "unavailable", reason: "closed" }), { outcome: "unavailable", reason: "closed" });
  assert.deepEqual(await hostToolUseFor({ outcome: "unavailable" }), { outcome: "unavailable", reason: "unknown" });
});

test("should_reject_an_unknown_outcome_including_the_retired_file_answers", async () => {
  await assert.rejects(hostToolUseFor({ outcome: "maybe" }), /unknown tool outcome/);
  await assert.rejects(hostToolUseFor(null), /unknown tool outcome/);
  await assert.rejects(hostToolUseFor({ outcome: "chosen", fileName: "a.txt", text: "hi" }), /unknown tool outcome/);
  await assert.rejects(hostToolUseFor({ outcome: "nothingChosen" }), /unknown tool outcome/);
});

test("should_not_call_the_host_when_already_stopped", async () => {
  const sentOps: string[] = [];
  const stopController = new AbortController();
  stopController.abort();
  const bridge = scriptedBridge({ useHostTool: { outcome: "approved" } });
  const originalPost = (bridge as unknown as { post: (request: { op: string }) => void }).post;
  (bridge as unknown as { post: (request: { op: string }) => void }).post = (request) => {
    sentOps.push(request.op);
    originalPost(request);
  };
  await assert.rejects(bridge.useHostTool("search_conversations", "c1", stopController.signal), /was stopped/);
  assert.deepEqual(sentOps, []);
});

test("should_ask_the_host_to_connect_a_coding_tool_and_keep_only_its_text_fields", async () => {
  const sentRequests: SessionBridgeRequest[] = [];
  const bridge = scriptedBridge({ connectCodingTool: { outcome: "connected", tool: "Pi", modelCount: 3, nextStep: null } }, sentRequests);
  assert.deepEqual(await bridge.connectCodingTool("pi", "connect", new AbortController().signal), { outcome: "connected", tool: "Pi" });
  assert.deepEqual(sentRequests[0]?.payload, { toolName: "pi", action: "connect" });
});

test("should_answer_with_no_fields_when_the_host_sends_nothing_usable", async () => {
  assert.deepEqual(await scriptedBridge({ connectCodingTool: null }).connectCodingTool("pi", "check", new AbortController().signal), {});
});
