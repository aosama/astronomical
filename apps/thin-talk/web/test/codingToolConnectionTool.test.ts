import assert from "node:assert/strict";
import { test } from "node:test";
import type { SessionBridge } from "../src/bridge/SessionBridge";
import { CodingToolConnectionTool } from "../src/groundcontrol/CodingToolConnectionTool";

/** A bridge whose host answers a connect call with a fixed record, and
 * which keeps what it was asked. */
function connectingBridge(hostAnswer: Record<string, string>): { bridge: SessionBridge; requests: Array<{ toolName: string; action: string }> } {
  const requests: Array<{ toolName: string; action: string }> = [];
  const bridge = {
    connectCodingTool: async (toolName: string, action: string) => {
      requests.push({ toolName, action });
      return hostAnswer;
    },
  } as unknown as SessionBridge;
  return { bridge, requests };
}

const NO_STOP = new AbortController().signal;

test("should_ask_the_host_to_connect_the_named_tool_and_pass_on_what_happened", async () => {
  const { bridge, requests } = connectingBridge({ outcome: "connected", tool: "Pi", file: "~/.pi/agent/models.json", nextStep: "Start pi again." });
  const report = await new CodingToolConnectionTool(bridge).execute({ tool: "pi" }, NO_STOP);
  assert.deepEqual(requests, [{ toolName: "pi", action: "connect" }]);
  assert.match(report, /Pi is connected.*~\/\.pi\/agent\/models\.json.*Start pi again\./);
});

test("should_ask_for_an_undo_only_when_told_to_and_report_each_quiet_ending", async () => {
  const { bridge, requests } = connectingBridge({ outcome: "undone", tool: "Grok CLI", file: "~/.grok/config.toml" });
  assert.match(await new CodingToolConnectionTool(bridge).execute({ tool: "grok_cli", action: "undo" }, NO_STOP), /back as they were/);
  assert.deepEqual(requests, [{ toolName: "grok_cli", action: "undo" }]);
  const alreadyConnected = connectingBridge({ outcome: "alreadyConnected", tool: "OpenCode", nextStep: "Reopen it." });
  assert.match(await new CodingToolConnectionTool(alreadyConnected.bridge).execute({ tool: "opencode", action: "anything" }, NO_STOP), /already connected.*Reopen it\./);
  assert.equal(alreadyConnected.requests[0]?.action, "connect");
  const nothingToUndo = connectingBridge({ outcome: "nothingToUndo", tool: "Pi" });
  assert.match(await new CodingToolConnectionTool(nothingToUndo.bridge).execute({ tool: "pi", action: "undo" }, NO_STOP), /nothing to put back/);
});

test("should_check_without_changing_and_say_what_a_tool_is_missing_or_still_lists", async () => {
  const outOfDate = connectingBridge({ outcome: "outOfDate", tool: "Pi", missing: "Brand-New", stale: "Gone-Model, Other-Gone" });
  const report = await new CodingToolConnectionTool(outOfDate.bridge).execute({ tool: "pi", action: "check" }, NO_STOP);
  assert.deepEqual(outOfDate.requests, [{ toolName: "pi", action: "check" }]);
  assert.match(report, /does not list these models Astronomical has: Brand-New; and it still lists these models Astronomical no longer has: Gone-Model, Other-Gone\. Nothing was changed/);
  const movedAddress = connectingBridge({ outcome: "outOfDate", tool: "Pi", missing: "", stale: "" });
  assert.match(await new CodingToolConnectionTool(movedAddress.bridge).execute({ tool: "pi", action: "check" }, NO_STOP), /address or details/);
  const upToDate = connectingBridge({ outcome: "upToDate", tool: "Grok CLI" });
  assert.match(await new CodingToolConnectionTool(upToDate.bridge).execute({ tool: "grok_cli", action: "check" }, NO_STOP), /Nothing needs changing/);
  const notConnected = connectingBridge({ outcome: "notConnected", tool: "Pi", file: "~/.pi/agent/models.json" });
  assert.match(await new CodingToolConnectionTool(notConnected.bridge).execute({ tool: "pi", action: "check" }, NO_STOP), /is not connected/);
});

test("should_report_a_refusal_or_a_failure_as_a_step_that_did_not_happen", async () => {
  const refusingTool = new CodingToolConnectionTool(connectingBridge({ outcome: "refused", tool: "Pi" }).bridge);
  await assert.rejects(refusingTool.execute({ tool: "pi" }, NO_STOP), /chose not to allow "Connecting a coding tool", so it did not happen\..*Pi's settings were not changed; tell them they can ask to connect Pi/);
  const failingTool = new CodingToolConnectionTool(connectingBridge({ outcome: "notPossible", reason: "No chat model yet." }).bridge);
  await assert.rejects(failingTool.execute({ tool: "pi" }, NO_STOP), /No chat model yet\./);
  await assert.rejects(new CodingToolConnectionTool(connectingBridge({}).bridge).execute({ tool: "pi" }, NO_STOP), /Nothing was changed/);
});

test("should_never_reach_the_host_for_a_tool_it_does_not_offer", async () => {
  const { bridge, requests } = connectingBridge({ outcome: "connected" });
  await assert.rejects(new CodingToolConnectionTool(bridge).execute({ tool: "zed" }, NO_STOP), /opencode, pi, grok_cli/);
  await assert.rejects(new CodingToolConnectionTool(bridge).execute({}, NO_STOP), /Only these tools/);
  assert.deepEqual(requests, []);
});
