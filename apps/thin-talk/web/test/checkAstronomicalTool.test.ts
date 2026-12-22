import assert from "node:assert/strict";
import { test } from "node:test";
import type { SessionBridge } from "../src/bridge/SessionBridge";
import { CheckAstronomicalTool } from "../src/groundcontrol/CheckAstronomicalTool";
import { CodingToolConnectionTool } from "../src/groundcontrol/CodingToolConnectionTool";
import { DAEMON_BASE_URL } from "./support/scriptedChatFetch";

test("should_report_each_part_of_the_app_and_say_which_could_not_be_read", async () => {
  const longModelList = { data: "m".repeat(7_000) };
  const checkAstronomical = new CheckAstronomicalTool({
    daemonBaseURL: DAEMON_BASE_URL,
    fetchFunction: async (requestedURL) => {
      if (requestedURL.endsWith("/v1/status")) {
        return new Response(JSON.stringify({ status: "ready" }), { status: 200 });
      }
      if (requestedURL.endsWith("/v1/models")) {
        return new Response(JSON.stringify(longModelList), { status: 200 });
      }
      throw new Error("connection refused");
    },
  });
  const report = await checkAstronomical.execute();
  assert.match(report, /## Status[^\n]*\n\{"status":"ready"\}/);
  assert.match(report, /## Models on this Mac\n[^\n]{6000} … \(cut short\)/);
  assert.match(report, /## Problems[^\n]*\nCould not be read \(the app did not answer\)\./);
});

test("should_report_every_coding_tool_with_each_check_and_survive_one_that_cannot_be_read", async () => {
  const bridge = {
    connectCodingTool: async (toolName: string) => {
      if (toolName === "grok_cli") {
        throw new Error("the host did not answer");
      }
      return toolName === "pi" ? { outcome: "upToDate", tool: "Pi" } : { outcome: "notConnected", tool: "OpenCode", file: "~/.config/opencode/opencode.json" };
    },
  } as unknown as SessionBridge;
  const connectCodingTool = new CodingToolConnectionTool(bridge);
  const checkAstronomical = new CheckAstronomicalTool({
    daemonBaseURL: DAEMON_BASE_URL,
    fetchFunction: async () => new Response("{}", { status: 200 }),
    readCodingToolStatuses: () => connectCodingTool.statusOfEveryTool(new AbortController().signal),
  });
  const report = await checkAstronomical.execute();
  assert.match(report, /## Coding tools[^\n]*\n- OpenCode is not connected[^\n]*\n- Pi is connected and lists the same models[^\n]*\n- grok_cli: the host did not answer/);
});

test("should_say_what_the_app_answered_when_a_part_is_refused", async () => {
  const checkAstronomical = new CheckAstronomicalTool({ daemonBaseURL: DAEMON_BASE_URL, fetchFunction: async () => new Response("", { status: 500 }) });
  assert.match(await checkAstronomical.execute(), /Could not be read \(the app answered 500\)\./);
});
