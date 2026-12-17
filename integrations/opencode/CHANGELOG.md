# Changelog

Each version lists the OpenCode releases it was checked against. Versions follow OpenCode's plugin interface, not the Astronomical app's releases.

## 0.2.0

Checked against OpenCode 2.5.1 with `@opencode/plugin` 2.3.2.

- Reads each model's advertised `reasoning_efforts` and `default_reasoning_effort` from Astronomical's `/v1/models` response and registers them as OpenCode model `variants` (for example, `off`, `low`, `high`, and `xhigh` for Qwen4 MoE models) so OpenCode's variant picker controls `reasoning_effort` natively.
- Validates `reasoning_efforts` and `default_reasoning_effort` strictly against Astronomical's `/v1/models` contract so malformed rows fail closed rather than registering broken variants.

## 0.1.0

First published version. Checked against OpenCode 2.3.0 with `@opencode/plugin` 2.3.2.

- Lists the chat models of a running Astronomical in OpenCode's model picker, with each model's context window, reply limit, picture input, reasoning output and tool calls, and keeps the list current every 30 seconds.
- Lists the Stable instance by default. The `channels` option adds the Development instance, and `baseUrl` points the plugin at one address instead.
- `/astronomical-status` shows which instances answer, their versions and their chat model counts.
- Models are registered under the provider name `astronomical`, the same name `astronomical launch opencode` uses.
- Talks only to the configured Astronomical address and writes one log file in OpenCode's state folder.
- Declares `@opencode/plugin` (2.3 or later, below 3) and `effect` (4) as peer dependencies, which OpenCode supplies.
