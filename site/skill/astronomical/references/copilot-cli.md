# Using Astronomical models in Copilot CLI

Copilot CLI is the `copilot` command. It does not read Astronomical's model
list, and the app's "Chat for setup help" helper does not connect it: that
helper opens for OpenCode, Pi and Grok CLI only.

## The quickest way: one session

`astronomical launch copilot` starts Copilot pointed at this Mac for one
session. It picks a chat model the running app serves (or takes `--model`),
gives Copilot that model's limits, and changes no file in `~/.copilot`.
Arguments after `--` go to Copilot unchanged:
`astronomical launch copilot -- -p "Say hello."` runs one turn and exits.

Prefer it whenever the person just wants to use Copilot on a local model.

## Every session: a provider in `providers.json`

To keep local models in Copilot's `/model` picker for every session, Copilot
needs a Bring Your Own Key (BYOK) custom provider written by hand in
`~/.copilot/providers.json`.

That file is the person's Copilot setup. Show the entries you would add, leave
every other setting as it is, and wait for their yes.

### What the file holds

`providers.json` has two lists. The `providers` list says where the models
live. The `models` list names each model Copilot may send there.

```json
{
    "providers": [
        {
            "name": "copilot-byok-astronomical",
            "type": "openai",
            "baseUrl": "http://127.0.0.1:6732/v1",
            "wireApi": "responses"
        }
    ],
    "models": [
        {
            "id": "Exact-Id-From-v1-models",
            "provider": "copilot-byok-astronomical",
            "name": "Name shown in the picker",
            "maxPromptTokens": 196608,
            "maxOutputTokens": 65535,
            "maxContextWindowTokens": 262144,
            "capabilities": { "supports": { "toolCalls": true, "vision": true } }
        }
    ]
}
```

The three token numbers in the block are a shape, not a default. Copy them
from that model's `/v1/models` entry.

- `providers[].baseUrl` is the connect-page address with `/v1`. The installed
  app's usual address is `http://127.0.0.1:6732/v1`; a build from source uses
  `http://127.0.0.1:6733/v1`. See `references/local-api.md`.
- Omit `apiKey`. Astronomical checks no key, and Copilot's own notes say to
  leave the key out when the provider does not require one.
- `providers[].type` stays `openai`. `wireApi` of `responses` then uses the
  OpenAI Responses API, which this app serves at `/v1/responses`. The default
  wire is `completions` (`/v1/chat/completions`); `responses` is the one that
  carries tools and reasoning. A provider of type `anthropic` ignores
  `wireApi` and speaks the Messages API instead, so do not use that type here.
- `providers[].name` is a label you choose. Every model in `models` names it
  in `provider`.
- `models[].id` is the exact `id` from the running app's `/v1/models` list.
  That is the id Copilot sends. Do not build it from a folder name or a
  nickname. `name` is only the picker label; leaving it out shows the model
  as `provider-name/model-id`.
- `maxContextWindowTokens` is that entry's `context_window`.
  `maxPromptTokens` is its `max_input_tokens`, and `maxOutputTokens` is its
  `max_output_tokens`. Each of those two is smaller than the window, and the
  numbers differ by model. Inkling-2-Mini-4bit's window is 1048576, so do not
  copy the 262144 in the example.
- `capabilities` is optional. Set `toolCalls` from `supports_tool_calls`, and
  `vision` when `input_modalities` contains `image`.

Register chat models only. A chat model lists `/v1/responses` in
`supported_endpoints`. Copilot requires tool calling and streaming, so skip a
model whose `supports_tool_calls` is false. Image generation, speech,
embeddings and decision models stay in Astronomical and do not belong in
Copilot.

### Get the values from the running app

1. Run `astronomical status`. If Astronomical is not running, ask the person
   to open it. Do not start the engine.
2. Take the address from Observatory's connect page. `references/local-api.md`
   names the usual addresses.
3. Read `/v1/models`. For each chat model, copy `id`, `context_window`,
   `max_input_tokens` and `max_output_tokens`. Do not infer the id from a
   folder name.
4. Add one `models` entry per chat model, beside any providers and models
   already in the file.

### Use it

Start a new `copilot` process. An already open session keeps the model list it
started with. Pick one and it loads, which can take a while; one model is
loaded at a time, and asking for another swaps it.

Copilot's provider reference lists the other fields (`copilot help providers`).

## Gotchas (learned)

- **The window is `context_window`, not `context_length`.** A chat model in
  `/v1/models` carries `context_window`, `max_input_tokens` and
  `max_output_tokens`. Copy those three. There is no `context_length` to read.
- **The id must match `/v1/models` exactly.** A model registered under a
  nickname or an old folder name is refused when Copilot sends it.
- **`responses` is the OpenAI Responses API.** It is not the Anthropic
  Messages API. Keep `type` as `openai`.
- **Verify after editing.** Start a new `copilot` process and confirm the
  model appears in the picker. The file is read at start, so no Astronomical
  engine restart is needed.
- **Back up before editing.**
  `cp ~/.copilot/providers.json ~/.copilot/providers.json.bak.<timestamp>`.
  The file is the person's own Copilot setup; leave every other entry
  unchanged.
- **When Astronomical stops serving a model**, remove that model entry, or
  point its `id` at an id `/v1/models` still lists.
