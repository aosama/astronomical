# Using Astronomical models in Grok CLI

Grok CLI is the `grok` command. It keeps its own model list and does not
read Astronomical's. Each chat model you want in its picker is one
`[model.<key>]` block in `~/.grok/config.toml`. The `<key>` is the name
`grok -m` selects. `astronomical launch` does not start Grok.

That file is the person's Grok setup. Show the blocks you would add, leave
every other setting as it is, and wait for their yes. Do not change which
model Grok opens with unless they ask.

## What to copy from the running app

1. Run `astronomical status`. If Astronomical is not running, ask the person
   to open it. Do not start the engine.
2. Take the address from Observatory's connect page and add `/v1` for Grok.
   `references/local-api.md` names the usual addresses.
3. Take each model's exact id and context window from the running app's
   `/v1/models` list. `astronomical models list` says which models this Mac
   has. The id in `/v1/models` is the string Grok must send. Do not build an
   id from a folder name.
4. Register chat models only. Image generation, speech, embeddings and
   decision models stay in Astronomical.

## One block per chat model

```toml
[model.local-example]
model = "Exact-Id-From-v1-models"
base_url = "http://127.0.0.1:6732/v1"
name = "Name shown in the picker"
context_window = 262144
api_key = "local"
```

- `model` is the id from `/v1/models`.
- `base_url` is the connect-page address with `/v1`. The installed app's
  usual address is the one in the block above; a build from source uses the
  other address in `references/local-api.md`.
- `name` is only the label in Grok's picker.
- `context_window` is that model's window from `/v1/models`, in tokens.
  Grok compacts the conversation from this number. Leave it out and Grok
  assumes 200,000.
- `api_key` is a placeholder. Astronomical checks no key. Without this
  field Grok sends the person's signed-in Grok session token to
  `base_url`. Any non-empty placeholder, such as `local`, keeps that token
  off the local request. It is not a secret.

A key that contains a dot is quoted: `[model."local.example"]`.

When Astronomical no longer serves a model, remove that block, or point
`model` at an id `/v1/models` still lists.

## Use it

Start a new `grok` process. An already open Grok keeps the list it started
with. `grok models` lists the keys. `grok -m local-example` uses that model
for the session.

The first reply loads the model and can take a while. One model is loaded
at a time; asking for another swaps it.

Grok's user guide, Custom models (`11-custom-models.md` in its docs), lists
every other field. Leave them unset unless that guide says this endpoint
needs one.
