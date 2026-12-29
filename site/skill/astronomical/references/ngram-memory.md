# Teaching Qwen 4 permanent facts (`astronomical ngram`)

Qwen 4 models with a Layer-1 N-gram table can learn new permanent facts
directly inside their memory files on disk. Once a fact is saved, every normal
Chat window, coding tool, and API call recalls it with **zero system-prompt
hints** and **no inference slowdown**. Everything stays local on this Mac, and
every change can be cleanly undone back to the model's exact original bytes.

Every capability is available both from the terminal (`astronomical ngram`)
and in the **N-Gram Studio** web console (`/ngram`, linked from Observatory).
Run `astronomical --help` for the exact flag syntax of every subcommand.

## When to use N-gram memory (and when not to)

- **Good fit:** durable facts the model did not know during training (recent
  discoveries, internal project ports/names, release versions, private domain
  facts) that you want recalled automatically across chats without prompt bloat.
- **Poor fit:** temporary instructions for one conversation (use normal chat
  or system instructions), long multi-sentence paragraphs, or facts Qwen 4
  already knows from pre-training.

## 1. Check installed models and create a custom copy

Original downloaded models are strictly read-only and never modified in place.

1. List installed Qwen 4 N-gram models (reads disk only, uses zero GPU):
   `astronomical ngram models`
2. If only read-only original models exist, create a separate named custom
   model:
   `astronomical ngram create --name <custom-name> --from <base-model>`
3. Inspect a model's memory table size, storage used, and saved fact count
   (zero GPU):
   `astronomical ngram describe --model <custom-name>`

Creating a custom model uses a lightweight copy-on-write clone on APFS so it
uses almost no extra disk space. Both the untouched original model and your
custom model appear side-by-side in Chat and `/v1/models`.

## 2. How to phrase facts so they learn fast and lock cleanly

Before running `astronomical ngram teach`, review the person's wording. Good
phrasing is the difference between a fast, rock-solid fact and one that misses
paraphrases:

- **Choose the right format:**
  - **Topic + Fact** (`--phrase` + `--fact`) — recommended for general
    knowledge, discoveries, concepts, and events.
  - **Topic + Detail + Answer** (`--entity` + `--relation` + `--value`) — use
    only for a short structured attribute. Keep `--relation` to a **1–3 word
    noun** (such as `creator`, `license`, `default port`, or `release date`),
    never a full sentence or verb clause, because the compiler inserts it into
    questions like `"What is the <relation> of <entity>?"`.
- **Use a distinctive 2–4 word topic:** multi-word names isolate cleanly into
  their own memory rows and avoid colliding with general knowledge or grouping
  unrelated facts under one common word.
- **Keep the fact or answer concise (3–10 concrete words):** verification checks
  that the model's reply contains the target text intact. Short, direct wording
  without parentheses or multi-sentence prose locks reliably across new
  question phrasings.
- **Teach something the model does not already know** if the person wants a
  clear before-and-after comparison when testing recall.

## 3. Teach, review results, and finish pending facts

Compile a fact directly into the custom model's memory rows:

- Topic + Fact:
  `astronomical ngram teach --phrase "<topic>" --fact "<concise fact>" --model <custom-name>`
- Topic + Detail + Answer:
  `astronomical ngram teach --entity "<topic>" --relation "<short noun>" --value "<concise answer>" --model <custom-name>`

Compilation loads Qwen 4 onto the GPU, generates natural practice questions,
packs the update into 72-byte memory rows, tests zero-hint recall, checks
previously saved facts for interference, and refreshes the serving engine and
`astro_ssd_prompt_cache` automatically. Progress streams live to `stderr`.

### Reading the compile report

- **Status (`Ready`, `Needs Polish`, or `Overwritten`):** `Ready` means every
  supervised test question passed and all edited rows match on disk.
  `Needs Polish` means the fact is saved and idle on disk (no background job is
  running), with one or more question phrasings that missed and can be polished
  with `astronomical ngram refine`. `Overwritten` means a later fact shared
  token N-gram rows on disk and overwrote one or more of this fact's rows.
- **Test questions & new phrasings:** reports how many standard/extra test
  questions passed alongside unseen rewordings that were never trained on.
- **Safety check:** confirms how many neighboring saved facts were re-checked
  and whether any were affected (`0 other facts affected` is ideal).

If any facts are in `Needs Polish` status, run:
- Bounded default batch (up to 3 topic groups):
  `astronomical ngram refine --model <custom-name>`
- One specific fact:
  `astronomical ngram refine --id <ID> --model <custom-name>`
- Explicit batch limit or full backlog:
  `astronomical ngram refine --limit 5 --model <custom-name>` or
  `astronomical ngram refine --all --model <custom-name>`

Pressing `Ctrl+C` (or cancelling from Observatory's Clients & Activity page)
stops an active GPU compile or refine cleanly at the next step while preserving
every fact group already saved to disk.

## 4. List, filter, and inspect saved facts (zero GPU)

All read-only fact inspection commands verify on-disk integrity without loading
the GPU:

- List all saved facts: `astronomical ngram facts --model <custom-name>`
- Filter by status (`all`, `ready`, `needs-polish`, or `overwritten`):
  `astronomical ngram facts --status ready --model <custom-name>`
- Search by text: `astronomical ngram facts --filter "<text>" --model <custom-name>`
- Inspect one fact in full (every test question, model answer, safety check,
  and edited memory row ID):
  `astronomical ngram facts --id <ID> --model <custom-name>`
- Show full details for every listed fact: add `--details`. Add `--json` on any
  subcommand for structured output.

## 5. Prove recall works and inspect memory

Use these read-only verification and inspection tools (they never modify or
delete saved facts):

- **Test Recall (`astronomical ngram ask`):** asks the model directly with zero
  hidden hints, printing the answer, top starting words, and exact saved memory
  rows triggered by the question. Add `--thinking` to show step-by-step
  reasoning, or `--max-tokens` to adjust reply length.
- **Memory On vs. Off (`astronomical ngram ablate`):** a **completely
  read-only A/B comparison** (nothing is deleted). It runs the exact same
  question twice — once with saved memory active and once with saved memory
  temporarily muted — proving the answer genuinely comes from the N-gram table
  rather than pre-training.
- **Inspect Phrase (`astronomical ngram probe`):** breaks a phrase into word
  pieces, shows channel activations, and lists the exact edited row IDs hit by
  the phrase.
- **Storage Files & Memory Row Inspector (zero GPU):** browse the 128 storage
  files (`astronomical ngram shards --modified-only --model <custom-name>`) or
  inspect any individual 72-byte row's disk offset, stats, and raw bytes
  (`astronomical ngram row <ROW_ID> --model <custom-name>`).

## 6. Update, undo, and SQL console

- **Update a fact:** `astronomical ngram update --id <ID> --fact "<new fact>"`
  (or target by `--phrase` / `--entity` and optional `--relation`).
- **Delete & undo byte-for-byte:**
  `astronomical ngram delete --id <ID> --model <custom-name>` restores the
  exact original untouched bytes on disk and refreshes the serving engine and
  `astro_ssd_prompt_cache` automatically.
- **Direct SQL:** `astronomical ngram sql "<STATEMENT>"` supports `SELECT`,
  `DESCRIBE NGRAM`, `INSERT`, `UPDATE`, and `DELETE`.

## Programmatic API and browser studio

- **Browser UI:** open Observatory from the menu-bar item and click **N-Gram
  Studio** (or visit `/ngram` on the local address) for the guided multi-page
  interface with live progress bars, ETA, status filter tabs, and inline answer
  previews.
- **Local HTTP API:** programs can call `/v1/ngram/models`, `/v1/ngram/overview`,
  `/v1/ngram/facts`, `/v1/ngram/shards`, `/v1/ngram/rows/{row_id}`, and
  `POST /v1/ngram/{sql,ask,probe,ablate,refine}` (pass `"stream": true` on
  `POST` endpoints for live newline-delimited JSON progress updates, and
  `"wait_for_completion": true` on `/v1/ngram/sql` to stream a full compile).
  See `references/local-api.md`.

## Rules for agents

- Run `astronomical status` and `astronomical ngram models` first so you know
  which custom model exists and whether another GPU model is busy.
- Never try to write into a read-only original model or edit model files on
  disk directly; always use `astronomical ngram create` and `astronomical ngram`
  commands.
- Distinguish zero-GPU commands (`models`, `describe`, `facts`, `shards`, `row`)
  from GPU commands (`teach`, `update`, `refine`, `ask`, `probe`, `ablate`).
  GPU commands swap out any other loaded GPU model, and teaching a new fact
  takes around a minute or more — tell the person what to expect, ask before
  starting heavy GPU compiles if they are actively using another model, and run
  one GPU operation at a time.
- Coach phrasing before compiling: if the person provides a full sentence in
  `--relation`, an overly long paragraph in `--fact`/`--value`, or an ambiguous
  single-word trigger, recommend a cleaner phrasing first.
- Never fake N-gram recall by stuffing facts into a system prompt when the
  person asked to teach the model in N-gram memory.
- Speak plainly to non-technical users: explain `ablate` as a safe, read-only
  "Memory On vs. Off" comparison, and explain `Ready`, `Needs Polish`, and
  `Overwritten` in everyday terms.
