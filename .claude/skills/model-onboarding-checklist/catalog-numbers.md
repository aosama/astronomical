# Deriving a catalog entry's numeric fields

Use this playbook when adding a model to `registry/download_catalog.json` and
you need its three numeric fields. Do not re-derive them by hand: the command
and the conventions below reproduce the values shipped entries pin exactly.
The baseline is `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, whose catalog figures
`cargo xtask catalog-numbers` reproduces to the byte; the oQ6e sibling's worked
example shows how every figure moves with the artifact.

## The fast path

1. Get the model onto the Mac. `HF download <HUGGINGFACE_ID> --revision <PINNED_SHA>`
   fills the Hugging Face cache; point `--model-directory` at the cache's
   `snapshots/<revision>` folder — its internal symlinks resolve in place. If
   the Development instance's config already lists the Hub as a model directory,
   discovery finds the model there with no symlink at all.
2. Run:

   ```
   cargo xtask catalog-numbers <HUGGINGFACE_ID> --revision <PINNED_SHA> --model-directory <PATH>
   ```

   It reads the folder's config and safetensors headers (no GPU, no weight
   loading), lists the pinned revision's files through the Hub API, and prints
   the fields below plus every geometry component behind them.

## What each field means — the conventions the catalog pins

- `approximate_size_bytes` — the sum of every file the pinned revision
  publishes on the Hub, including the SSD-resident n-gram table and dotfiles
  like `.gitattributes`. The tool prints it final.
- `minimum_memory_bytes` — the engine's geometry floor (model core payload +
  the 1,000,000,000-byte bootstrap context reserve + the largest complete
  expert layer + one routed expert page) plus the MTP head (the artifact's
  auxiliary payload) plus the draft-vocabulary rows (the registry's ranked
  code tokens gathered across the output head's rows). The tool prints it
  final.
- `approximate_memory_bytes` — `static_memory_base_bytes` (every payload
  tensor except the SSD-read n-gram table: resident text weights, vision
  tower, auxiliary tensors) plus the draft-vocabulary rows plus the measured
  `mlx_working_buffers` headroom. The tool prints the static base; the two
  added terms are below.

## The one measured term

The `mlx_working_buffers` headroom is measured per run and never derived by
subtracting estimates (issue #2218). Load the model in the Development
instance, serve one prompt and one reply, and read the engine's memory
report: the headroom is what the engine sets aside above the resident
weights. The draft-vocabulary bytes the tool prints are the same rows the
engine logs at load (`draft_vocabulary_rows`, `draft_vocabulary_bytes`).

Gotchas from the oQ6e measurement (#3135):

- Serve a long prompt from the coding fixture, never a short one. The reserve
  is keyed by measured span and only grows: a six-token prompt measured
  433,947,160 bytes, the fixture's first 5,000 tokens (the engine reported
  5,267 prompt tokens) measured 579,274,988. A short prompt pins a figure no
  real serving span will ever reach.
- Calibrate the fixture cut with the reply's `usage.prompt_tokens`: the
  fixture runs about 4.1 characters per token, so 5,000 tokens is roughly
  20,450 characters — cut at a line boundary and verify.
- Read `/v1/status` immediately after the reply, in the same command. The
  Development instance unloads an idle model and the latest memory snapshot
  goes with it; the snapshot reports the ledger's reserve for the current
  phase, so read it while the reply's reading is still the latest.
- Pin the onboarding measurement, not a live constant. The live ledger grows
  with every larger span a later request measures; a catalog figure is a
  planning number, and a live reading taken under different conditions is no
  reason to correct it.
- Cross-check against the upstream README when it publishes a
  weights-in-memory figure, and compare units first: the oQ6e README's 30.8 is
  decimal gigabytes (30.8 × 10^9 bytes). The tool's static base,
  30,796,264,058 bytes, is 28.68 GB in Astronomical's binary `2^30` gigabytes,
  so the two agree on the bytes, not on the printed number.

## Worked example: Qwen4-35B-A3B-oQ4e-mtp

Revision `1818a053e7a73515b84be7661dd628c4db7e375f`:

| Field | Value | Derivation |
|---|---|---|
| `approximate_size_bytes` | 35,221,034,290 | 22 repository files at the revision |
| `minimum_memory_bytes` | 4,923,864,730 | floor 4,359,276,570 + MTP head 510,062,208 + draft vocabulary 54,525,952 |
| `approximate_memory_bytes` | 23,737,005,436 | static base 22,414,733,946 + draft vocabulary 54,525,952 + measured headroom 1,267,745,538 |

The contract tests pin the n-gram split at 22,414,733,944 / 12,800,286,722 —
two bytes off the tool's tensor classification boundary. The difference is
irrelevant at GB scale; pin the contract test to the tool's reading or keep
the shipped constant, but do not mix the two in one assertion.

## Second worked example: Qwen4-35B-A3B-oQ6e-mtp

Revision `d60cd0314fde847dc6e2eae7ed757006fefbb7ed` — the same architecture at
a wider quantization, where every figure moves with the artifact:

| Field | Value | Derivation |
|---|---|---|
| `approximate_size_bytes` | 48,722,679,606 | 25 repository files at the revision |
| `minimum_memory_bytes` | 5,476,726,426 | floor 4,694,034,458 + MTP head 711,388,800 + draft vocabulary 71,303,168 |
| `approximate_memory_bytes` | 31,446,842,214 | static base 30,796,264,058 + draft vocabulary 71,303,168 + measured headroom 579,274,988 |

The floor's 4,694,034,458 is core 3,019,275,802 + the 1,000,000,000-byte
bootstrap context reserve + largest complete expert layer 654,311,424 +
largest routed expert page 20,447,232. Against oQ4e: the n-gram table grew
from 12,800,286,722 to 17,920,401,408 bytes, the draft vocabulary from
54,525,952 to 71,303,168 (wider quantized rows), and the measured headroom
differs because it is measured per artifact and per run.

## Limits

- The tool covers qwen3_5 family sparse-MoE artifacts. Any other artifact
  fails validation with a clear message; for other families, read the family's
  own load-time geometry logs instead.
- The draft-vocabulary figure assumes the model's tokenizer covers every
  ranked code token. The engine skips tokens it lacks, which only lowers the
  figure, and its load log states the exact rows it hosts.
- The Hub listing needs network access. An unreachable Hub is a failure, never
  a zero-byte download.