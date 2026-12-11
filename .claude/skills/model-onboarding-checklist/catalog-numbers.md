# Deriving a catalog entry's numeric fields

Use this playbook when adding a model to `registry/download_catalog.json` and
you need its three numeric fields. Do not re-derive them by hand: the command
and the conventions below reproduce the values shipped entries pin exactly.
The baseline is `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, whose catalog figures
`cargo xtask catalog-numbers` reproduces to the byte.

## The fast path

1. Get the model onto the Mac (download it, or symlink a Development copy the
   way acceptance testing requires).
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
  1 GB bootstrap context reserve + the largest complete expert layer + one
  routed expert page) plus the MTP head (the artifact's auxiliary payload)
  plus the draft-vocabulary rows (the registry's ranked code tokens gathered
  across the output head's rows). The tool prints it final.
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

## Limits

- The tool covers qwen3_5 family sparse-MoE artifacts. Any other artifact
  fails validation with a clear message; for other families, read the family's
  own load-time geometry logs instead.
- The draft-vocabulary figure assumes the model's tokenizer covers every
  ranked code token. The engine skips tokens it lacks, which only lowers the
  figure, and its load log states the exact rows it hosts.
- The Hub listing needs network access. An unreachable Hub is a failure, never
  a zero-byte download.