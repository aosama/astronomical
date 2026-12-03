# Neural Engine experiments

Ideas drawn from reading oMLX's Neural Engine work (Apache 2.0, read only, nothing copied), tried one at a time on our own hardware, for issue #161.

## Rules for every A/B

- **Measurement:** text from the coding fixture (`verification/acceptance/tests/fixtures/synthetic_coding_fixture.txt`) and code written at temperature 0.7, after a short warm-up. The series before issue #2900 read 10,240 Shakespeare tokens and wrote 500, which is what their tables below record.
- **Conditions:** optimized build, no `astro_ssd_prompt_cache`, and no model loaded in Stable or Development during the run.
- **Bias control:** A and B alternate on one loaded model for three rounds, and results are medians.
- **Lowest level first:** a single layer on real weights, then the whole model.
- **Quality:** logit cosine and greedy match are recorded, but neither proves quality. Anything touching recurrent state also needs discriminating tasks.
- **Constraints:** public Apple APIs only, and a failed experiment is still reported.
- **Hardware caveat:** oMLX's figures are mostly from an M3 Ultra with two Neural Engines. Ours is one M5 Pro with one Neural Engine, so only our numbers count here.

## Baseline

A is the GPU alone. B is today's opt-in path: whole MLP programs on 47% of the tokens.

## Experiments

| # | Idea | Question | Measure | Keep it if |
| --- | --- | --- | --- | --- |
| 1 | Gate and up only, split by channel | Does leaving `down` and the rotation on the GPU cut memory enough to pay for less offload? | Layer time, cosine, memory, then prefill and decode | Prefill gain close to the token split at far less memory |
| 2 | Wired memory after idle | Does the driver give the memory back after prefill? | Wired memory over time after the last prediction | Memory returns within seconds |
| 3 | Persistent `astro_neural_engine_program_cache` | How much of a program's load is compilation? | Cold and warm load time, then repeated full load | Warm load well under cold load |
| 4 | Multifunction program | Can one public Core ML package hold many layers? | Compile, load, cycling time, memory, placement | Faster load, no speed loss, whole program on the Neural Engine |
| 5 | DeltaNet `z` rows only | How much do token-local rows add, leaving recurrent `qkv` on the GPU? | Projection time, prefill, cosine, discriminating tasks | A real gain and tasks unchanged |
| 6 | Tune the split per machine | Is 47% right for this Mac? | Prefill across split widths | A clear win over 47% |
| 7 | Padded tails | Is a padded tail faster than the GPU past the crossover? | Tail time, prefill on a matching prompt | A real gain above the crossover |
| 8 | CPU as a third engine | Does a CPU slice help on an M5 Pro? | Layer time, prefill | A gain beyond noise after tuning |
| 9 | 8-bit activations on GPU tensor units | Does this beat the Neural Engine on M5? | Prefill, decode, cosine | Compared directly with the best Neural Engine result |

Idea 9 is the one with no Neural Engine, and it can't run alongside the MLP split. It is last because comparing against it needs the best Neural Engine number first.

## Results

| # | Experiment | A | B | Prefill speedup | Decode change | Memory | Cosine | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 0 | Baseline: whole MLP by token, 47% (9B) | 1,288 TPS | 1,597 TPS | 1.24× | none (about 1.00×) | About 11 GiB growth, 102 s load | 0.99963 | Current path |
| 1 | Gate and up by channel, 47% (9B) | 1,293 TPS | 1,387 TPS | 1.07× | none (0.993×) | 28 s load on the 9B; 18.4 GiB against 25 GiB on the 27B | 0.99889 | Rejected: less speed, a small memory saving, below the 0.999 cosine gate |
| 2 | Wired memory after idle (16 programs, 27B) | 6.0 GiB wired while working | About 0 GiB after 20 s idle | First pass after idle 1.30×, then normal | None; decode never uses the programs | Released within 10-20 s, retaken on resume | n/a | Kept: memory exists only during prefill, so admission can treat it as temporary |
| 3 | `astro_neural_engine_program_cache` at a stable path (9B) | 86 s cold load | 1.8-2.0 s in a new process | 1.25×, then 1.18× on a hot Mac, then 1.24× after idling, against 1.24× baseline | none (0.999×, 0.993×, 0.991×) | 9 GiB of disk | 0.99963 (identical) | Kept: about 45× faster load at the same speed. The cost is macOS's own compile, whose result is kept by path, so the first load must happen at the final path |
| 4 | One multifunction package, 4 functions against 4 separate programs (27B) | 40 s load, 0.55 GiB per layer, 30.1 ms | 41 s load, 0.67 GiB per layer, 30.1 ms | Not run on the whole model: same 30.1 ms per program, so no gain is possible | none (decode never uses the programs) | No saving, and slightly worse | n/a | Rejected. macOS still compiles each function separately. Above about 1-2 GiB of weights the whole package silently moves to the CPU (8 functions, 2.07 GiB: 153 ms, 68 operations off the Neural Engine) |
| 5 | DeltaNet `z` rows, 24 programs (9B) | 1,306 TPS GPU; 1,284 TPS GPU in the combined run | 1,360 TPS alone; 1,648 TPS with the MLP split | 1.04× alone; 1.28× with the MLP split, against 1.24× without | none (1.000×, 0.999×) | 8 s load for all 24 | 0.99965 alone, 0.99952 combined | Kept as an add-on. 6 of 6 answer tasks correct on every arm. On one code task the MLP arms ignored "output only the code", and `z` alone added only a code fence and a different return expression |
| 6 | Tune the split: 896 against 960 Neural Engine tokens (9B, prefill only, one loaded model) | 1.271× at 960 (GPU 1,323 TPS, both 1,642 TPS) | 1.271× at 896 (GPU 1,275 TPS, both 1,567 TPS) | No change: 1.271× for both | not measured; the split cannot affect decode | not measured | n/a | Rejected: keep 960. One layer on synthetic weights favoured 896 (17.9 ms against 20.5 ms), and the real model did not |

Ideas 7 (padded tails), 8 (the CPU as a third engine) and 9 (8-bit activations on GPU tensor units) have not been run.

## Reference point: Apple's on-device model

Apple's own 3B dense model runs on the Neural Engine alone, so it shows what that route reaches on the same M5 Pro. Timed through the `fm` command with the Shakespeare fixture, greedy, warm, each prompt on fresh text. The times include the command's start-up and Apple's safety models, so the model itself is somewhat faster than this.

| Measure | Apple 3B, Neural Engine alone | Ornith 9B, GPU alone | Ornith 9B, GPU and Neural Engine |
| --- | ---: | ---: | ---: |
| Prefill at about 2,100 tokens | about 2,200 TPS | not measured | not measured |
| Prefill at about 8,000 tokens | about 1,350 TPS | not measured | not measured |
| Prefill at 10,240 tokens | over its limit | 1,288 TPS | 1,648 TPS |
| Decode | 49 TPS | 45 TPS | 45 TPS |
| Context limit | about 8,100 prompt tokens | 10,240 tested | 10,240 tested |

- **Per parameter:** the 9B does about three times the work per token, so the GPU path is roughly three times faster per parameter than Apple's Neural Engine path, for both prefill and decode. This is a rough comparison across two architectures.
- **What Apple has that a conversion lacks:** the model was trained for 2-bit weights, it ships precompiled in a private format, and its shapes and context are fixed.

## What programs cost in memory

Sampled every 50 ms with nothing else running on the Neural Engine. "Alone" cycles the programs with the GPU idle; "both minus GPU" compares peak wired memory across prefill with the programs running and paused. Both read system wired memory, because this memory appears in neither MLX's accounting nor the process footprint.

| Model | Programs' weights | Alone | Both minus GPU | Wired at load | Surfaces | Whole cost | Against weights |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 0.56 GiB | 1.52 GiB | 1.31 GiB | 1.52 GiB | 0.30 GiB | 1.82 GiB | 3.3× |
| 2B | 1.83 GiB | 3.13 GiB | 3.04 GiB | 3.11 GiB | 0.46 GiB | 3.57 GiB | 2.0× |
| 9B | 9.75 GiB | 13.83 GiB | 13.63 GiB | 13.65 GiB | 1.22 GiB | 14.87 GiB | 1.5× |

- **No ratio fits.** The cost against the weights changes with the model, which is why serving measures it rather than assuming one. A fixed 1.8× reserved too much for the 9B and about half of what the 0.8B needs.
- **Surfaces are wired at load, before any reading starts,** and appear in both arms of the comparison, so neither reading sees them. They are computed from each program's shape instead: 1,257 MiB of wired growth was read across a 9B load, against 1,249 MiB computed.
- **The driver wires with a delay.** Wired memory holds still for up to a second of running programs, then rises in steps and settles within about 2 seconds.
- **MLX's own wired memory falls after its last work,** by 2 GB or more. Measured sooner than 30 seconds after the GPU's last use, this hid most of a small model's programs: 0.37× and 0.59× of the true cost on the 0.8B and 2B.
- **The whole cost held up through the app.** On the 9B, measured at 15.02 GiB, wired memory grew 15.0 to 15.2 GiB under a 10,000-token prompt. A ceiling of 21 GB moved a long prompt to the GPU part way through with no further rise in wired memory, so the programs' 10 to 20 seconds of release did not carry it past the ceiling.
- **A reading taken after a run says nothing.** After a 10-second decode the programs had already been released, so a reading then shows only MLX's memory.

Prefill speed in the same runs, direct model forwards with the programs running against paused: 0.89× on the 0.8B, 1.12× on the 2B and 1.29× on the 9B.

## What a program's first load costs

macOS compiles a program into the chip's format the first time it is loaded from a path, and keeps the result in a system store that applications cannot read. Later loads reuse it. When the store has lost a program, the cost is paid again while the kept `.mlmodelc` is reused. Issue #2064 holds the full record.

One MLP program of the 9B (about 151 million weights, 960 tokens), three fresh copies of each form, loaded through Core ML. Chip compilations were counted in the system log (`ANECompilerService`, "Start of compilation of network"); the store's growth is the volume's used space before and after, with nothing added to any application-visible `coreml_model_cache`.

| | fp16 | 8-bit lookup tables |
| --- | ---: | ---: |
| First load | 1.14 to 1.16 s | 0.91 to 0.95 s |
| Chip compilation inside it | 0.76 s | 0.74 s |
| Added to the system store | 288 MB | 146 MB |
| Later loads | 0.04 s | 0.04 s |
| One 960-token prediction | 16.8 ms | 16.5 ms |

- **The compilation does not follow the stored bytes.** Halving the weight bytes halves the file and the system's copy, and shortens the first load by about a fifth.
- **A whole model pays it per program.** The 9B's 32 MLP programs took 32 s when all were compiled again, against about 2 s with the store intact.
- **A macOS update empties the store.** So does nothing an application binary does: a rebuilt binary with a new code hash and the same name loaded a kept program with no compilation, while a renamed binary compiled it again. Some programs were also compiled again between application updates on one macOS version, for a reason not yet found.
- **Read-only program files change nothing:** 1.04 to 1.18 s against 0.98 to 1.10 s.
- **The lookup-table builder is for ternary weights.** On one part of a real 9B MLP layer it moved the weights by 37 percent (relative RMS) at 16 rows per table, 32 percent at 4 and 1.4 percent at 1, and one row per table runs about 14 times slower. A dense 8-bit form needs its own quantizer before these byte savings can be used (issue #1878).

Core AI (macOS 27) can compile a model ahead of time for a named chip. The same layer, converted with `coreai-torch` and compiled with `coreai-build compile --preferred-compute neural-engine`:

| First load | Ahead-of-time bundle | Source model | Core ML |
| --- | ---: | ---: | ---: |
| One layer | 0.90 to 0.97 s | 1.65 to 1.9 s | 1.09 s |
| Four layers as functions of one model | 6.8 to 7.2 s | 6.0 to 6.1 s | about 4.4 s as four programs |

- **The on-device compilation shrinks, the load does not.** It fell from about 1.25 s to 0.14 s a layer, but the system still copies the bundle's weights into its store on first load.
- **Bundles must not be loaded one after another.** The large-model compile service exits after each compilation and is restarted no sooner than ten seconds later, so separate bundles took about 11 s each. Layers have to be functions of one model.
- **A bundle is tied to the runtime that reads it.** One built by the compiler from Xcode 27.2 did not load on macOS 27.0.1.

`cargo test-neural-engine-journeys --filter dense_weight_encoding` repeats the fp16 and lookup-table comparison on fixture weights at the same shape, and the table builder's error on dense weights.

## How much of a chunk to give the Neural Engine

The same loaded model at each share of a 2,048-token chunk, MLP programs and output gates running, against the GPU alone. One 0.8B row and one 9B row were disturbed by other work on the Mac and are left out.

| Tokens | 0.8B | 2B | 9B |
| ---: | ---: | ---: | ---: |
| 128 | 0.80× | | |
| 256 | 0.83× | | |
| 448 | 0.71× | 1.02× | |
| 704 | 0.95× | 1.12× | 1.18× |
| 960 | | 1.11× | about 1.3× |
| 1,216 | 0.80× | 0.98× | Core ML refused it |

- **The 47 percent share is right where a gain exists.** 960 tokens is at or near the best on both models that gain.
- **No share helps a 0.8B model.** A chunk split costs a hand-off and a forced GPU evaluation per layer, which outweighs the little work its small MLP moves. Serving now finds this out on each Mac and turns the programs off.
- **Timing a model at load did not work reliably.** A check that timed chunks of made-up tokens against the GPU read 1.31 on the 9B (1.20× through the app) and 0.85 on the 0.8B (0.89× direct), but 1.06, 0.68, 1.07 and 0.95 on repeats of the 2B, which gains 1.09× to 1.12×. So it was taken out in favour of comparing real chunks during real prompts, below.
- **The output gates added nothing measurable on the 2B, and at 704 tokens on the 9B,** and cost the 0.8B a further 3 to 15 percent. A later run at 960 tokens on the 9B, at the end of this file, found no gain there either.

## Through the app

The kept results, wired into the serving path behind `experimental_neural_engine_prefill_enabled`: the MLP split, the `z` rows, and the `astro_neural_engine_program_cache`. Ornith 9B in the Development app, a 34 GB ceiling, the `astro_ssd_prompt_cache` on, about 10,300-token prompts each with a unique first line, median of three requests per run.

| Run | Prefill | Against off |
| --- | ---: | ---: |
| Off | 1,207 TPS | n/a |
| On, after a first load of 108 s | 1,444 TPS | 1.20× |
| On, after a reload of 3.9 s | 1,362 TPS | 1.13× |

Direct model runs of the same programs measured 1.27× to 1.28×. The first long prompt after a load was the slowest of each run (1,296 and 1,362 TPS). Off ran between the two on runs, so heat does not explain the gap between them, and it remains unexplained with three requests per run.

## Comparing neighbouring chunks of real prompts

`should_compare_real_chunks_on_*` runs one prompt's chunks in turn on the GPU alone and on both engines, 12 chunks of 2,048 tokens per prompt. Each chunk is compared with the mean of its two neighbours, which cancels the steady growth in chunk time as the prompt's position advances. Figures are the median gain of one prompt's ten comparisons.

| Prompt | 0.8B | 2B | 9B |
| --- | ---: | ---: | ---: |
| Right after the programs load | 0.83 | 0.92 | 1.17 |
| Warm, starting on the GPU | 0.92, 0.92 | 1.03, 1.08 | 1.18, 1.19 |
| Warm, starting on both engines | 0.91, 0.91, 0.92 | 1.07, 1.06, 1.09 | 1.18, 1.19, 1.19 |
| After 25 s idle, starting on the GPU | 0.90 | 0.94 | 1.12 |

- **Real chunks separate the models where made-up ones did not.** Warm prompts vary by about 3 percent on one model, against about 40 percent for the load-time check.
- **Cold programs read low for several seconds,** enough to look like a 0.8B model on a 2B model, so one prompt never decides. Serving wants 15 comparisons across at least 3 runs of chunks.
- **A cold first chunk is the costly one.** Against a warm chunk of the same position, a cold chunk on both engines took about 380, 490 and 600 ms longer on the 0.8B, 2B and 9B when it was the prompt's first, and about 140, 180 and 170 ms longer when one chunk on the GPU came before it. So a prompt after 10 seconds of idle starts on the GPU.

Through the app with the rule in place, 20,000-token Shakespeare prompts, the median of three prompts per arm against the Neural Engine off:

| Model | The rule's reading | In quick succession | After 25 s idle |
| --- | ---: | ---: | ---: |
| 0.8B | 0.98, then 0.90 on a second comparison: turned off | 0.97× once turned off, the noise of this measurement | |
| 2B | 1.03 to 1.11, across four comparisons | 1.11× | 0.94× |
| 9B | 1.28 | 1.24× | 1.11× |

- **Waking cold programs still costs a small model its gain.** Leading with the GPU made the stall smaller, not zero. Waking the programs during that first GPU chunk is the untested next idea.
- **A 0.97 cutoff kept the 0.8B on.** It read 0.98 and really ran 0.98×, and one prompt after 25 s idle ran 0.62×, so the line moved to 1.02.

The output gates at the production share on the 9B, twice on one loaded model: the MLP programs alone ran 1.11× and 1.16× the GPU alone, and with the gates 1.13× and 1.13×. With the 2B and the 704-token 9B rows above, no model shows a gain from them.

The Overview's time saved, checked against one warm 10,200-token prompt on the 9B: the panel credited 1.4 to 1.5 s. That prompt ran at 1,355 to 1,433 tokens per second against 1,151 to 1,319 with the Neural Engine off, which works out to between 0.2 and 1.7 s. The off runs were earlier the same day, so this is a sanity check and not a measurement of the estimate's accuracy.

## Ternary-Bonsai-2-2B entirely on the Neural Engine (issue #2900)

The goal: the 2B reads the prompt and writes the reply on the Neural Engine, with no work on the GPU. The CPU does only light glue: the tokenizer, the embedding lookup, picking the next token, and moving data between programs. Every program here is loaded with the CPU and the Neural Engine as its compute units, never the GPU, so an operation the Neural Engine refuses lands on the CPU, where the placement report names it. Rungs are climbed in order, and only when the one below works.

The programs are written by `MilGraph` (`crates/hardware/neural-engine/src/documents/mil_graph.rs`), and run through `CoreMlGraphProgram`, which binds an IOSurface to every named input and output and reports each operation's preferred device, whether the Neural Engine could run it, and Core ML's estimate of its cost.

### Rung 1: one operation at a time

`should_report_where_each_bonsai_2b_operation_is_placed` builds one small program for each kind of operation the 2B needs, at its shapes, from synthetic inputs. It runs each program twice, once on the CPU alone and once with the CPU and the Neural Engine allowed, compares the two runs' outputs, and times the median of 10 predictions after 3 warm-ups, on an M5 Pro. About a second in all. Core ML placed only 3 of the 12 programs on the Neural Engine; for the other 9 both runs were on the CPU, so their cosine of 1 compares the CPU with itself and says nothing yet about the Neural Engine's numbers.

| Probe | Where Core ML put it | Could the Neural Engine run every operation? | Lowest cosine against the CPU | Median |
| --- | --- | --- | ---: | ---: |
| SiLU, sigmoid, softplus, exp over 6,144 × 64 | Neural Engine, all 8 operations | yes | 0.99984 (SiLU) | 0.20 ms |
| Attention: 64 queries, 8 heads grouped onto 2, over a 2,048-token key/value store | Neural Engine, all 13 operations | yes | 0.99983 | 0.43 ms |
| Ternary 2,048 → 6,144 projection from 16-row lookup tables | Neural Engine | yes | 0.99999 | 0.20 ms |
| RMS norm by reduction; RMS norm as layer norm over `[x, −x]`; per-head L2 norm | CPU | yes | 1 (ran on the CPU) | 0.04-0.05 ms |
| Chunk products `KᵀK` and `V (KᵀK)`, keys and values as columns, 16 heads, 64 tokens | CPU | yes | 1 (ran on the CPU) | 0.04 ms |
| Kernel-4 causal depthwise convolution over 6,144 channels | CPU | yes | 1 (ran on the CPU) | 0.11 ms |
| 512-block Hadamard rotation as one grouped convolution | CPU | yes | 1 (ran on the CPU) | 0.07 ms |
| One-token DeltaNet state update `S += (v − S k) kᵀ`, 16 heads of 128 × 128 | CPU | yes | 1 (ran on the CPU) | 0.09 ms |
| Running sum of a chunk's log-decays, `cumsum` | CPU | **no: the Neural Engine refuses `cumsum`** | 1 (ran on the CPU) | 0.03 ms |
| The same running sum as a product with an upper-triangular matrix of ones (on and above the diagonal) | CPU | yes | 1 (ran on the CPU) | 0.03 ms |

- **Only `cumsum` is refused.** Every other operation the 2B needs can run on the Neural Engine. The chunked recurrence writes its running sums as a product with a constant triangular matrix instead.
- **Core ML keeps small programs on the CPU by choice.** The programs it put on the CPU are the smallest. For every operation in them, the compute plan lists the Neural Engine as a device that could run it. A whole layer is far larger, so this should not decide a prefill program. It may decide a one-token reply program, which is small, so the reply step may need several layers in one program.
- **`state` cannot name a feature.** It is a MIL type word, and the program fails to parse. `GraphFeature` now refuses MIL's reserved words.

Rung 3 added three probes, 15 in all. The ternary projection as a matmul over a lookup-table weight decoded as a matrix runs on the Neural Engine (cosine 0.999992 against the CPU, 0.20 ms), and so does the Hadamard rotation as one batched matmul of ±1 blocks (0.999994, 0.17 ms). The 2,048 → 16 dense gate projection as a matmul is small and stays on the CPU by Core ML's choice. Read again after rung 3, the first row held a warning that was missed: the SiLU's cosine of 0.99984 against the CPU is an error of 1.8 %, far above fp16 rounding.

### Rung 2: one DeltaNet recurrence on synthetic inputs

`should_measure_the_gated_delta_recurrence_on_the_neural_engine` writes the Gated DeltaNet recurrence at the 2B's shapes (16 heads, keys and values of 128) and compares it with the exact fp32 recurrence (`gated_delta_reference`) over the same fp16 inputs. Queries and keys are unit vectors per head, as the layer's L2 norm makes them; log-decays are in [−0.3, 0] and update rates in [0.05, 0.95] unless a case says otherwise. It takes about ten seconds, on an M5 Pro.

The prompt program (`gated_delta_chunked.rs`) follows the chunked form, with chunks of 64 tokens. It computes everything that does not depend on the state for all chunks at once. Then it scans the chunks in order inside the program, then computes the outputs for all chunks at once. `(I + A)⁻¹` is built by block doubling, so every intermediate stays inside the bounded inverse; a Neumann series would square `A` and overflow fp16. Every `exp(γᵢ − γⱼ)` is its own short sum of log-decays, a product with a constant 0/1 matrix. Subtracting two running sums would lose the difference: near −1,000 the gap between neighbouring fp16 values is a whole unit. Log-decays are clamped to [−20, 0], so no infinity meets a zero mask entry. The reply program (`gated_delta_step.rs`) is one token's step, reading and writing the same state layout.

| Program | Where Core ML put it | Case | Lowest cosine (outputs, final state) | Median prediction |
| --- | --- | --- | ---: | ---: |
| 512 tokens (8 chunks), 316 written operations, 142 after compiling | Neural Engine, 100% of estimated cost | model-like, nonzero starting state | 0.99990, 1.00000 | 2.76-3.25 ms |
| | | model-like, zero starting state | 0.99989, 1.00000 | |
| | | one repeated key per head, β 0.999, no decay | 0.99999, 1.00000 | |
| | | complete decays at tokens 0, 31, 63, 64, 200, 511 | 0.99991, 1.00000 | |
| | | a complete decay at every token | 0.99997, 1.00000 | |
| | | no update (β 0) | 0.99995, 1.00000 | |
| 2,048 tokens (32 chunks), 820 written, 358 compiled | Neural Engine, 100% | model-like (drift) | 0.99989, 1.00000 | 11.1-13.2 ms |
| One token | **CPU** (all 20 operations; the Neural Engine could run every one) | 64 tokens chained, each from the fp16 state the previous one wrote | 1.00000, 1.00000 | 0.10-0.28 ms; 0.55-1.73 ms with the input and state copies |

Timings are the range over two runs of the same build; the slower second run came straight after a release build, and the cosines were identical. Load is 0.9-1.1 s for the 512-token program and 1.6-6.0 s for the 2,048-token one; compiling the package takes under a tenth of a second.

- **The chunked recurrence runs entirely on the Neural Engine, and accurately.** The lowest cosine is 0.99989 across every case, including 2,048 tokens. The hard cases (repeated keys at β ≈ 1, resets at chunk edges, total decay) are no worse than ordinary inputs.
- **One layer's recurrence over 2,048 tokens takes 11-13 ms**, 155,000-184,000 tokens a second. The 2B has 18 DeltaNet layers, so the recurrences of a 2,048-token prompt cost about 0.2 s of Neural Engine time. The 512-token program runs at the same rate a token, so the in-order scan over chunks is not the bottleneck at these sizes.
- **The one-token step stays on the CPU.** Core ML keeps a program this small on the CPU by choice, as rung 1 predicted. The reply step must therefore be part of a larger program, a whole layer or several, before it can run on the Neural Engine. Rung 3 builds that.
- **The Neural Engine's matmul accumulates wider than fp16.** `should_report_the_neural_engine_matmul_accumulation_width` sums 2,048 copies of 1 + 2⁻¹⁰ in a matmul the Neural Engine runs. It returns the exact 2,050. An fp16 accumulator would stall at 2,048.
- **The CPU contracts can fail.** `tests/integration/gated_delta_contracts.rs` runs both programs through Core ML on the CPU at small shapes against the same reference. With the inverse deliberately removed, the three-chunk contract fell to cosine 0.992, below its 0.999 bar.

### Rung 3: one real DeltaNet layer

`should_run_one_bonsai_deltanet_layer_on_the_neural_engine` runs layer 0 of the real checkpoint as one program: the input norm, the Prism rotations, the ternary projections from 8-row lookup tables, the causal convolution, the gates, the recurrence, the gated head norm and the MLP, with the residual stream in and out. The reference is today's GPU engine running the same layer from the same input, over the coding fixture's first 513 tokens. An exact fp32 version of the layer (`deltanet_layer_reference`) agrees with the GPU to cosine 1.000000, so the layer's maths is understood. Measured on an M5 Pro.

| Program | Where Core ML put it | Cosine against the GPU | Median prediction |
| --- | --- | ---: | ---: |
| Prompt: 512 tokens from an empty state, 675 written operations, 319 compiled | Neural Engine, 100% of estimated cost | 0.999999 | 11.6 ms, about 44,000 tokens a second for this layer |
| Reply: token 513 from the state and convolution window the prompt program handed on, 395 written, 197 compiled | Neural Engine, 100% | 0.999998 | 0.92 ms, about 1,090 tokens a second for this layer |

Loading takes 1.4 s for the prompt program and 0.7 s for the reply program; compiling takes under a tenth of a second. The 8-row lookup tables hold every weight of layer 0 exactly: no weight was merged.

The first whole-layer run gave cosine 0.984. Getting from there to the table above took one change of method and three findings.

**The method: prove each primitive alone.** A whole-layer cosine says that something among 600 operations is wrong, not what. Several causes guessed from whole-layer runs were wrong (listed below). `should_run_each_bonsai_layer_primitive_on_the_neural_engine` now runs each of the layer's 16 primitives as its own Neural Engine program. Each reads the real layer's exact fp32 values, rounded to fp16, and is compared with exact fp32 maths for that primitive alone. The error is measured per vector, a head's 128 channels at one token relative to that vector's own length, because a per-head normalization turns a small vector's error into a full-sized one that a whole-tensor cosine hides. The first run named every cause.

| Primitive, alone on the Neural Engine | Overall error | Typical vector | Before its fix |
| --- | ---: | ---: | --- |
| Input RMS norm; post-mixer RMS norm | 6.4e-4; 7.6e-4 | 5.2e-4; 6.5e-4 | |
| Hadamard rotations (hidden, values, post-mixer, intermediate) | 3.1e-4 to 3.2e-4 | 3.1e-4 to 3.3e-4 | |
| Query, key, value and gate projection, 2,048 → 8,192 | 2.4e-4 | 2.5e-4 | |
| Causal convolution and SiLU | 4.7e-4 | 4.7e-4 | keys 4.5e-2 with the Neural Engine's SiLU |
| Per-head L2 norms of queries and keys | 5.6e-4 | 4.5e-4 | |
| Update and decay gates | 3.9e-4 | 3.5e-4 | update rates 3.3e-3 with the Neural Engine's sigmoid |
| Chunked recurrence | 4.9e-4 | 4.6e-4 | 9.7e-3 overall, quiet heads up to 13 %, at the model's scale |
| Gated head RMS norm | 1.1e-3 | 9.3e-4 | 1.7e-2 with the Neural Engine's SiLU |
| Output projection, 2,048 → 2,048 | 2.2e-4 | 2.2e-4 | 3.1e-3 without the input gain |
| Gate and up projection, 2,048 → 12,288 | 6.8e-4 | 7.2e-4 | |
| `silu(gate) · up` | 5.0e-4 | 4.6e-4 | 2.7e-2 with the Neural Engine's SiLU |
| Down projection, 6,144 → 2,048 | 3.8e-4 | 3.8e-4 | 8.4e-3 without the input gain |

Every primitive is wholly on the Neural Engine when it runs alone. The bar is 2e-3 for the overall error and for the typical vector, about four fp16 rounding steps.

- **The Neural Engine's `silu` is an approximation, 4.6 % off.** `should_compare_inexact_forms_with_their_replacements_on_the_neural_engine` runs each form over the MLP gate's real pre-activations (−3.9 to 3.5). `x · sigmoid(x)` is no way out, because Core ML fuses it back into `silu`. `x / (1 + exp(−x))` is 4.4e-4 off and is what the layer uses (`accurate_activations.rs`); `x · (½ + ½ tanh(x/2))` is 8.9e-4. The `sigmoid` operation is 1.7e-3 off and `1 / (1 + exp(−x))` is 3.8e-4. The exponent is bounded at 11 so `exp` stays inside fp16.
- **The Neural Engine's `softplus` is far off for large inputs.** Layer 0's decay biases reach +10, and the log-decays came out at cosine 0.950 with errors up to 6.6. `relu(x) + softplus(−|x|)` only evaluates it where its value lies in (0, ln 2], and the log-decays are then exact to 3.9e-4.
- **The Neural Engine drops products below fp16's smallest normal value, 6.1e-5.** The recurrence is linear in the queries and in the values. The model's queries have length 1/√128, elements near 0.008, and a quiet head's values are near 0.05, so products with the state fell under that floor. With unit-length queries the typical vector's error falls from 2.3e-2 to 3.1e-3, and with the values also multiplied by 16 it falls to 4.6e-4, every head inside 2e-3. The gated head norm after the recurrence absorbs the gain in its ε, so nothing has to be divided back. The state a program hands on carries the factor of 16, so the prompt and reply programs must agree on it. The same floor explains the output and down projections, whose inputs have rms 0.066 and 0.045: read through a gain of 64 and divided back, they go from 3.1e-3 and 8.4e-3 to 2.2e-4 and 3.8e-4.
- **Placement of a whole program is fragile.** The 512-token layer fell to the CPU as a whole (207 ms instead of 11.6 ms), with five matmuls and a `softplus` reported as refused, while the same graph with extra outputs ran entirely on the Neural Engine. Tried one output at a time, only the recurrence's own output makes the difference: without it Core ML merges the recurrence's last reshape into the head norm after it. The layer program now always returns that value (2 MB at 512 tokens). Every journey prints the placement, so a later layer or shape that falls back will be named.
- **The Neural Engine refuses a reshaped lookup-table weight.** A weight decoded as `[outputs, inputs, 1, 1]` and reshaped for a matmul sent the whole layer to the CPU. `constexpr_lut_to_dense` can decode straight to a matrix, which the matmul takes.
- **The one-token step runs on the Neural Engine once it is part of a whole layer**, as rung 2 hoped: 0.92 ms for the layer.

Causes that were guessed from whole-layer runs and were wrong:

| Guess | What was tried | What the primitives showed |
| --- | --- | --- |
| The RMS norm loses small heads | `layer_norm` over `[x, −x]` (layer cosine 0.984), dividing by the largest value and dropping ε (0.728), carrying ε exactly (0.989) | The norm kept is within 7.6e-4. The others were only ever measured while the SiLU was inexact, so those figures say nothing about them |
| The 1 × 1 convolution sums in fp16 | Projections as matmuls: every stage read 1.000000, but the whole program had fallen to the CPU, so that was the CPU's arithmetic | The projection is within 2.4e-4 as a matmul. The convolution form was not measured alone |
| The matmul's running sum is fp16 | Predicted 6e-3 over 2,048 terms | The big projections are at rounding level; rung 2's exact sum of 2,048 terms already said so |
| SiLU outputs fall below fp16's range | Looked at the worst key heads | Their vectors were of ordinary size (reference norm 0.999) and 10 % off: the SiLU itself was wrong |
| A few very large channels dominate the residual | Measured the normalized stream | The largest 12 channels hold 4 % of the energy |

Still open after this rung:

- One recurrence vector in 8,192 (head 11, token 460) is far off even with the gain. It does not show in the layer's cosine, and it has not been looked at.
- The gains (16 for the values, 64 before two projections) were chosen on layer 0 and one prompt. Rung 4 has to check every layer for overflow and for inputs that are still too small.
- `reduce_mean` and `layer_norm` may be accurate after all, and would be fewer operations than the norm kept.

### Rung 3b: one real full-attention layer

`should_run_one_bonsai_attention_layer_on_the_neural_engine` runs layer 3, the first of Bonsai 2B's six full-attention layers, as one program: the input norm, the Prism rotation, one stacked ternary projection for queries, output gate, keys and values, the per-head norms, the rotary position turn, causal grouped-query attention, the sigmoid output gate, the output projection and the MLP. The reference is again today's GPU engine running the same layer from the same input, over the coding fixture's first 513 tokens. An exact fp32 version of the layer (`attention_layer_reference`) agrees with the GPU to cosine 1.000000. Measured on an M5 Pro:

| Program | Where Core ML put it | Cosine against the GPU | Median prediction |
| --- | --- | ---: | ---: |
| Prompt: 512 tokens with no context, 353 written operations, 175 compiled | Neural Engine, 100% of estimated cost | 0.999999 | 8.0 ms, about 64,000 tokens a second for this layer |
| Reply: token 513 over 1,024 context slots, 512 of them holding the prompt program's keys and values, 378 written, 186 compiled | Neural Engine, 100% | 1.000000 | 0.92 ms, about 1,080 tokens a second for this layer |

Loading takes 1.0 s for the prompt program and 0.7 s for the reply program. No weight of layer 3 was merged by its lookup tables. Both programs passed on their first run: the rules rung 3 found (the accurate sigmoid, the projection's input gain, matmul projections) were written in from the start.

How the layer is written:

- **Fixed-size key-value state.** A program is written for a number of context slots. It reads the earlier tokens' keys and values from two inputs of that size and a mask of one number a slot: 0 for a slot holding a token, −10,000 for an empty one. It returns its own tokens' keys and values, and the CPU copies them into the next free slots (`attention_context_slots.rs`). The slots are never copied inside the program: their scores are one matmul and their share of the attended values another, so a reply token costs two matmuls over the context and nothing that grows.
- **Rotary positions are inputs.** The cosines and sines of a program's own tokens are two small inputs (32 numbers a token) the CPU fills, so one program serves every position. Keys are stored already turned.
- **Tokens stay on the last axis and the softmax runs over axis 1**, the layout the Neural Engine's own operations use. Query heads are grouped by the key-value head they read (four each), so the whole attention is two batched matmuls and one softmax.

Each primitive attention adds was then run alone by `should_run_each_bonsai_attention_primitive_on_the_neural_engine`, over layer 3's exact values, against the same bar of 2e-3:

| Primitive, alone on the Neural Engine | Overall error | Typical vector |
| --- | ---: | ---: |
| Query, gate, key and value projection, 2,048 → 5,120 | 2.3e-4 | 2.5e-4 |
| Query head RMS norm, 8 heads of 256 | 6.1e-4 | 4.9e-4 |
| Rotary turn of the queries | 1.9e-4 | 0 (three quarters of a head does not turn) |
| Causal attention over 512 tokens, no context | 7.5e-4 | 6.6e-4 |
| Attention of 64 tokens over 1,024 slots holding 448 | 8.1e-4 | 7.0e-4 |
| Sigmoid output gate | 5.2e-4 | 5.3e-4 |
| Rotation before the output projection | 3.1e-4 | 3.1e-4 |
| Output projection, 2,048 → 2,048, with the input gain | 2.1e-4 | 2.1e-4 |

- **A one-token attention alone is placed on the CPU.** As a program of its own, one reply token over 1,024 slots is so small that Core ML puts all 30 operations on the CPU, each reported as one the Neural Engine could run. There the fp16 matmuls sum in fp16 and the result is 0.5 % off. Inside the whole layer the same operations run on the Neural Engine and the reply token matches the GPU to cosine 1.000000. The context case above therefore reads 64 tokens, which Core ML does place on the Neural Engine. Worth remembering at rung 4: a program has to be heavy enough for Core ML to choose the Neural Engine, and the CPU's fp16 is the less accurate of the two.
- **The attended values needed no gain.** Attention weights are small, and a small weight times a small value could have fallen under fp16's floor as the recurrence's products did. On layer 3 it does not show: the values' rms is 0.096 into the output projection and the attention is within 7.5e-4 as it is.

`attention_contracts` checks the attention and rotary programs on Core ML's CPU at small shapes against the fp32 reference (a prompt, a reply over partly empty slots, every slot empty, a later position), so the maths is checked on any Mac and in CI.

Still open after this rung:

- Only layer 3 and one prompt were measured. Rung 4 runs all six attention layers and prints each one's placement and cosine.
- A prompt longer than one program needs the prompt program written with context slots as well, which the context case above shows the Neural Engine takes.
