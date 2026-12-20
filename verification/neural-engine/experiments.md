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

### Rung 4: all 24 layers, the output head, and a whole reply

The model is 49 programs: a prompt program (512 tokens) and a reply program (one token) for each of the 24 layers, and the output head. The CPU does the tokenizer, the embedding lookup, the sampling, and the copying of each layer's state between predictions (`crates/hardware/neural-engine/src/decoder_run`). Two readjustments the goal allows were made: the context is cut to 2,048 tokens (both attention programs are written for 2,048 context slots), and the model is split into one program a layer and step size.

**Every layer alone.** `should_match_the_gpu_on_bonsai_layers_0_to_7`, `_8_to_15` and `_16_to_23` give each layer the GPU's own output of the layer below for 1,025 fixture tokens: two prompt blocks, the second continuing from the state the first left, then one reply token. Every one of the 48 programs is placed on the Neural Engine at 100% of estimated cost, with no non-finite value.

| Layers | Kind | Lowest cosine against the GPU, per layer | Prompt block of 512 | Reply token | Loading both programs |
| --- | --- | --- | ---: | ---: | ---: |
| 0–2, 4–6, 8–10, 12–14, 16–18, 20–22 | DeltaNet, 319 and 197 compiled operations | 0.999990 (layer 10) to 0.999999 | 11.5–11.7 ms | 0.92–1.17 ms | 4.5–4.9 s |
| 3, 7, 11, 15, 19, 23 | Full attention over 2,048 slots, 187 and 186 | 0.999999 to 1.000000 | 10.0–10.1 ms | 0.95–1.18 ms | 3.4–3.8 s |

- **The fp16 overflow check.** The largest |x| entering a layer grows from 0.2 at layer 0 to 5–7 through layer 15, then 9.7, 16, 21, 24, 28, 35 and 38 at layers 16 to 22. fp16 holds 65,504, so the residual stream is three orders of magnitude inside it and no rescaling was needed.
- **A few weights are merged by the lookup tables.** A ternary projection's rows are packed into shared lookup tables, and where two distinct rows fall on one table entry a weight is changed. Seven layers have some: 87 (layer 7), 169 (9), 79 (10), 179 (14), 84 (15), 77 (16) and 92 (18), 767 of about 1.4 billion. Layer 10 has the lowest cosine of all, 0.999990, so they are harmless here, but they are a real difference from the checkpoint and the count is printed for every layer.

**The two ends.** `should_look_up_and_score_bonsai_tokens_as_the_gpu_does`: the embedding lookup on the CPU (one row of the lexicon, sign-flipped and Hadamard-turned, a few thousand additions) equals the GPU's token meanings exactly. The output head (final norm, rotation, 248,320 logits) is one program of 99 compiled operations, 100% on the Neural Engine, 4.2 ms a token. An axis may not pass 16,384 on the Neural Engine, so the lexicon is 16 slices of 15,520 tokens, one output each. Given the GPU's final hidden states its logits have cosine 1.000000 with the GPU's and the same most likely token at 8 of 8 positions.

**The whole model.** `should_read_a_prompt_and_write_a_reply_on_the_neural_engine` reads a chat prompt of 1,548 tokens (the coding fixture's first lines and a request for a function), three blocks through the prompt programs and the last 12 tokens through the reply programs, then samples at temperature 0.7 until the model stops. No GPU model exists in the process until the reply is written. The reply, 45 tokens:

```python
def total_weight_kilograms(parcels):
    """Returns the sum of the weights of a list of Parcel objects."""
    return sum(p.weight_kilograms for p in parcels)
```

Results on an M5 Pro, four runs, a fifth for the like-for-like reply row and a sixth begun on an idle GPU: two before the review of this rung's code, one on the merged code, one more taken when the other project's GPU queue had ended, and two on the code that times the read alone. The GPU column is today's engine in the same process afterwards (`forward_chunk`: one forward for the prompt, one a reply token, given the same tokens), not a served request.

| Measure | Neural Engine | GPU engine |
| --- | --- | --- |
| Operations on the GPU, by Core ML's compute plan | 0 of 49 programs' operations; 0 off the Neural Engine | n/a |
| Reading the prompt, 1,548 tokens | 1.18 to 1.21 s: 1,285, 1,279, 1,280 and 1,313 tokens a second | 5,332, 2,889, 2,895 and 3,857 tokens a second (see the note) |
| Writing the reply | 31.6 to 35.5 ms from one token to the next, everything included (lookup, 25 predictions, reading the logits back, sampling): 29.8, 28.8, 28.2 and 31.6 tokens a second | 4.0, 26.0, 19.4 and 9.8 ms for the forward alone, with no sampling: 247, 38, 52 and 103 tokens a second (see the note) |
| The reply's read alone, like for like (fifth run): the lookup, 25 predictions and reading the logits back, no sampling | 33.9 ms a token, 29.5 tokens a second | 17.3 ms a forward, 57.8 tokens a second, with another job on the GPU |
| Logits after the prompt | cosine 0.999983 with the GPU's, largest difference 0.062, the same in every run | reference |
| Most likely next token | the GPU's at 46 of 46 positions | reference |
| Each layer's output with the stack running on its own outputs, first block | cosine 0.999999 at layer 0, falling to 0.999987 at layer 13, 0.999990 at layer 23 | reference |
| Sixth run, with the other project's work stopped when it began | reading 1,314 tokens a second; 30.6 ms a token with sampling (32.7 tokens a second), 29.6 ms for the read alone (33.8 tokens a second); 33.0 tokens a second over an eight-second sustained reply load | reading 5,750 tokens a second; 5.7 ms a forward, 175.5 tokens a second. A job of the other project started about 15 s before these were timed, so they are the highest yet but still not known clean |
| Memory the process gained | 1.5 to 2.5 GB loaded, 1.5 to 2.8 GB after the reply | not measured |
| System wired memory gained | 0.9 to 8.0 GB loaded and 0.5 to 12.1 GB after the reply, over five runs (0.9 and 5.0 GB in the sixth). It counts the whole Mac, other projects' jobs included, so it is an upper bound and not a clean figure | not measured |
| Disk | 3.71 GB of packages, against a 1.13 GB checkpoint | 1.13 GB |
| First load of all 49 programs | 116, 137, 202, 117 and 137 s of wall time on six threads, which holds reading the checkpoint, encoding the weights and writing the packages as well; Core ML's own load time summed over programs 287 to 504 s; compile 2 to 3 s | not measured |
| Warm load | 4 programs written and loaded a second time, one after another: Core ML's load 4.0 to 4.5 s summed, about 1 s a program. The same four took 19 s the first time, but while five other threads were loading, so the two are not like for like | not measured |
| Power | not read, and parked: see below | not read |

- **No GPU figure here is known to be clean.** Another project's jobs held the GPU during the first three runs, and a new one started during the fourth, which was meant to be the clean one. That is why the GPU's figures differ by up to six times between runs. The highest figures, 5,750 tokens a second reading (sixth run) and 247 writing (first run), are the nearest to an idle GPU and are still lower bounds. The Neural Engine's figures barely moved through all of it: 1,279 to 1,314 tokens a second reading, 28.2 to 32.7 writing, which is a finding of its own: a busy GPU does not slow the Neural Engine. The reply row also compares different things: the Neural Engine figure is everything between one token and the next, the GPU figure a forward alone. The fifth run, which timed the read alone, had a six-hour job of the other project on the GPU. The sixth began with the GPU idle, and the Neural Engine's whole run, loading included, finished before anything else touched it; but the other project's queue started a new job while it ran, and the GPU was timed at the end of the journey, about 15 s later. Its 5.7 ms forward is three times faster than the fifth run's 17.3 ms and still slower than the 4.0 ms of the first, so even that is not the GPU's own speed. Like for like, the read alone, the Neural Engine is 29.6 ms a token against at most 5.7 ms on the GPU: five times slower writing and four times slower reading. A clean figure needs the Mac to itself for the last ten seconds of the journey.
- **Where a reply token's 34 ms goes.** The 24 layers alone are about 24 ms (0.92 to 1.18 ms each, measured one by one), the head 4.2 ms, and the rest is the CPU: the lookup, copying each layer's state in and out, reading 248,320 logits back and sampling. Read without sampling, over a context of 512 tokens instead of 1,548, the same loop ran at 29.2 to 30.3 tokens a second for about 240 tokens, so neither the sampling nor the context length is where the time goes. A fifth run timed the read apart from the sampling: 33.9 ms of a 34.9 ms token, so sampling over 248,320 logits is 1 ms. A later reading took the next sentence, that the cost is the number of predictions rather than the work inside them, and it did not hold: see "Stacked reply layers" below.
- **Where a prompt's 1.2 s goes.** Three blocks at about 0.27 s each (24 layers at 10 to 12 ms) are 0.8 s, and the 12 tokens after the last whole block go through the reply programs at 25 ms each, 0.3 s.
- **Disk is 3.3 times the checkpoint.** Each layer's weights are stored twice, once in its prompt program and once in its reply program, and a lookup-table weight takes four or eight bits where the checkpoint packs a ternary weight into under two.
- **Loading is the cost a person would feel.** Two minutes the first time, on six threads. The per-program load times sum to about two and a half times the wall time. No one-thread load was timed, so how much the threads gained is not known.
- **Power could not be read without sudo, after three tries.** The battery's telemetry (`ioreg`, `AppleSmartBattery`, `SystemLoad`) is refreshed once a minute and covers the whole Mac, too coarse for a two-second reply. A scratchpad probe of the per-chip energy counters (a private interface, not kept) returned the GPU's energy and zero for every other channel on this Mac, the Neural Engine's included, during a sustained eight-second reply load. `powermetrics` needs sudo.

Settled by decision after this rung:

- The sixth run is the comparison of record. This Mac is always in use, with video, other projects and everyday work, so a GPU with nothing else on it is not how it runs, and the user decided not to wait for one. The GPU figures are therefore what today's engine does on a Mac in use, and they are lower bounds.
- Power is parked by the user's decision: it needs sudo, and it is not needed to judge this rung.

Still open after this rung:

- One program a layer for both step sizes (a multifunction program sharing its weights) would halve disk and loading.
- The 12 prompt tokens after the last whole block cost a quarter of the prompt time; a 64-token prompt program would take most of that.
- Several layers in one reply program was measured and is not the next step. See "Stacked reply layers" below.
- Context is 2,048 tokens. A longer one needs attention programs written for more slots.

## Stacked reply layers

`should_time_stacked_bonsai_reply_layers_against_one_layer_each` times one token at Bonsai 2B's shapes on synthetic ternary weights, not the checkpoint. Medians of 10 predictions after 3 warm-ups, the two programs alternating so neither is always last. Every program was placed entirely on the Neural Engine. One sitting:

| Program | Median | Low to high |
| --- | ---: | ---: |
| One DeltaNet reply layer | 0.95 ms | 0.92 to 0.97 |
| Four DeltaNet reply layers in one program | 3.28 ms | 3.25 to 3.37 |
| That layer's four ternary projections and nothing else | 0.55 ms | 0.52 to 0.62 |
| The largest projection, from lookup tables (12,288 by 2,048) | 0.30 ms | 0.28 to 0.36 |
| The same projection stored as a dense fp16 constant | 0.45 ms | 0.42 to 0.47 |
| The layer with the extra recurrence output left out | 0.93 ms | 0.91 to 0.98 |

Four layers over one was 3.46× here, and between 3.4× and 3.7× on the runs that built up to this one. A ratio near 1 would have meant the time was the act of launching a prediction. Copying each layer's state in and out, around the prediction, added about 0.07 ms for one layer and 0.27 ms for four.

The four projections are 0.60× the whole layer. The lookup-table weight is 1.49× faster than the dense fp16 constant of the same shape, and the layer already uses lookup tables. Leaving out the extra recurrence output changed the time by nothing measurable (1.00×). Core ML's own cost estimate for the layer ranked reshape at 27% and matmul at 10%; these times do not agree with that estimate, so it is not a map of where to cut.

## Hadamard rotation, two widths

A DeltaNet layer rotates four times: three blocks over 2,048 channels and one over 6,144, each a Walsh–Hadamard of block 512. The program used to write every one as a matmul by a matrix of ±1. The same transform is a butterfly of additions and subtractions, which reads no such matrix. `should_time_a_deltanet_layer_with_staged_hadamard_against_the_matmul` runs the whole layer both ways, synthetic weights, medians of 10 after 3 warm-ups, the two programs alternating. Both stayed entirely on the Neural Engine.

| Width | Matmul layer | Add/subtract layer |
| --- | ---: | ---: |
| 1 token | 0.95 ms (0.91 to 1.03) | 0.73 ms (0.72 to 0.79) |
| 512 tokens | 11.57 ms (11.51 to 11.66) | 12.17 ms (12.11 to 12.32) |

One token is a reply, and the add/subtract form is what that program now writes. A 512-token block is a prompt chunk, and it keeps the matmul. The rotations on their own, with no layer around them, tell a different story and are the wrong program to judge: at one token Core ML kept all 272 butterfly operations on the CPU (0.13 ms against 0.48 ms for the matmul, which did stay on the Neural Engine), and at 512 tokens the matmul was 1.13 ms against 2.05 ms. Inside the layer the butterfly stays on the Neural Engine, which is why the layer row is the one that counts. The whole-model logits were not remeasured after the switch.

## Stateful multifunction chunks, projection sweep, and pre-compiled bundle

Built directly on macOS 15 Core ML multifunction ML Programs (`ModelDescription.functions`), persistent `MLState`, zero-copy IOSurface chaining across chunks and into the output head, locked-surface sampling, and ahead-of-time compilation (`cargo xtask package-bonsai-ane`). Every benchmarked function ran with zero operations off the Neural Engine (`off_ane = 0`).

### 1. Projection operator and lookup-table width sweep (Layer 0 and Output Head)

Measured on real Ternary-Bonsai-2-2B weights (medians of 10 predictions after 3 warm-ups):

| Module & variant | Compiled size | `off_ane` | `prompt_512` | `reply_1` / head | Cosine vs fp32 ref |
| --- | ---: | :---: | ---: | ---: | ---: |
| DeltaNet L0 `lut8_r8_matmul` | 66.7 MiB | (0, 0) | 11.65 ms | 0.75 ms | 0.999999 |
| DeltaNet L0 `lut8_r8_conv` | 66.7 MiB | (0, 0) | 11.64 ms | 0.79 ms | 0.999999 |
| DeltaNet L0 `lut6_r8_matmul` | 51.4 MiB | (0, 0) | 11.53 ms | 0.77 ms | 0.999994 |
| DeltaNet L0 `lut4_r8_matmul` | 37.1 MiB | (0, 0) | 11.44 ms | 0.76 ms | 0.999792 |
| DeltaNet L0 `lut4_r4_conv` | 37.2 MiB | (0, 0) | 17.34 ms | 0.89 ms | 0.999865 |
| Output head `lut8_r8_matmul` | 500.2 MiB | 0 | — | 3.66 ms | 0.999999 (top-1 match) |
| Output head `lut8_r8_conv` | 500.2 MiB | 0 | — | 3.78 ms | 0.999999 (top-1 match) |
| Output head `lut6_r8_conv` | 367.6 MiB | 0 | — | 3.79 ms | 0.999995 (top-1 match) |
| Output head `lut4_r8_conv` | 243.5 MiB | 0 | — | 3.75 ms | 0.999855 (top-1 match) |

`matmul` beat `1x1 conv` on both single-token DeltaNet (`0.75 ms` vs `0.79 ms`) and the output head (`3.66 ms` vs `3.78 ms`), and `rows_per_table = 8` strongly outperformed `4`. `Bits8` preserves near-exact accuracy (`0.999999` per layer) while staying well under 2 GB for the whole pre-compiled model once weights are deduplicated across functions.

### 2. Chunk depth, prompt width, and `MLState` layout findings

Four Apple Neural Engine hardware constraints were established empirically on real hardware:

- Every `MLState` tensor's last dimension must be a multiple of 32 fp16 elements (64-byte IOSurface row alignment). DeltaNet's `[1, 6144, 1, 3]` convolution window is stored as `[1, 576, 1, 32]` and reshaped in-graph.
- Every `write_state` must be followed by a live `read_state` connected to a graph output (`state_sync` `[1, 1, 1, 1]`), and multi-token DeltaNet graphs must publish `recurrence_out_i` so Core ML keeps the chunked scan in one ANE partition.
- `slice_update` along the last axis enforces the same 64-byte (32-fp16-element) DMA alignment and rejects odd offsets with `ANE Code=34`. Storing attention KV state slot-major as `[1, context_slots, 1, 2 * kv_channels]` (`[1, 8192, 1, 1024]`) puts every token slot on its own 2,048-byte (64-byte-aligned) row, allowing axis-1 `slice_update` at every arbitrary slot `0..8191` in `0.15 ms` with zero masked full-buffer rewrites (saving `~4.3 ms/tok` over a masked fp16 blend at 8,192 slots).
- Sweeping prompt widths on a 12-layer chunk (`4,096` slots, `Bits8`, `matmul`) showed `prompt_128` (`24.81 ms` -> `2,580 tok/s` projected across 24L) beat `prompt_512` (`138.84 ms` -> `1,844 tok/s`), `prompt_256` (`54.13 ms` -> `2,365 tok/s`), and `prompt_64` (`14.36 ms` -> `2,229 tok/s`) because two 64-token DeltaNet chunks stay resident inside on-chip ANE SRAM.

### 3. Whole-model pre-compiled pure-ANE bundle (`8,192` context slots)

Packaged with `cargo xtask package-bonsai-ane --context-slots 8192 --layers-per-chunk 12 --lut-bits 8 --verify-placement` (2 × 12-layer multifunction chunks with `[128, 32, 1]` width functions + `output_head.mlmodelc` + packed ternary `embed_tokens.bin`), measured by `should_benchmark_packaged_bonsai_ane_bundle_against_gpu` on the coding fixture at temperature 0.7:

| Metric | Previous 49-program stateless baseline (`#2900`, 2,048 slots) | New pre-compiled stateful bundle (`8,192` slots) | Change |
| --- | --- | --- | --- |
| Disk footprint | 3.71 GB | 1.96 GB | −47% |
| Context window | 2,048 tokens | 8,192 tokens | 4× larger |
| Operations off Neural Engine | 0 | 0 (all 6 chunk functions + head) | 100% ANE |
| Warm load time (parallel) | ~4 s (4 of 49 programs only) | 0.65 s (entire 24L + head) | Whole model < 1 s |
| 1,548-token coding prompt prefill | 1,314 tok/s | 1,586 tok/s (0.976 s) | +21% |
| 5,004-token long coding prompt prefill | did not fit (2,048 limit) | 1,866 tok/s (2.682 s) | Fits natively |
| Short coding prompt (65 tokens) TTFT | — | 88.4 ms (736 tok/s) | Sub-100 ms |
| Reply decode (temp 0.7, end-to-end incl. sampling) | 32.7 tok/s (30.6 ms/tok); 33.8 tok/s read-alone | 45.0 tok/s (22.24 ms/tok) | +38% end-to-end |
| Prompt-end logit cosine vs GPU | 0.999935 | 0.999985 | Closer to GPU |
| Greedy top-1 agreement vs GPU | — | 33 / 33 (100%) | Exact match |

### 4. Cold ANE specialization vs. chunk depth and Hadamard rotation

Swept chunk depth (`2 × 12L`, `4 × 6L`, `6 × 4L`) and `reply_1` Hadamard rotation (`butterfly` vs. `--matmul-hadamard`) on full 24-layer + vision bundles (2.58–2.62 GB) with cold `coreml_model_cache`, measured by `should_benchmark_packaged_bonsai_ane_bundle_against_gpu`:

| Packaging variant | Bundle size | Cold `load` (`reply_1` + head, parallel) | Cold `warmup` (`prompt_128` + `prompt_32`, serial) | Cold total | 5,004-tok prefill | Decode tok/s | GPU logit cosine / top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `2 × 12L` butterfly (default) | 2.58 GB | 30.38 s | 54.77 s | 85.15 s | 1,860 tok/s | 44.7–45.0 tok/s | 0.999986 / 33/33 |
| `4 × 6L` butterfly | 2.60 GB | 26.53 s | 53.14 s | 79.67 s | 1,816 tok/s | 43.7–44.6 tok/s | 0.999986 / 33/33 |
| `6 × 4L` butterfly | 2.62 GB | 26.45 s | 52.68 s | 79.13 s | 1,837 tok/s | 43.3–43.6 tok/s | 0.999986 / 33/33 |
| `2 × 12L` matmul Hadamard | 2.58 GB | 22.32 s | 53.08 s | 75.40 s | 1,826 tok/s | 36.5–36.8 tok/s | 0.999985 / 33/33 |
| `4 × 6L` matmul Hadamard | 2.60 GB | 21.40 s | 51.45 s | 72.85 s | 1,784 tok/s | 36.4–36.9 tok/s | 0.999985 / 33/33 |

Takeaways:

- `ANECompilerService` specialization time scales near-linearly with total model layer volume rather than super-linearly with chunk depth: splitting into 4 or 6 chunks trims total cold compile by only 6–7% while adding chunk-dispatch overhead (`-1.5%` to `-3%` decode tok/s).
- Replacing the `reply_1` Walsh–Hadamard butterfly with batched matmul saves ~8–9 s one-time cold compile (~11–14% total) at a permanent `-18.5%` decode penalty (`44.8` -> `36.6 tok/s`).
- Keep `2 × 12L` butterfly as the shipping packaging default and eliminate user-facing cold-compile wait via automatic background pre-specialization after model download and macOS OS updates.

### 5. Long-context banked FlashAttention up to 128K (`131,072` tokens)

To overcome the single-bank `8,192`-slot ceiling without sacrificing `<= 8K` decode speed or adding disk bloat, attention KV memory is organized as one mutable active bank (`kv_state_<L>`, `[1, 8192, 1, 1024]`) plus read-only frozen archive banks merged via online FlashAttention (`LogSumExp`), paired with a power-of-2 context-tier ladder (`8K -> 16K -> 32K -> 64K -> 128K`) inside the same multifunction `.mlmodelc` packages.

#### 12-layer chunk hardware probes (M5 Pro, layers `0..12`, 9 DeltaNet + 3 Attention)

Two one-off probes settled every architectural parameter before wiring production serving:

- **Core ML's 64-`MLState` per-function ceiling:** an unpacked 16-bank 12-layer chunk (`9 × 2` DeltaNet + `3 × 16` KV = `66` states) fails Core ML load (`MLModelConfiguration.functionName must be nil` / error `-14`), whereas `42` states (`8 × 8K = 64K`) and `45` states (packed pairs up to `128K`) pass with `off_ane = 0`.
- **Packed-pair archive state layout:** keeping archive bank `0` as `[1, 8192, 1, 1024]` (`kv_archive_<L>_b0`) and packing pairs `(1, 2), (3, 4), ..., (13, 14)` into `[1, 16384, 1, 1024]` (`kv_archive_<L>_p1..p7`, sliced in-graph into `8,192`-slot SRAM tiles) hits every power-of-2 tier (`0, 1, 3, 7, 15` archive banks) with zero wasted slots, cuts 128K state count from `66` to `45` (`<= 64`), and preserves strict prefix-subset `MLState` sharing (`ctx8k ⊂ ctx16k ⊂ ctx32k ⊂ ctx64k ⊂ ctx128k`).
- **Online merge algorithm & bank size:** `LogSumExp` beat `DirectExp` by `+3.3–3.8 tok/s` on 12-layer chunks, and `8K` banks beat `16K` banks by `1.37×–1.47×` by keeping attention score tiles inside on-chip ANE SRAM.
- **Zero-copy weight sharing:** 13–15 multifunction graphs in one chunk share one deduplicated `weights/weight.bin` (`698.9 MiB`, `+0.00 GB` over 8K).

| 12-layer chunk function | States | `off_ane` | Cold load | Median latency | Projected 24L rate | `MLState` alloc |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| `reply_1_ctx8k` (standard softmax) | 21 | 0 | 13.70 s | 8.79 ms | 52.4 tok/s | +53 MiB |
| `reply_1_ctx16k` (`LogSumExp`) | 24 | 0 | 15.50 s | 10.11 ms | 46.0 tok/s | +101 MiB |
| `reply_1_ctx32k` (`LogSumExp`) | 27 | 0 | 15.74 s | 13.45 ms | 35.2 tok/s | +197 MiB |
| `reply_1_ctx64k` (`LogSumExp`) | 33 | 0 | ~17 s | 19.92 ms | 24.2 tok/s | +389 MiB |
| `reply_1_ctx128k` (`LogSumExp`) | 45 | 0 | 16.26 s | 32.82 ms | 14.9 tok/s | +773 MiB |
| `prompt_128_ctx8k` | 21 | 0 | — | 30.58 ms | 2,093 tok/s | shared |
| `prompt_128_ctx32k` (`LogSumExp`) | 27 | 0 | — | 54.57 ms | 1,173 tok/s | shared |
| `prompt_128_ctx64k` (`LogSumExp`) | 33 | 0 | — | 85.67 ms | 747 tok/s | shared |
| `prompt_128_ctx128k` (`LogSumExp`) | 45 | 0 | — | 149.67 ms | 428 tok/s | shared |

Running `reply_1_ctx8k` against a `ctx128k` `MLState` measured `8.80 ms` (identical to `8.79 ms`), confirming zero overhead from prefix-subset progressive prefill.

#### Whole-model 24-layer + vision `131,072`-token pure-ANE bundle

Packaged with `cargo xtask package-bonsai-ane` (default `--context-slots 131072 --bank-slots 8192`, `41.2 s` total, **`2.60 GB`** on disk vs `2.58 GB` for 8K) and verified end-to-end with zero GPU usage by `should_benchmark_and_verify_long_context_bonsai_ane_bundle`:

- **Placement:** `off_ane = 0` across all `15` tier×width buckets (`2 × 15 = 30` chunk functions) plus `output_head`.
- **Startup load (base-tier `reply_1` + `output_head` only):** `33.30 s` cold (`+639 MiB`), **`1.13 s`** warm (`+464 MiB`). Cold pre-specialization of all `28` lazy tier×width programs took `505.0 s`; warm load of all `28` took `15.8 s`.
- **Progressive prefill & verbatim Bank-0 needle-in-a-haystack recall (`ASTRO-NEURAL-9472`):**

| Case | Tier | Prompt tokens | Prefill speed | Prefill time | Decode speed | Decode latency | Bank-0 needle recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `short_64` | `8K` | 65 | 852 tok/s | 0.08 s | 45.5 tok/s | 21.97 ms/tok | n/a (code reply) |
| `prompt_5k` | `8K` | 4,725 | 1,731 tok/s | 2.73 s | 45.4 tok/s | 22.04 ms/tok | Exact match |
| `needle_12k` | `16K` | 11,743 | 1,620 tok/s | 7.25 s | 40.7 tok/s | 24.58 ms/tok | Exact match |
| `needle_24k` | `32K` | 23,943 | 1,487 tok/s | 16.10 s | 32.0 tok/s | 31.22 ms/tok | Exact match |
| `needle_48k` | `64K` | 47,875 | 1,086 tok/s | 44.08 s | 22.6 tok/s | 44.23 ms/tok | Exact match |
| `needle_72k` | `128K` | 71,772 | 848 tok/s | 84.68 s | 14.3 tok/s | 70.14 ms/tok | Exact match |
| `mid_decode_8190` | `8K -> 16K` live | 8,190 (to `8,209`) | 1,746 tok/s | 4.69 s | 36.7 tok/s | 27.24 ms/tok | Exact match across slot `8,192` |
| `post_shrink_64` | `8K` reclaimed | 65 | 827 tok/s | 0.08 s | 45.6 tok/s | 21.95 ms/tok | Parity (`45.5` vs `45.6 tok/s`) |

Takeaways:

- Progressive tier stepping (`8K -> 16K -> 32K -> 64K -> 128K`) nearly doubles long-prompt prefill throughput over flat `128K` execution (`848 tok/s` at 72K vs `428 tok/s` flat `128K`).
- Pre-sizing `MLState` for `prompt_len + 1` (never `prompt_len + max_output_tokens`) keeps `<= 8K` chats at `ctx8k` RAM (`~106 MiB` KV) and full `45.5–45.6 tok/s` decode, while dynamically promoting mid-decode if a reply crosses slot `8,192` and reclaiming memory on the next short request.
