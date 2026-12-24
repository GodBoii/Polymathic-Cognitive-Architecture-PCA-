# PCA revival experiments

## Decision

Keep the addressed workspace as a structured reasoning experiment. Leave extra refinement off for short text baselines until it earns its cost. The standard latent loop failed the main test. The new variant succeeded when given explicit entity addresses, terminal states and an objective that rewards matching an address to itself. This distinction is central to interpreting the result.

[Per-run measurements](revival_results.json) include all seeds, inference-depth sweeps, controls and the GPU profile. The Windows runs used an RTX 3050 Laptop GPU with 4 GB, PyTorch 2.10.0+cu128 for CUDA and 2.12.1+cpu for CPU experiments. Concurrent jobs and GPU warm-up affected wall times. Compare accuracy at equal examples and updates here. These are not matched-FLOP or latency benchmarks.

## Does latent refinement improve answers?

The first test sampled eight objects and four rooms. Training queries crossed one to three links. Over three seeds, a four-layer Transformer reached 99.74% and 100% on four and five links. PCA with the refinement bypassed averaged 68.20% and 71.03%. Four refinements reduced that to 26.20% and 27.44%. Worlds with a single long chain can make the target predictable from the graph structure. On five links there is only one longest chain.

The more stringent test has twenty entities in four disjoint chains of length five. Every world gets four queries at each depth, one per room. This removes the benefit of always predicting the dominant room. The model sees the query ID followed by the parent ID of each object in address order. The generator uses a new random permutation of the same IDs in each world. The answer is one of four rooms. Chance is 25%.

Each GPU condition used 800 AdamW updates, 128 examples per update and seeds 42, 43 and 44. Only distances one to three occur during training. Evaluation uses the same 256 independently generated worlds per seed and 1,024 queries per depth. The standard PCA uses a separate source, global latent slots and a fixed decoder start symbol. Only final room scores supervise the model. A zero-step model keeps the encoder, workspace write and decoder.

| Mean accuracy | 1 link | 2 links | 3 links | 4 links | 5 links |
|---|---:|---:|---:|---:|---:|
| Direct Transformer, 97,252 parameters | 100% | 32.45% | 27.44% | 25.29% | 23.96% |
| Standard PCA, 93,938 parameters, zero updates | 25% | 25% | 25% | 25% | 25% |
| Standard PCA, one update | 25% | 25% | 25% | 25% | 25% |
| Standard PCA, four updates | 25% | 25% | 25% | 25% | 25% |
| Addressed, 3,652 parameters, one read | 100% | 25.98% | 25.65% | 25.75% | 24.51% |
| Addressed, four reads | 100% | 100% | 100% | 99.97% | 24.61% |

The addressed variant embeds the query, retrieves a soft mixture of values keyed by entity IDs, and repeats that operation on the resulting continuous vector. It renders a class only after the reads. The test supplies one outgoing edge per object and a self-link per terminal room. The initial identity projection makes pointer following easy before learning. Even the one-read model can solve longer paths when given more reads at inference. Rolling the final states to different questions drives the four-read model's four-link score down to nearly zero. This shows the answer depends on the selected state. A direct symbolic traversal would solve these graphs exactly and cheaply.

## What must be learned?

Removing identity initialization gave about 25% with four reads on every depth. I ran a separate CPU experiment with a random projection, three curriculum stages of 267 updates, and a fresh set of 512 worlds, 2,048 queries per depth. Each stage trains one more link and uses that many reads. Optional replay replaces 32 of each 128 examples with prior examples from a buffer of up to 1,024 per earlier stage. The no-replay condition sees more unique examples.

With only answer supervision, seed 43 succeeded and the other two did poorly. With address matching, every seed solved all five depths, with and without replay. Address matching adds cross-entropy between projected address vectors and the matching rows in the embedding table. It supplies an explicit rule about memory organization. It never supplies ground-truth intermediate paths.

| Same aligned model, varied inference | Outcome |
|---|---|
| Fewer reads than links | Approximately chance on the remaining questions |
| Five reads | 100% across depths one to five in all six runs |
| Stop when nearest address is a room | 100%, averaging three reads over uniformly weighted depths |
| Replay | No measurable extra gain at ceiling |

An additional CPU stress test used eight depths from 1 through 20. At each depth it sampled 2,048 worlds with a forced path and random distractor links, then changed the last edge of each path to a different room. All six aligned checkpoints got both answers right in all 16,384 pairs each. At depth 20 the path uses every entity and has no distractors. The six checkpoints share the same test cases. They are not six independent datasets.

These outcomes demonstrate repeated lookup given an explicit graph. The structured model has a stronger prior than the generic Transformer. It does not extract graphs from prose, discover the meaning of objects, search alternative futures, or demonstrate general intelligence. The adaptive stop condition uses supplied terminal IDs. Replay here is a training buffer, not persistent personal memory. A useful next challenge would be learning to build addresses from unordered relational facts with ambiguous surface names, then testing unseen combinations and incorrect or missing links.

## Text and engineering results

The corpus contained 859 source files. Normalization and deduplication left 627 documents. Paper versions share a group. A deterministic group split yielded 495 training, 62 validation and 70 test documents. SentencePiece trained only on training text, with 4,096 tokens. Packing produced 77,501 training, 8,369 validation and 11,663 test rows of length 128 after dropping 193 validation and 292 test rows sharing any 32-token span with an earlier retained split. This covers spans within rows. It does not establish absence of semantic duplicates. The new tokenizer cannot be substituted into old 32k checkpoints.

The 425,986-parameter local preset trained on 61,440 input tokens in 120 updates at seed 42. The comparison used the first 128 center crops per split, 31 scored targets each. A 429,696-parameter causal decoder and add-one frequency model used the same training windows. Loss is mean next-token cross-entropy in nats, lower is better.

| Model | Validation | Test |
|---|---:|---:|
| Token frequency | 7.24657 | 7.37765 |
| Four-layer decoder | 7.24711 | 7.37769 |
| PCA with zero refinements | 7.24920 | Reserved |
| PCA with one refinement | 7.25025 | 7.38002 |
| PCA with four refinements | 7.24715 | Reserved |

The differences are small and provide no evidence of a text advantage. Greedy generation from “The world is” repeated “the” and punctuation. This is a plumbing and optimization test. It is too little training for a usable language model.

On the original 28,193,922-parameter configuration, one CUDA FP32 training step with a 128-token example, gradient checkpointing and hybrid Muon/AdamW peaked at 477.8 MiB of PyTorch tensor allocation. This excludes allocator reserves and driver overhead. Initial loss was 10.390 on one historical window and the current-token prediction rate was zero. Write gradient norms for Q/K/V were 0.0312, 0.0351 and 1.7124. The historical v5 arrays were used only to profile this configuration. The causal workspace can now select among up to 16 recent encoded tokens. Gates start at their specified probabilities and RMS alignment is per example. Shrinking deltas remain a diagnostic only.

A synthetic CPU image test trained the multimodal model with a constant prompt on four noisy colors for 100 updates per seed. On 512 fresh images per seed it achieved 100% with correct pixels, 26.37% shuffled and 25% blank. This establishes visual dependence on a toy task. Audio and video passed tensor smoke tests only.

## Reproduce locally

Use the repository root in PowerShell. The installed CUDA environment is local and ignored by Git. For the CPU-only experiments use the default Python. The output scripts open new files exclusively to avoid mixing runs. Choose a new output folder on each rerun.

```powershell
$gpu = ".\lrm-matrix\Scripts\python.exe"
$out = "train/runs/replicate_$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory -Path $out
python -m unittest discover -s tests -v
& $gpu scripts/profile_workspace.py
& $gpu scripts/world_experiment.py --output "$out/world.jsonl"
& $gpu scripts/balanced_worlds.py --models read1 read4 direct5 0 1 4 --output "$out/balanced.jsonl"
python scripts/balanced_worlds.py --models learn4 read4 --output "$out/adaptive.jsonl"
python scripts/replay_experiment.py --output "$out/replay.jsonl"
python scripts/replay_experiment.py --align --output "$out/aligned.jsonl"
$models = (Get-ChildItem "$out/aligned*.pt").FullName
python scripts/branching_test.py @models
python scripts/query_world.py "$out/aligned.42.0.pt"
python scripts/media_control.py
```

For the text runs, build the new dataset once. The builder refuses to overwrite an existing directory. The default clean checkpoint is already present locally. The text control reads the default checkpoint. A fresh launch with existing output paths creates timestamped paths and prints them.

```powershell
if (!(Test-Path data_pipeline/artifacts/clean)) { python data_pipeline/build_clean_splits.py }
& $gpu scripts/launch_pretrain.py --config train/presets/clean_local.json
& $gpu scripts/text_control.py
& $gpu scripts/run_three_phase_ablation.py --fresh-start
```

Use the local structured checkpoint for a quick demo without retraining.

```powershell
python scripts/query_world.py train/runs/structured/aligned.42.0.pt
```

Only acyclic facts with at most 20 named objects and four supported rooms are accepted. The model receives integer IDs. The demo maps names into those IDs and maps its predicted room back into a name.

### Migration and verification

* The historical v5 logs and large presets are preserved for analysis. The known duplicate evaluation pair is rejected. Use the new split and clean preset for training.
* Keep packed shards alongside their manifests. If media files live elsewhere, set `--media-root` to the intended directory. Rebuild old caption manifests to remove copied answers.
* Resume is strict. For compatible legacy weights without matching optimizer state use `--resume-model-only`. The new rotary pairing and selective causal write change behavior even for shape-compatible old weights. Exact restart was tested on CPU with dropout, random cropping and hybrid optimization. No bitwise GPU or multi-worker guarantee is implied.
* Ten regression tests and all eight existing smoke scripts passed locally. The checks include causal isolation, batch independence, checkpoint continuity, write gradients, mask handling, offsets and span detection.
