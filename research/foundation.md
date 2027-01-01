# Full-model continued pretraining

This run continues the 121,020,883-parameter unified PCA in [language integration](language_integration.md). It starts with the development-selected language checkpoint at step 6,750, preserved locally as `train/runs/private/foundation/parent.pt`. The earlier language-only process stopped at step 7,192. Foundation step numbers start at zero. All original weights are trainable. No model expansion or external pretrained model was added.

## Training data

The [source list](../data_pipeline/foundation_sources.py) records exact revisions, file names and SHA-256 hashes. Raw datasets and derived checkpoints stay local. Use each source under its own terms, including SciQ's noncommercial restriction.

| Source | Data selected | Use |
|---|---|---|
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | 7,473 training examples | Arithmetic questions with worked answers |
| [SciQ](https://huggingface.co/datasets/allenai/sciq) | 11,679 training examples | Scientific evidence, questions and correct answers |
| [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc) | 2,251 easy and 1,119 challenge training examples | Science questions paired with correct choices |
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | First training shard, 529,930 rows | Narrative text |
| [Python documentation](https://docs.python.org/3.15/download.html) | Pinned text archive | Technical prose and examples |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | One CC-MAIN-2013-20 training shard | Educational web text, admitted after tokenization |
| Existing local encyclopedia | Simple English plus three English shards | Factual prose |

The first ten ready streams contained 1,230,867 training documents and 922,973,050 training tokens, excluding FineWeb-Edu. The initial Python-Edu download contained file references only and was excluded. The [builder](../data_pipeline/foundation.py) skips short or empty documents and NULs, deduplicates case-folded whitespace-normalized text, reserves approximately 1% by document hash and tokenizes with the parent's 4,096-piece vocabulary. It publishes each source only after both token streams are complete. New streams join the running sampler at cycle boundaries. Exact document matching does not remove paraphrases or guarantee a clean split against earlier PCA runs.

## Optimization

The [trainer](../train/foundation.py) combines five activities. Data preparation can continue while training, and the language, reasoning and joint optimization phases repeat throughout the run. Evaluation uses separate checkpoint copies.

1. Verify source bytes, clean documents and create memory-mapped training and development streams.
2. Draw eight 129-token windows per step. Source sampling weights are proportional to the square root of available training tokens. Three steps in four use causal next-token prediction. The fourth reconstructs masked positions from a corrupted source using the recurrent latent encoder and teacher-forced decoder.
3. Train recurrent selection, verification and semantic reasoning on correct answers, mismatched contexts, role direction, chronology, causal contrasts, generated grammar, QNLI, MNLI and competing spans.
4. Add a rotating [task-specific loss](../train/foundation_tasks.py) with weight 0.35 to each language update. Accumulate the gradients before a single clipped AdamW step. Learning rates are 0.000008 for core, recall, reader and pilot, and 0.000015 elsewhere. Keep batch normalization statistics in the vision backbone fixed while training its weights.
5. Compare identical samples against original, expanded and language-only checkpoints on CPU, leaving the RTX 3050 for training.

| Branch | Supervision in the 24-step cycle |
|---|---|
| Reading, ranking, verification | Two QA batches from 31,152 reading rows, candidate spans, explicit wrong passages and cached retrieval outcomes |
| Recall, language generation | Question-to-answer copying and generation, 8,771 instructions, 155,918 multilingual examples and reading targets |
| Grammar and reasoning | Two generated replay batches plus entailment, temporal, role, causal and answer-span batches |
| Vision, correction, matching | 27,834 training scenes with object boxes, captions and image reconstruction, plus 4,125 replay images with descriptions |
| Audio and video | 2,500 spoken digits, 83 action videos and 2,816 audiovisual pairs for recognition, synthesis, temporal ordering and synchronization |
| Spatial and control | Voxel construction and captioning, simulated landing rollouts with policy and value targets |
| Calendar and task prediction | Date recall and ordering from 6,998 entities, topic and next-action labels from 1,256 local feature sequences |

The first 24 steps revealed eight zero-gradient tensors. From step 25 the run also aligns full forward question states with passage embeddings, anchors time predictions to absolute dates and uses a small negative slope for inactive squeeze/excitation units during training. All 724 parameter tensors received nonzero gradients by step 50. At step 7,200, 120,832,325 individual values differed from the parent. Unused embedding rows and individual weights can remain unchanged. Weight differences alone include optimizer effects. Peak PyTorch allocation was 2,573 MiB during the measured run.

## Fixed comparison

The saved step 7,200 checkpoint processed 7,430,400 text input positions plus 300 complete rotations of task batches. Windows can overlap. This is a small fraction of the available corpus. The CPU comparison uses the same samples and seed for each checkpoint. Lower next-token negative log likelihood is better.

| Diagnostic | 34M | 116M | 121M parent | Step 240 | Step 7,200 |
|---|---:|---:|---:|---:|---:|
| Mean text loss across seven sources | 4.358 | 4.358 | 4.358 | 3.910 | 3.400 |
| Reading exact / 256 | 95 | 96 | 101 | 100 | 99 |
| Reading accepted / 256 | 238 | 248 | 245 | 244 | 243 |
| Wrong passages accepted / 128 | 1 | 22 | 2 | 2 | 1 |
| Image match / 32 | 21 | 20 | 20 | 21 | 24 |
| Speech match / 32 | 28 | 28 | 28 | 28 | 28 |
| Video match / 10 | 8 | 8 | 8 | 6 | 6 |
| Successful landings / 1,000 | 998 | 998 | 998 | 998 | 998 |

| Next-token loss | Parent | Step 7,200 |
|---|---:|---:|
| ARC Challenge | 4.053 | 3.039 |
| ARC Easy | 3.982 | 2.991 |
| GSM8K | 4.994 | 3.262 |
| SciQ | 4.113 | 3.521 |
| Python docs | 4.954 | 3.985 |
| TinyStories | 4.315 | 3.114 |
| Simple English | 4.095 | 3.886 |

Each text metric covers eight 128-target windows per source. Windows may overlap, especially in the small ARC development streams. Lower loss on worked examples does not establish higher math accuracy. Controlled event pairs stayed at 1,280/1,280, distinct grammar pairs fell from 140 to 139 of 152 and handwritten pairs rose from 10 to 11 of 24. These are reused diagnostics. The model regressed on video and reading, so preserve the parent. The rolling checkpoint is the latest saved state, without automatic promotion to the default model.

## Local operation

The run requires the existing PCA caches, original tokenizer, private trajectory data and the matching parent. The active run writes to `train/runs/foundation/training.log` and `training.err`. Earlier records are in `pilot.log` and `continuous.log`. Model files are in `train/runs/private/foundation`. The first checkpoint was saved at step 24. After testing 240-step saves, the trainer resumed from step 7,548 with saves at multiples of 4,800 to reduce SSD writes. Each save replaces the rolling optimizer snapshot and publishes an inference bundle with recomputed recall keys. The frozen comparison snapshots are `step240.pt` and `compared.pt`.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
$dir = 'train/runs/private/foundation'
Get-Content train/runs/foundation/training.log -Tail 4
& $py -m scripts.foundation_check "$dir/parent.pt" "$dir/compared.pt"
& $py -m scripts.ask "Who built the bridge?" --context "Mira built the bridge in June." --bundle "$dir/latest.pt"
```

To prepare the data again, run `python -m data_pipeline.foundation_sources` followed by `python -m data_pipeline.foundation` in the project environment. A source that changed upstream will fail its hash check. The trainer reads published streams every 24 steps. It checks Windows battery status and pauses on battery at those boundaries. It stops if free disk space falls below 6 GiB. It does not automatically start on reboot.

To request a stop, create `$dir/STOP` and wait for the stopped record. After a shutdown or reboot, remove the marker if present and resume from the most recent optimizer state. Use a new log name to preserve prior logs.

```powershell
if (Test-Path "$dir/STOP") { Remove-Item -LiteralPath "$dir/STOP" }
Start-Process -FilePath (Resolve-Path $py) -ArgumentList '-u -m train.foundation --interval 4800' -WindowStyle Hidden -RedirectStandardOutput 'train/runs/foundation/resumed.log' -RedirectStandardError 'train/runs/foundation/resumed.err'
```
