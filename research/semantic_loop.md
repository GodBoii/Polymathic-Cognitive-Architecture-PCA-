# Semantic understanding and transferable reasoning

The [evaluation protocol](meaning_protocol.md) was committed at 9fbf8f3 before the new model. The parent is [native verification](proof_workspace.md) at c26a7fd. The parent checkpoints remain unchanged. All optimization ran locally on the RTX 3050 Laptop GPU. Training used text, labels and generated examples. No external pretrained weights, teacher outputs, remote inference or pretrained embeddings were used.

## Decision

Keep the new verifier and the two event-specific experiments optional. Carrying state across reasoning passes did not improve overall accuracy at equal operation count. The QA reviewer removed one nonmatching answer on new questions and did not add a correct answer. The controlled event experiment improved on its own grammar, with much weaker results on hand-written probes.

## Frozen reporting sets

| SciTail, 2,126 examples | Three recurrent passes | Three reset passes |
|---|---:|---:|
| Correct | 1,489 | 1,491 |
| Accuracy | 70.04% | 70.13% |
| Balanced accuracy | 68.88% | 68.42% |
| Supported examples recognized / 842 | 533 | 507 |
| Neutral examples recognized / 1,284 | 956 | 984 |
| Median GPU forward time, entire set | 42.16 ms | 42.09 ms |

The majority baseline of predicting neutral throughout scores 60.40% accuracy and 50% balanced accuracy. [SciTail](https://huggingface.co/datasets/allenai/scitail/tree/0cc4353235b289165dfde1c7c5d1be983f99ce44/snli_format) supplies both premise and hypothesis. This tests evidence classification, not open-domain science QA. No SciTail examples entered training or threshold selection. The comparison uses identical weights, batches, encoder and three executions of the same recurrent cell and attention. Reset mode reads the initial state on every pass. With dropout disabled its predictions equal one pass. Recurrent mode gained 32 correct classifications and lost 34. It recognized more positives but accepted more neutral claims. Timings use CUDA events, alternating order, two warm-ups and ten measured passes per setting. They exclude tokenization and retrieval and describe this device only. This experiment isolates state retention at inference. It does not compare separately trained depth variants.

| 128 reserved WebQuestions | Exact | Attempted | Nonmatches |
|---|---:|---:|---:|
| Parent | 11 | 28 | 17 |
| New review, reset | 11 | 28 | 17 |
| New review, recurrent | 11 | 27 | 16 |

Both new modes preserved every parent hit. The score counts a single exact match to any listed answer, not official set F1. The [reservation script](../data_pipeline/meaning_holdout.py) excluded previously used subject keys from the project WebQuestions splits, all mined title keys and earlier native question texts. The [parent run](../scripts/meaning_parent.py) stored predictions and search traces before semantic training. The [audit](../scripts/meaning_benchmark.py) found zero normalized reserved questions or science hypotheses matching the new training prompts. This does not rule out paraphrases or facts present in the underlying Wikipedia and DBpedia snapshots. No thresholds were selected on the reporting sets.

## Training and the seven priorities

1. **Same-entity contrasts.** The [data builder](../data_pipeline/meaning_pairs.py) reverses actors while retaining their names, pairs supported claims with irrelevant statements, and marks a plausible competing answer from a different question in the same SQuAD paragraph. These are weak negatives. A different annotation can still be a valid alias.
2. **Direction, time and causation.** Active and passive relations, before and after comparisons, cause reversal and events that merely precede an outcome are explicitly contrasted. Synthetic examples use a closed-world reading for temporal contradictions. A reversed relationship is insufficient evidence for the requested direction, not necessarily a contradiction.
3. **Diverse natural text.** Three epochs used 290,213 labeled examples per epoch. There were 104,702 [QNLI](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qnli) rows, 90,053 sampled [MultiNLI](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mnli) rows, 66,658 SQuAD span examples and 28,800 generated rows. QNLI asks whether a sentence answers a question and MultiNLI classifies statements. Both are mapped to a shared support target, which loses some task-specific meaning. The three-way head reserves a separate contradiction class. Epoch two maximized summed development accuracy across six tasks. There were 1,298 batches per epoch. Peak reported PyTorch allocation was 210,222,080 bytes.
4. **Relevant evidence versus overlap.** The [network](../model_core/semantic_loop.py) encodes local word context, token alignment, passage positions, year-order features, and a proposed answer mask. A comparison block reads the query for each evidence token. The model sees at most 32 question and 64 evidence tokens. For marked spans the window follows the first token match. Repeated mentions, hashed vocabulary collisions and long contexts remain failure modes.
5. **Joint optimization.** The shared representation receives entailment cross-entropy, binary support loss and a within-question ranking loss. The latter rewards supporting passages over plausible rivals. This jointly trains second-stage retrieval, recurrent reasoning and verification. SQLite search, native span proposals, graph execution and the parent multimodal model remain fixed. [QA integration](../model_core/meaning_qa.py) attaches each score to the source clause, keeps ambiguous or blocked decisions conservative and preserves structured graph decisions.
6. **Controlled reasoning loops.** Reset and carry modes share architecture and weights. The same test is run on natural inference, controlled problems and QA, with mixed results rather than a general recurrence gain.
7. **Unseen evaluation.** Both [frozen checksums](meaning_protocol.md) were selected before model changes. [Calibration](../train/meaning_settings.py) used 9,832 mismatched MultiNLI validation rows, 342 WebQuestions development questions and 319 MKQA development questions. It selected .33 for general evidence support and a conservative QA policy with threshold 1.0, margin 0, retention floor .25. The QA candidate score includes up to .08 for corroboration, so 1.0 is a score cutoff, not a probability. Development retained 41 exact answers while reducing attempts from 134 to 129. The weight SHA-256 was 0d49ee0b42bd8ddac693eb939addeb25f3e95afe0ec56ebec904b822b950471a.

## Development and transfer diagnostics

| Development set | Recurrent correct | Reset correct | Total |
|---|---:|---:|---:|
| QNLI | 4,277 | 4,291 | 5,463 |
| MultiNLI binary support | 7,413 | 7,390 | 9,832 |
| Same-paragraph span | 2,503 | 2,492 | 3,870 |
| Direction | 942 | 960 | 1,200 |
| Time | 1,194 | 1,197 | 1,200 |
| Cause | 1,138 | 1,149 | 1,200 |

These development counts use .5 before calibration. Recurrent ranking preferred the correct SQuAD span on 1,415 of 1,935 pairs. On [new sentence frames](../scripts/meaning_stress.py) the base model missed both-side classification on every date-range pair and ordered only 5/128 distracting-entity pairs correctly. It even scored “Lara helped Eli” as supporting “Eli helped Lara” in a live check. The strong original generated scores did not transfer reliably.

## Separate event experiments

The [second protocol](../scripts/event_challenge.py) used 160 paired cases per family with new verbs, names, date ranges and frames. The [event adapter](../model_core/event_bridge.py) numbers proper names in order of occurrence and replaces years with their relative positions across both texts. This supplies an explicit chronological ordering prior. It assumes capitalized single-token names and four-digit years. The [first event fine-tune](../train/event_bridge.py) used 14,000 positive/negative pairs for six epochs. After inspecting its failures, the varied follow-up restarted from the same original weights with 28,000 pairs for six epochs, including clause permutations, attribution phrases, distractor dates and different subjects. Both used the original .33 threshold. The original checkpoint and primary reports were left unchanged.

| Both sides classified correctly / 160 pairs | Original | Event | Varied follow-up |
|---|---:|---:|---:|
| Role reversal | 0 | 160 | 160 |
| Distractor | 0 | 160 | 160 |
| Interval | 0 | 160 | 160 |
| Interval endpoint | 1 | 160 | 160 |
| Event ordering | 0 | 0 | 160 |
| Causal direction | 154 | 0 | 160 |
| Precedence versus cause | 104 | 160 | 160 |
| Irrelevant date | 23 | 80 | 160 |

The last column is a post-hoc diagnostic on reused templates. Numbering actors and dates makes many superficially distinct cases equivalent. The 1,280 pairs are not independent natural-language tasks. On [eight hand-written probes](../scripts/meaning_examples.py), original and varied models ranked the better passage first on 5 and 7 pairs respectively. They classified both sides correctly on 0 and 4. The varied model still failed on a winner paraphrase, an “until” date range, an elliptical ordering statement and authorship versus editing. It is available only in explicit event mode.

## Reproduction

Use the existing PCA CUDA environment with the native and verified-discovery caches. New dataset downloads use pinned revisions and file hashes. Local artifacts stay under ignored train/runs/meaning. Keep the existing frozen.json associated with its original weights. Use a separate run directory for independent experiments, since GPU training need not be bitwise reproducible.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
& $py -m data_pipeline.meaning_holdout
& $py -m scripts.meaning_parent
& $py -m data_pipeline.meaning_pairs
& $py -m train.semantic_loop
& $py -m train.meaning_settings
& $py -m scripts.meaning_benchmark
& $py -m scripts.meaning_stress
& $py -m train.event_bridge
& $py -m scripts.event_challenge
& $py -m train.event_bridge --augmented
& $py -m scripts.event_challenge
& $py -m scripts.meaning_examples
& $py -m scripts.meaning_qa --question "What is the capital city of the country of the birthplace of the director of 3 Needles?"
& $py -m scripts.meaning_qa --events varied --claim "Eli helped Lara." --evidence "Lara helped Eli."
& $py -m pytest -q -p no:cacheprovider
```

The four-step question retained Washington, D.C. via the existing structured route. All 248 project tests passed with two existing deprecation warnings.
