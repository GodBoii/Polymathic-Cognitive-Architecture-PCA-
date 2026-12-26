# Why the continual checkpoint missed the answers

The ten-hour job was stopped after 53,919 updates. The parent for these
experiments is `train/runs/continual/latest.pt`, SHA-256
`6000dd671659a45158dc69202bf7a3e88e296b2686c9d99ef870e6ac499e1d50`.
The recovery experiments write separate weights in `train/runs/recovery`.
[Measurements](recovery_results.jsonl) are from one run. The same test sets
have been inspected repeatedly. Treat these as diagnostic comparisons and
reserve new questions for a prospective evaluation.

## Failure analysis

1. **Scoring.** All 207,418 prepared QA rows had non-padding IDs on both
   sides of the answer boundary. The causal reference-path score counts
   a hit only if every greedy token including EOS matches. An independent
   free run on all 340 English MKQA test questions supplied only the prompt.
   The old model scored zero even after lowercasing and stripping punctuation.
   This rules out strict punctuation scoring as the full explanation there.
   Reference aliases, alternate phrasing and partial credit remain unmeasured.
2. **Exposure and supervision.** On 288 sampled English training prompts the
   old model got the first answer piece right 48 times and the entire sequence
   right zero times. These prompts came from the training partition. Individual
   exposure was never logged. Training used random batches across 11 tasks.
   The first 2.5 hours emphasized continuation and the run stopped about
   22 minutes into the QA-heavy phase. The 155,918 MKQA training translations
   share a much smaller pool of underlying questions. Only 83 of 340 test
   answer strings appeared as English training answers. The analogous figure
   across all locales is 2,167 of 8,802. This measures answer overlap, not
   whether a fact appeared somewhere in pretraining.
3. **Token loss.** The median held-out multilingual answer contains ten
   pieces before EOS. Teacher forcing rewards predicting predictable pieces
   once the reference prefix is given. It cannot establish independent
   factual retrieval. The old loss pooled tokens, giving longer byte-split
   answers more weight. The experimental decoder normalizes per response,
   weights the first prediction and can copy prompt IDs. Several things
   changed together, so their individual effects are unresolved.
4. **Prompt bypass.** The original decoder can read the entire prompt through
   causal self-attention. It also receives 32 latent slots through a gate
   whose measured sigmoid was 0.180. Only the first cross-attention reads
   the encoded question. Later steps mix the slots with one another and
   use decaying updates anchored to that first read. There is no explicit
   evidence-selection objective in the old training loop.

### Where did the original gain come from?

Average answer loss in nats per token, lower is better. Each row uses 288
development examples. Anchor uses the prompt cross-attention before the
three latent updates. Shuffling exchanges memories within batches while
the decoder still sees its own prompt.

| Split | Seed | Anchor | Three updates | Shuffled | Gate forced to one |
|---|---:|---:|---:|---:|---:|
| Reading | 3.862 | 3.808 | 3.794 | 3.806 | 5.084 |
| English QA | 3.406 | 3.378 | 3.378 | 3.379 | 4.171 |
| Multilingual QA | 2.699 | 2.675 | 2.665 | 2.676 | 3.410 |

For English, swapping questions cost about 0.0011 nats per token. The
anchor was slightly better than all three updates. Some benefit appears
to come from a generic decoder conditioning signal. Removing the learned
gate at inference shifted the input distribution and made loss worse.
A trained connector from the frozen PCA slots into the new decoder also
reduced English held-out exact matches from seven to six. It remains an
experiment. None of these results proves a causal explanation for every
failure or that additional passes constitute general reasoning.

## What changed and what worked

* **Passage reading.** A new recurrent reader predicts start and end words
  conditioned on a question. It can stop after two to four passes when
  both distributions stabilize. Training uses 30,900 alignable short spans,
  replaying verified errors. All 1,413 test prompts remain in the denominator.
  Development selection used 1,903 separate questions. The supervised
  reader scored 487 exact matches. Two epochs of policy updates with span
  overlap, an exact reward, greedy baseline and supervised loss raised that
  to **510/1,413 (36.1%)**. There was no matched extra-supervision control.
  One through four fixed reads scored 505, 509, 511 and 509. Adaptive depth
  averaged 2.92 passes. The evidence is strongest for extraction itself.
  It can still select an unrelated span when the answer is absent.
* **No passage.** The answer-only decoder uses recurrent prompt reads and
  a copy path. The original main network stays frozen. English greedy
  matches rose from zero to 7/340. With four fixed reads, multilingual
  exact matches were 37/8,802, compared with 12 after one read and 30
  with a shuffled prompt. This last control permutes whole questions,
  unlike the memory-only swap above. English is included in the multilingual
  set and was oversampled in training. Development selection used English.
  The model remains unreliable and generation requires explicit opt-in.
* **Persistent memory.** The local index has 158,444 source-tagged training
  facts before the model context filter and 17,066 training passages.
  The English vector index contains 6,094 questions. Dropping the final
  word from 256 stored questions recovered 197 originals at rank one with
  embeddings and 252 with lexical weighting. This tests near duplicates.
  Related records remain suggestions. They are excluded from model scores.
* **Forgetting.** New parameters live outside the frozen parent. No shared
  optimizer writes to its recognition, generation or 3D parameters. This
  protects the old path. It does not repair earlier regressions or show
  that future joint updates will preserve knowledge.
* **3D planning.** A CPU actor-critic steers a falling cube around a column
  and onto a support. Grid gravity, collision and contact are deterministic.
  On 1,000 withheld layouts random actions succeeded 55 times, the untrained
  actor 45 and the trained actor 998. One-step critic search gave 970.
  Verifying five simulated continuations gave 1,000. An untrained critic
  with the shaped distance reward also reached 1,000. This easy environment
  demonstrates policy learning but offers no evidence that learned search
  beats a geometric heuristic. It does not model continuous rigid bodies.
* **Media.** Separate residual heads trained for 300 updates each. Held-out
  direct image MAE went from 0.43569 to 0.43399 over 154 scenes. Video MAE
  worsened from 0.05824 to 0.06253 across ten clips. Speech spectrum MSE
  barely moved on 500 examples and regressed on development. Only the image
  correction is active in recovery predictions. The video candidate passed
  development selection and was withheld after test inspection. Re-evaluate
  on fresh clips before promotion. No perceptual improvement is established.

## Run locally

Use the prepared datasets from [continual training](continual.md).
The scripts below run bounded experiments. Training commands replace their
own derived files. Rebuild dependent indexes and heads after retraining.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m scripts.workspace_audit
& $py -m data_pipeline.evidence
& $py -m train.reader
& $py -m train.span_policy
& $py -m train.recall
& $py -m scripts.semantic_memory
& $py -m train.bridge
& $py -m scripts.answer_check
& $py -m train.landing
& $py -m train.media_residual
& $py -m unittest discover -s tests
```

Inference uses the local weights. The first command reads a supplied passage.
The second requests a stored translation. The third bypasses retrieval.
The final command retains legacy files alongside direct predictions.

```powershell
& $py -m scripts.ask "Where was Marie Curie born?" --context "Marie Curie was born in Warsaw in 1867."
& $py -m scripts.ask "How long did it take the twin towers to be built?" --language es
& $py -m scripts.ask "what was the first ever state in america" --model-only
& $py -m scripts.adaptive_predict "run" --recovery --out train/runs/recovery/sample-run
```
