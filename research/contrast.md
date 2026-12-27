# Candidate context and competing entities

The question and rendering commands prefer `train/runs/contrast/selected.pt`.
Its SHA-256 is `fa9cda129b8587c5bb9c2d413bfeb9bdf53880e5cb9ba0d45e219ee3f7add15c`.
It retains the [joint checkpoint](joint.md) and adds a trained passage scorer.
The original checkpoint stays separate. [Raw results](contrast_results.jsonl)
include the learned scorer alone and the final guards.

## Changes

The reader often proposed plausible entities from the wrong sentence.
The new network compares the question against each candidate's sentence,
neighboring words, word frequencies, boundary shapes and expected answer
type. Its scores adjust the final workspace ranking. It does not change
the proposal generator, original verification scores or media weights.

We cached 32 predictions per question for 16,000 additional SQuAD 1.1
training questions from training-partition articles. We excluded questions
in the prepared reading splits and limited passages to 320 tokens. The
parent could have seen article text during continuation training. Of these
questions, 13,393 had at least one exact candidate and trained the new
network. Ten epochs of marginal answer loss ran on frozen features.
Epoch seven with unit residual weight won on development ranking.
The parent is unchanged and the original acceptance thresholds remain fixed.

A controlled check showed that the learned scorer sometimes chose a span
such as “Denver. Ben” across two sentences. The final inference path masks
likely sentence crossings and explicit subject/predicate failures before
selection. If no candidate survives, the answer is withheld. The pattern
is English-specific, can misclassify abbreviations and was developed after
inspecting this challenge. Its effect is separate from the learned gain.

## Paired measurements

| Questions | Joint exact / emitted | Final exact / emitted |
|---|---:|---:|
| Internal 1,413 | 513 / 1,268 | 521 / 1,240 |
| Internal strict | 259 / 370 | 261 / 368 |
| Earlier external 2,048 | 899 / 1,833 | 896 / 1,774 |
| Earlier external strict | 380 / 453 | 376 / 448 |
| Fresh external 1,024 | 418 / 903 | 432 / 868 |
| Controlled name swaps, 256 | 219 / 223 | 255 / 255 |

The new sample excludes exact questions and paragraphs in the two earlier
external samples. It comes from the same SQuAD development file and may
share article topics. Its results were unchanged after the sentence guard.
Across all 3,072 external examples, exact answers increased from 1,317 to
1,328 and wrong responses decreased from 1,419 to 1,314. Small differences
are from one run. The 2,048-question subset regressed by three answers.
The improvement in precision and lower wrong-answer count motivated the
CLI default. Use the joint bundle explicitly to reproduce prior behavior.

Before rule filtering, the new learned scorer corrected 37 internal
winners and displaced 22. Across 2,538 internal question pairs sharing
a passage with disjoint references, both answers were correct in 422
pairs versus 397. On 1,002 external pairs the count fell from 215 to 209.
Pairs share examples and are not independent.

The name-swap test has 64 groups, each with two questions and two assignments
of cities. All four answers matched in 30 groups for the original baseline,
40 for the learned scorer and 63 after filtering. This narrow synthetic task
does not establish general entity reasoning. On 1,406 mismatches, the new
system accepted 40 versus 42. On 340 English questions without supplied
passages, it again returned five answers with zero exact matches.

## Reproduction

Use the prepared joint run, original article data, environment and CUDA.
The first two commands regenerate local caches and weights.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m scripts.candidate_bank
& $py -m train.contrast
& $py -m scripts.contrast_report
& $py -m scripts.contrast_pairs
& $py -m scripts.contrast_eval
& $py -m scripts.index_check --bundle train/runs/contrast/selected.pt
& $py -m scripts.ask "Where was Ava born?" --context "Ava was born in Denver. Ben was born in Boston."
& $py -m unittest discover -s tests
```

Use `Session(preferred_bundle())` in Python. The parameterless session
retains historical behavior for earlier experiments. Keep local bundles
and prediction caches private because they contain source data.
