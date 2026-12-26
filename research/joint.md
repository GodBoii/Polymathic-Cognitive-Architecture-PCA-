# Joint answer training and error analysis

The joint CLI checkpoint is `train/runs/joint/selected.pt` (SHA-256
`cb60d4a9c1e0206aa6ac8386fb6febec785ed6c8af20ef85c80ac636c20a4744`).
The previous [integrated checkpoint](integrated.md) stays available for
paired comparisons. [Raw measurements](joint_results.jsonl) cover a
single training seed. The original splits have been inspected repeatedly.

## Why the correct span lost

On the 1,413-question article test split the previous reader proposed
the right string in 920 top-eight lists. It ranked 509 first before
deliberation. Reordering fixed 51 choices and displaced 34 correct ones.
That left 526 correct winners and 394 avoidable misses.

* Of the 394 misses, 249 shared exactly one endpoint with a correct span,
  15 overlapped without sharing an endpoint and 130 were disjoint.
  The first two groups often represent an incomplete or overextended phrase.
  The answer was second in 204 cases. This rank count overlaps the other groups.
* The original decoder added two independent endpoint logits. It had no
  explicit term for whether a start and end fit together. Evaluating
  32 candidates instead of eight on the same weights raised availability
  to 1,114. Nearly two hundred answers were being lost in pruning alone.
* Original training cached frozen inputs. The ranking loss was zero if
  no candidate matched and only one positive occurrence received credit.
  The checker could veto a winner but never promote a different span.
  It preferred a correct alternative in only 48 of the 394 misses.
* In a random sample of 1,903 training examples the original ranker fixed
  143 and displaced 39. On development examples it fixed 47 and displaced
  47. The difference is consistent with overfitting. It does not isolate
  which features caused it.

## What changed

The full answer pathway now receives gradients from one objective. The
PCA question encoder, recurrent recall state, reader, paired boundary scorer
and recurrent verifier all recorded nonzero gradients. The original media
decoders, landing policy and unused language-generation weights receive
no QA gradients. Exact copying, retrieval, graph traversal and hard top-k
selection remain discrete. A dense loss before pruning trains every aligned
gold span up to 32 tokens, including answers outside the shortlist.
The loss marginalizes over repeated occurrences. The span scorer learns
endpoint interaction, context and length. Verification now affects ordering.

AdamW ran three epochs with 48 reading questions per batch and up to
12 unrelated passages. Epoch two won the development selection with
643 accepted exact responses before final calibration. The first settings
ranked 536 correctly on the original test but accepted only 485 of those.
On the first external sample they returned 387 exact versus 399 for the
parent. We separated rank fusion from acceptance and selected weights
on the internal development set. The external first sample was already
visible at that point. The second sample was evaluated only after selection.

The selected fusion mixes workspace rank and span score at .35 and .65
and adds .5 times the log probability from the checker. Normal mode
multiplies relation support by the candidate score raised to .1 and
requires .798. Strict mode uses the straight product and requires .70.
These are operating points, not factual probabilities. Retrieved passages
always use strict support because keyword overlap alone gave false matches.

## Results

| Article test, 1,413 questions | Parent | Joint |
|---|---:|---:|
| Correct in first eight proposals | 920 | 1,032 |
| Correct in first 32 | 1,114 | 1,244 |
| Correct first proposal | 509 | 527 |
| Correct after reordering | 526 | 535 |
| Exact after acceptance and guards | 485 | 513 |
| Normal answers emitted | 1,168 | 1,268 |
| Strict exact / emitted | 228 / 325 | 259 / 370 |
| Normal false accepts on 1,406 mismatches | 44 | 42 |
| Strict false accepts on 1,406 mismatches | 8 | 6 |

The new ranker recovered 24 and displaced 16 first choices. Of 709
available misses in its larger candidate set, 384 were disjoint and
286 shared an endpoint. Broader search exposed more plausible distractors.
The next bottleneck is distinguishing entities and events within a passage.
The bigger shortlist is not equivalent to reliable selection.

### Separate reading data

Two disjoint samples of 1,024 questions from the [SQuAD 1.1 development
file](https://rajpurkar.github.io/SQuAD-explorer/) exclude exact questions
and passages from the training file. They can share article topics with
each other. We filtered for supported lengths and counted literal matches
against any provided answer. This is a local diagnostic, not an official
benchmark score.

| Sample | Parent exact / emitted | Joint exact / emitted | Gained | Lost |
|---|---:|---:|---:|---:|
| First | 399 / 807 | 434 / 911 | 56 | 21 |
| Second | 409 / 823 | 465 / 922 | 75 | 19 |

Across both samples exact answers increased from 808 to 899. Incorrect
responses also increased from 822 to 934. Precision among responses
decreased from 49.6% to 49.0%. Use strict mode where abstention is preferable.

### Knowledge, ordering and grounded outputs

The bundle includes separate attributed fields from [mledoze Countries](https://github.com/mledoze/countries)
under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and
[Bowserinator Periodic Table JSON](https://github.com/Bowserinator/Periodic-Table-JSON)
under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
The local adaptation retains selected attributes for 250 places and 118
elements. It supports explicit lookups, comparisons, reverse-capital queries
and proton-count arithmetic. Entries are source snapshots. Keep weights
and datasets local. On 340 English MKQA queries without passages, the
joint system matched zero. Strict retrieval reduced emissions from 17 to
five. The parent matched one. This remains a major limitation.

The symbolic order solver answered 400 connected generated comparisons
and rejected 400 cycles and 400 disconnected pairs. These were templates,
not evidence of learned general reasoning. The new matcher compares media
states against text embeddings from the updated recall encoder. The semantic
index was also re-embedded. Speech classification retained 447/500, video
8/10, primitive construction 200/200 and simulated landing 1,000/1,000.
Video frame error rose from .05824 to .05838 and spectrum error from
.06945 to .06951. On the small generated-label check both recognizers
agreed with the prompt for ten of ten digits but just one of ten actions.
Shared-model recognition is not an independent perceptual assessment.
A run prompt generated motion recognized as sideways. The CLI now reports
such disagreements for supported labels.

## Local commands

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m scripts.ask "Where was Mira born?" --context "Mira was born in Lima in 1902." --strict
& $py -m scripts.ask "Which element has 2 more protons than oxygen?"
& $py -m scripts.integrated --render run --out train/runs/joint/demo
& $py -m scripts.span_audit --joint
& $py -m scripts.independent_qa
& $py -m scripts.joint_report
& $py -m scripts.joint_check
& $py -m scripts.relation_check
& $py -m unittest discover -s tests
```

Rebuild with the integrated model and prior training datasets present.
The following CUDA commands replace derived joint artifacts. The first
bundle has default fusion. The final command saves the selected settings.

```powershell
& $py -m train.joint
& $py -m scripts.pack_joint
& $py -m train.select_policy
```

The CLI looks for the selected file and falls back to the original
integrated file if absent. For programmatic use pass the path explicitly
to `Session` or call `Session(preferred_bundle())`. The parameterless
constructor still loads the historical model to preserve older evaluations.
