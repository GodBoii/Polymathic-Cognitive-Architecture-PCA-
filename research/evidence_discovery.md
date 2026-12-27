# Independent evidence and reasoning

This follow-up to [joint training](multitask.md) keeps the prior private bundle
and CLI defaults intact. The local discovery.pt uses new task corrections,
ordinal comparison, source acquisition and a specialized video decoder.
The separate wide.pt enables a much less reliable reader experiment.
Neither is a release candidate.

## Where independent QA loses answers

The [retrieval audit](library.md) found a reference substring in only 77 of
340 top-six result sets. That is an approximate diagnostic on the old search.
Short numbers can match by accident, aliases can fail, and stored references
sometimes contain several values. Exact match below uses the full reference
string for comparability. A mismatch alone does not prove factual error.

A frozen reader on the same cached documents proposed an exact span somewhere
for 41 questions with five hypotheses per passage. Only 40 had an eligible
exact span after answer type and question overlap checks. Even perfect
selection over those eligible spans would reach at most 11.8% on this run.
The old 16-question oracle was from the earlier single-span audit.

The verifier combines 24 retrieval features with 16 signals for clause
overlap, proximity, answer shape and confidence. Training used 34,198 spans
from 1,600 questions. Only 220 training questions had any exact proposal.
A positive weight of 30 changes the scale of the logits. Sigmoid outputs
are ranking scores, not calibrated probabilities. Development F0.5 selected
.28 on 319 questions with 14 exact out of 148 emissions. Very confident
mistakes included confusing performer with writer and selecting a different
event involving the right team. Development scores above .95 had zero
exact hits in six attempts. Two-source agreement alone gave 3/46.
The model sees overlap and span features without an explicit representation
of which participant did what, or when. Adding candidates exposes more
plausible distractors to this same weakness.

| End-to-end, 340 questions | Exact | Emitted | Exact per emission |
|---|---:|---:|---:|
| Prior and discovery, separately | 1 | 6 | 16.7% |
| Wide | 10 | 156 | 6.4% |

Keep wide for diagnosis. It adds nine exact matches at a cost of 141 extra
nonmatching answers. A useful next training set would pair the same entities
with competing predicates and dates, mark unanswerable cases explicitly,
and provide separate acceptable aliases. A new untouched evaluation split
is needed since these reports have guided development.

## Acquisition and reasoning

The old extractor required a short list of literal verbs. For example, it
missed a place description with a noun between the copula and preposition.
The new learner counts title-matched lead phrases whose destination has
an article with geographic vocabulary. It retains phrases with at least 20
positives and at least 80% weak support, using a deterministic subject split.
The candidate grammar and destination vocabulary are hand supplied.
The ten learned phrases selected 242 of 667 held-out rows from 3,453 total.
213 selected destinations passed the geographic check, versus 532 of 667
overall. This measures agreement with a heuristic, not human accuracy.
Destination titles can recur across the split.

When a location edge is missing, a non-strict library session queries the
local index by title and checks a unique destination lead before caching
the edge in memory. There is no external search or permanent write.
Location alternatives enumerate paths of up to three edges and abstain on
cycles, conflicts, missing proof or multiple supported choices. The graph
completed 14 of 405 birth-to-location paths versus seven initially.
For example, the article for Marco Polo provides Venice and a second article
provides Italy. These describe places using the snapshot's geography.
The graph cannot establish historical borders or disambiguate every name.

The parent memorized 13,996 year fields yet ordered only 4,414 of 6,882
unequal adjacent birth-year pairs. Its comparator worked on entity embeddings
without using the year predictions. The new comparator integrates the two
predicted categorical year distributions over earlier and later outcomes,
excluding ties. It got all 6,882 on those same known records. The existing
full-date timeline API still verifies dates against articles. This diagnostic
does not measure unseen entity recall or improve the already verified arithmetic.

## Planning, video and retention

A direct task correction weighted equally per trajectory dropped next-event
hits from 2,532 to 2,355. A stronger penalty gave 2,479 and an event-weighted
variant gave 2,494. The final model freezes the recurrent cell and learns a
regularized additive correction from the task, two most recent events,
running frequencies and elapsed steps. Task inputs remain sparse indicators
without word order. The improvement is small and could reflect sampling noise.

| Held-out decisions | Parent | Discovery | Discovery with shuffled tasks |
|---|---:|---:|---:|
| All 5,165 | 2,532 | 2,545 | 2,442 |
| First 325 | 157 | 158 | 134 |
| Recovery 315 | 147 | 152 | 145 |
| Switch 2,604 | 696 | 693 | 674 |

Video training used 400 updates of real training windows, pixel and
temporal losses and frozen encoder feature matching. Only the video queries
and output head changed among existing tensors. Internal generated label
matches rose from 2/10 to 9/10, while frame MAE worsened from .06063 to
.06450. Mean absolute motion rose from .00580 to .00689 versus .02865
in real clips. Two lower feature-weight trials scored 3/10 and 2/10
with .06163 and .06358 MAE. They also changed learning rate and duration.
An independent ridge probe on pooled frame differences got 1/10 before,
2/10 after and only 3/10 on real held-out clips. Internal agreement is
partly coupled to the training objective. Perceptual improvement is unproven.

Retained scores were 447/500 spoken digits, 8/10 action clips, 200/200
layouts, 1,000/1,000 verified landings and 10/10 internal generated speech
labels. Parameter isolation prevents updates to existing reader weights.
The broad verifier still changes library decisions through inference logic.

## Reproduce locally

Use the [prepared private and public artifacts](multitask.md) and CUDA.
Training replaces only its derived output files. No private examples or
weights are included in Git. The two intermediate low-weight trials are
exploratory runs. The commands below rebuild the selected configuration.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m data_pipeline.place_memory
& $py -m train.specialize
& $py -m train.hypotheses
& $py -m train.discovery
& $py -m scripts.check_discovery
& $py -m scripts.video_transfer
& $py -m scripts.autonomous_check --bundle train/runs/private/discovery.pt
& $py -m scripts.autonomous_check --bundle train/runs/private/wide.pt
& $py -m scripts.ask "Where is the birthplace of Marco Polo located?" --library --bundle train/runs/private/discovery.pt
& $py -m pytest -q
```
