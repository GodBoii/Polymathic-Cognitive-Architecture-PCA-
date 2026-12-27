# Linking evidence and declining unsupported answers

The [relations experiment](competing_roles.md) often found the right topic
and selected the wrong participant. This cycle tests two separate problems.
Can the system follow a mention into another document? Can it tell when
none of the proposed spans answer the question?

## What changed

The opt-in linked.pt bundle adds learned article alignment, a question-level
no-evidence outcome, and a planning correction to relations.pt. Its original
reader, date network, recognition and media parameters remain byte-for-byte
equal as tensors. The CLI defaults are unchanged.

Two local SQLite indexes contain 7,632,358 redirect rows and 4,935,251 short
abstracts from the [DBpedia English 2016-10 release](https://downloads.dbpedia.org/2016-10/core-i18n/en/).
The [builder](../data_pipeline/identity.py) pins both hashes. These historical
records overlap the earlier Wikipedia sources. A DBpedia resource URL identifies
the subject and can display newer information. Nothing is fetched at inference.
The linked mode declines explicit requests for current information using a
small phrase filter. Implicit time dependence remains a risk.

The [acquisition pass](../model_core/acquisition.py) tries long question phrases
before shorter mentions. It can follow an unambiguous redirect when the original
name lacks an exact article. It compares retrieved text with competing openings,
then reads at most four additional abstracts. The two original indexes exposed
an exact candidate for 47 of 340 English questions. The archive exposed one for
24, including nine new ones, bringing the union to 56. This is a diagnostic
for span selection, not the limit for other inference paths.

## Identity, ambiguity and provenance

The [linker](../train/entity_link.py) saw 13,277 Simple English and English
article pairs including 1,058 exact-title positives. It compares content
words, near-start words, bigrams, proper names and years after excluding
the shared base title. Splitting by base name keeps the competing senses
together. An exact title is a weak label. Editions can differ in naming.

Of 1,144 held-out groups, 238 contained the exact title. At a minimum score
of .8 and margin of .2 the linker picked 41, matching 32. Removing exact
titles left nine selections across all groups. Recall remains low. Broader
candidate generation can still expose competing records to the reader when
no identity wins.

[Birth queries](../model_core/linked_dates.py) also support named redirects
and a credit followed by a biography. The work must resolve to one person.
The second record must identify that person by title. A conflicting same-title
date blocks the answer even if the learned alignment was weak. The evidence
includes the credit or redirect and source text containing the returned span.

The [alias check](../scripts/link_check.py) takes the first 250 distinct
eligible targets in redirect order, filtered to held base names and existing
Simple English calendar records. The old exact-title date helper attempted
zero alias prompts. Before checking weakly aligned contradictions the new
route answered 200 and matched 196. Inspection showed different dates across
editions and a possible namesake. After the fix six conflicts were declined
and 194 of 194 emissions matched the Simple English years. The modified
names with a nonexistent suffix produced zero answers. This is a consistency
test on reused cases. The reference collection also participates in conflict
checking, and the typed and redirect sources share a release. It does not
measure independent factual accuracy.

## Open-domain tradeoff

The reader groups normalized spans, counts each source URL once, and learns
a score against a zero-logit null option. Of 1,562 training questions with
eligible proposals, 358 included the normalized reference. The loss includes
an additional version of each positive group with the reference candidates
masked out. Development F0.2 selected .21. The scores are relative to the
candidate set and should not be interpreted as calibrated probabilities.

| Evaluation | Exact | Emitted | Nonmatches |
|---|---:|---:|---:|
| Previous complete relations pipeline | 13 | 100 | 87 |
| New reader alone without removal loss | 14 | 57 | 43 |
| New reader alone with removal loss | 13 | 51 | 38 |
| Complete linked pipeline | 9 | 48 | 39 |

All rows use 340 reused English MKQA questions. Structured results and
ambiguity checks can preempt a correct reader answer. Relative to the prior
pipeline, exact matches per emission rose from 13% to 18.75%, while total
exact matches fell by four. This is unsuitable as a general default.
References can include lists, spelling variants or several dates. A nonmatch
is not necessarily a false statement.

The removal ablation recalibrates each run on development. After removing
the reference candidates at evaluation, 18 of 59 test groups still elicited
a guess versus 21 without removal training. Development gave 9/63 versus
11/63. The ablation operates on frozen features after span grouping, not
on documents removed from the search index. A stronger follow-up should
remove source records before retrieval and score aliases separately on
fresh questions.

## Planning, media and retention

Streak length and task-conditioned event corrections increased correct
next-action predictions from 2,551 to 2,558 of 5,165. Recovery rose from
156 to 157 of 315 and switches from 710 to 716 of 2,604. First actions
fell from 158 to 157 of 325. Shuffling the task produced 2,464 total and
710 switches, so the policy still depends strongly on event history.

A separate 160-step motion experiment matched coarse temporal change and
frozen video features. Mean generated motion rose from .00654 to .01409
versus .02865 on real clips. Frame MAE increased from .06404 to .06427
and the independent motion probe dropped from 2/10 to 1/10. The probe
itself scored only 3/10 on real data. Both checkpoints got 10/10 internal
matches. The final bundle restores the parent's video tensors and preserves
motion.pt separately. Rechecks gave 447/500 spoken digits, 8/10 real action
clips, 200/200 layouts, 1,000/1,000 verified landings, 13,996/13,996 stored
years and 6,882/6,882 comparisons of unequal known birth years.

## Local reproduction

Start with the private relations checkpoint, both prior span caches and
prepared datasets from the previous experiment. Use CUDA for training.
The scripts write derived artifacts to ignored run directories.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m data_pipeline.identity aliases
& $py -m data_pipeline.identity abstracts
& $py -m train.entity_link
& $py -m scripts.archive_spans
& $py -m train.abstention
& $py -m train.abstention --ablate
& $py -m train.link_retention
& $py -m train.linked
& $py -m scripts.link_check
& $py -m scripts.video_transfer
& $py -m scripts.autonomous_check --bundle train/runs/private/linked.pt
& $py -m scripts.ask "When was the director of Inception born?" --library --bundle train/runs/private/linked.pt
& $py -m pytest -q
```
