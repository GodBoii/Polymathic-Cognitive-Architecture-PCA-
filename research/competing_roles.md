# Competing facts and independent QA

The [previous experiment](evidence_discovery.md) retrieved plausible answers
without reliably determining who did what. The new opt-in relations.pt bundle
adds three trained linear models alongside the frozen reader, a planning
correction and updated video outputs. It uses external local indexes.
A correct answer from these indexes does not show recall from weights alone.

## Data expansion

* The first three [English Wikipedia 20231101 shards](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en)
  contributed up to three opening passages each. The index contains 1,151,938
  passages from 468,733 titles. The original 517,299 Simple English passages
  remain separate. Topics overlap and the shard order is not a random sample.
* [DBpedia's 2016-10 mapping-based objects](https://downloads.dbpedia.org/2016-10/core-i18n/en/)
  supplied 6,030,861 indexed statements after filtering predicates. This
  historical snapshot can disagree with later articles. A resource URL
  identifies the subject and may show newer information. Source hashes
  are in the two builders. Neither receives benchmark labels.

For 340 English questions the original top-five spans per passage contained
an exact answer for 41 questions. The additional English search had 17,
with only six new hits. The union reached 47, of which 46 had a span
passing the reader's basic checks. Broader coverage alone adds little when
the right information is absent, buried beyond the opening paragraphs or
missed by span selection. Some references contain lists or alternate names.
Exact mismatch is not itself a factual judgment.

## Training and counterexamples

The first role trial selected producers for some performer questions.
The original source distinguishes artist and musicalArtist, and a person
can have several credits. The final question model merges synonymous roles,
drops ambiguous positive labels, masks the title, and trains against other
roles on the same subject. Its weak training set has 283 positive alignments
and 25,256 low-weight unknowns plus explicit seed patterns. Unknowns include
missing facts. A vocabulary guard excludes unrecognized residual words.

The article model masks a named span and learns from nearby words aligned
to the same title and a single role. A deterministic title split held out
38,497 spans with 8,007 weak positives. At .8 it accepted 1,779 and agreed
on 1,639. On 6,314 labeled examples with other roles present it ranked
the labeled one higher 5,854 times. The remaining names can include
genuine credits absent from the structured snapshot. Shared people,
recurring phrases and overlapping source material limit generalization.

A separate switch probe used 321 held article titles with distinct unique
director and composer credits. With fixed question templates and access to
the same structured index used for scoring, 315 titles yielded both expected
answers, 636/642 individual questions matched and six were unanswered.
The opening-sentence extractor alone emitted 37 and matched 29. This large
gap shows how much the system depends on structured evidence.

## Ranking and integrated inference

The ranker saw 70,111 spans from 1,600 training questions, including 631
eligible exact spans. It combines binary supervision with an extra loss
against the highest-scoring wrong answer for each positive. The same
development-only threshold procedure was used with and without that term.

| Method | Development exact / emitted | Test exact / emitted |
|---|---:|---:|
| Two indexes, binary only | 13/89 | 13/106 |
| Two indexes, binary plus competing span | 11/73 | 15/105 |
| Full relations bundle | unmeasured | 13/100 |
| Prior wide bundle | 14/148 | 10/156 |
| Prior conservative bundle | unmeasured | 1/6 |

The difference between ranking objectives reverses across splits. These
are reused diagnostics, not evidence of a robust improvement. The full run
returned six DBpedia answers and 94 reader answers. It rejected 15 ambiguous
structured cases and 225 other questions. Explicit role lookup trades away
some correct reader guesses. With only 13% exact per emission this remains
experimental. CLI defaults and previous checkpoints are unchanged.

A missing credit can trigger a local exact-title lead check. Conflicting
credits cause abstention. A two-hop birthplace or death-place query must
resolve a unique intermediate person and an exact second subject identity.
The system followed Citizen Kane through Orson Welles to Kenosha, Wisconsin.
It declined conflicting birthplace values for the director of Inception.
Different geographic levels may be compatible even though this simple
policy treats them as ambiguous. No web requests occur at inference.

## Other capabilities

The new task correction learns separate prompt contributions at start,
after failure and otherwise, plus observed action pairs. Overall next-event
hits rose from 2,545 to 2,551 of 5,165, recovery from 152 to 156 of 315,
and switches from 693 to 710 of 2,604. Shuffled prompts scored 2,462,
153 and 707 respectively. Much of the switch performance can come from
history. The read-only execution policy did not change.

120 video updates penalized mean background error while retaining feature
matching. Frame MAE fell from .06450 to .06404, still above .06063 before
specialization. Internal generation agreement rose from 9 to 10 of 10.
Independent motion recognition stayed at 2/10 with only 3/10 on real clips.
Motion magnitude fell from .00689 to .00654 against .02865 on real clips.
There is no demonstrated perceptual improvement. Retention checks gave
447/500 spoken digits, 8/10 action clips, 200/200 layouts and 1,000/1,000
verified landings. The trainer checks every pre-existing tensor outside
the video head and position queries for exact equality before saving.

## Reproduction

Start with the prepared [discovery artifacts](evidence_discovery.md), the
private training split, CUDA and the repository environment. The commands
replace derived artifacts only. The ablation does not save weights.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m data_pipeline.typed_facts
& $py -m data_pipeline.english_library
& $py -m scripts.english_spans --include-simple
& $py -m train.predicate
& $py -m train.clause_roles
& $py -m train.competition
& $py -m train.competition --ablate
& $py -m train.relations
& $py -m scripts.role_check
& $py -m scripts.video_transfer
& $py -m scripts.autonomous_check --bundle train/runs/private/relations.pt
& $py -m scripts.ask "Where was the director of Citizen Kane born?" --library --bundle train/runs/private/relations.pt
& $py -m pytest -q
```
