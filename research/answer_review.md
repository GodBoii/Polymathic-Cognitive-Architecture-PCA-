# Diagnosing and revising answers

The opt-in review.pt extends [linked.pt](linked_evidence.md). Reviewed
responses include the earlier answer, diagnosis, action, change flag and
final evidence pointer. A new answer is a hypothesis until checked against
a reference. A changed answer is not automatically a successful correction.
This is one inference-time review pass. It does not permanently store guesses.

## What the system checks

| Evidence state | Response |
|---|---|
| Missing requested fact | Search the body index when using the library, or decline if a supplied passage lacks the relationship |
| Ambiguous identity or multiple credits | Preserve alternatives, seek an explicit title or film year, otherwise decline |
| Contradictory evidence | Block incompatible dates for the same identity or an affirmative and negative statement about one credit |
| Incorrect reasoning | Recheck the requested role, compare explicit years or reconsider a competing span |
| Supported | Retain a supported answer or select its exact evidence span |

The [diagnostic network](../train/diagnosis.py) uses counts of distinct
subjects, sources, values, other roles and support for a draft. It learned
from 136,714 interventions involving real titles and biography fields with
synthetic changes. All 35,649 held cases matched the intervention labels.
The labels largely follow the input counts. This tests the representation
on familiar patterns and does not establish general error recognition.
The initial classifier was brittle when unrelated records were added.
Retraining varied distractors, source repetition and unmentioned drafts.

The [explicit verifier](../model_core/claim_review.py) parses narrow
affirmative statements and negations. It checks evidence scope before
accepting a classifier recommendation. Arithmetic comparison of years
uses a deterministic operation. Exact passages never trigger external
search. Recognized joint credits may be declined. Other prose can bypass
the verifier. Same-name dates without a confident link are ambiguous.
Conflicting dates on a linked person block the answer.

The [second search](../model_core/recheck.py) indexes the bodies of
4,935,251 existing DBpedia abstracts, checks the archive digest and adds up
to five previously unseen documents per reader query. This is offline
search over a historical snapshot. It runs on the general library path
after the structured lookups. The [revision head](../train/revision.py)
uses first-pass probabilities, agreement and new document support. It saw
1,577 groups, including 418 with a normalized reference candidate. The
threshold .32 was selected on development with a nonmatch costing one
quarter of the reward for an exact answer. A replacement needs direct
new span support. Open retrieval diagnoses are heuristic descriptions
of the ranking decision. A close race does not prove real-world ambiguity.
Other inference paths, including strict mode, can return no diagnosis.

## Paired results

On the same 340 English MKQA questions, the union of original and additional
reader spans contained an exact candidate for 71 questions, up from 56.
The new search alone supplied an exact candidate on 41. The comparison
below runs both full checkpoints, including structured overrides.

| Metric | Linked | Review |
|---|---:|---:|
| Attempts | 48 | 41 |
| Exact matches | 9 | 9 |
| Nonmatches | 39 | 32 |
| Exact per attempt | 18.75% | 21.95% |

One nonmatch became exact and two abstentions became exact. Two previously
exact answers were withheld and one was replaced with a nonmatch.
Fifteen prior nonmatches were withdrawn but eight new nonmatches appeared.
Exact coverage is unchanged. The reporting split has been reused. Alternate
spellings and lists can cause a mismatch even for a plausible answer.

The [source removal control](../scripts/evidence_removal.py) found 99
questions with the reference substring somewhere in the combined passage
set. It excluded every matching URL from both caches and recomputed features.
The reader attempted 13 before review and eight afterwards, withdrawing
eight and adding three. It tests cached retrieval without a new search
after deletion. Aliases and coincidences make this an imperfect measure
of unsupported answers.

## Controlled passage tests

The first 100 titles exposed a parser regression on parenthetical names.
After the fix the first group improved from 91 to 99 correct director
credits. A joint credit was declined. On a second group of 100 held titles
the initial reader got 91 and the reviewer got 100. Across both groups
the reviewer declined all 200 missing credits, 200 ambiguous remakes and
200 contradictory birth years with their expected diagnoses. These are
constructed sentences using the verifier's grammar. The date-order probe
uses two names, swapped premises and 20 pairs of years. It improved from
37 to 80 of 80. These results do not predict performance on arbitrary prose.

## Planning, video and isolation

Failure-weighted planner updates improved switches from 716 to 722 of
2,604. First steps fell from 157 to 153, recovery stayed at 157/315 and
overall hits fell from 2,558 to 2,557 of 5,165. The trial remains separate.
The review bundle keeps the linked planner.

160 video updates matched signed changes at two spatial scales. Frame MAE
fell from .06404 to .06333. Mean motion fell from .00654 to .00596 versus
.02865 in real clips. The independent probe remained 2/10 with 3/10 on real
clips. Internal agreement stayed 10/10. The bundle uses the new video
queries and output head for lower frame error, with no claim of improved
perceptual quality. Existing shared reader, planner and recognition weights
come from linked.pt. Checks retained 447/500 spoken digits, 8/10 action
clips, 200/200 layouts, 1,000/1,000 landings, 13,996 memorized year fields,
6,882 known-year comparisons and 194/194 attempted alias answers out of 250.

## Reproduce locally

Use the earlier private linked artifacts, both article caches, archive
caches, CUDA and prepared training data. Derived runs remain ignored.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m data_pipeline.recheck
& $py -m scripts.recheck_spans
& $py -m train.diagnosis
& $py -m train.revision
& $py -m train.review_retention
& $py -m train.review
& $py -m scripts.review_check
& $py -m scripts.claim_check
& $py -m scripts.evidence_removal
& $py -m scripts.video_transfer
& $py -m pytest -q
```
