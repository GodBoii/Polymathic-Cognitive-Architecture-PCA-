# Choosing whether to revise an answer

The [review checkpoint](answer_review.md) gained three exact answers and
lost three against its parent. This experiment trains a selector to protect
correct decisions. The new local bundles are opt-in. They keep the original
article indexes, reader, structured lookups and diagnostic checks.

## Paired question-only evaluation

| Complete pipeline on the same 340 English MKQA questions | Exact | Attempts | Nonmatches | Exact per attempt |
|---|---:|---:|---:|---:|
| Review | 9 | 41 | 32 | 21.95% |
| Selective | 13 | 62 | 49 | 20.97% |
| Verified choice | 13 | 53 | 40 | 24.53% |

Selective changed one nonmatch to an exact answer, gained four from
abstentions, lost one exact through replacement, withdrew two nonmatches
and added 19 new nonmatches. Verified choice kept every prior answer and
issued 12 more. Four matched exactly and eight did not. It did not repair
an already incorrect answer on this run. Even the best exact coverage here
is only 13/340. This reporting set has informed previous experiments.

A second diagnostic samples 128 SQuAD development questions from the local
reading evaluation and withholds the supplied passages. Review and verified
choice each attempted two and both matched a reference. Selective added a
third, nonmatching answer. This is a different task distribution, and many
questions implicitly depend on omitted context. It gives no evidence of
a broader gain. The prior article collection can cover the same subjects.

## What influenced the decision

[Features](../model_core/arbitration.py) include both reader scores, the
margin to a rival or abstention, whether the option is the draft, and
mentions in other article texts. Duplicate normalized passages are counted
once. Article URLs with the same decoded final title are treated as one
identity. Different titles can still quote each other, and a mention alone
does not establish the relationship. The selector cannot replace an existing
answer without a proposal for its alternative in the second search.

[Initial training](../train/arbitration.py) used 1,418 eligible training
groups. A correct draft gets an extra two units of loss weight. Thresholds
are calibrated on development with a penalty for losing a match. Each
control is separately calibrated. Earlier reader scores on these training
rows can be optimistic because the readers saw training examples too.

| Reader-only test on 277 groups with new evidence | Exact | Attempts |
|---|---:|---:|
| Initial selector | 19 | 65 |
| Without additional protection weight | 14 | 54 |
| Without extra article features | 17 | 64 |
| Verified choice | 18 | 55 |

[Verified choice](../train/verified_choice.py) protects the result of the
review step, adds 458 training groups with reference-bearing articles
removed, and penalizes guesses on similar development controls. It uses
.25 for acceptance, .05 for retention and .15 as the replacement margin.
The training interventions changed together, so their separate effects
are unresolved. Structured decisions can preempt the reader in the full run.

On 99 test groups containing the reference substring, deleting matching
URLs and recomputing the features yielded eight review attempts, 17
selective attempts and 12 verified choice attempts. This remains worse
than review. Removal uses labels only to construct the diagnostic, never
to select a live answer. It does not remove all aliases or repeat search.
Nonmatches can include valid aliases or incomplete reference lists.

## Retention and side experiments

All existing model tensors in the two selector bundles matched review.pt
exactly. Checks retained 447/500 spoken digits, 8/10 action clips, 200/200
layouts, 1,000/1,000 landings, 13,996/13,996 known year fields, 6,882/6,882
known-year comparisons and 194/194 attempted alias years out of 250.

The [isolated trial](../train/paired_retention.py) compared true task
prompts with shuffled prompts and trained motion matching across action
classes. Overall action hits rose from 2,558 to 2,559 of 5,165, switches
from 716 to 738 of 2,604, first actions fell from 157 to 154 of 325 and
recovery stayed at 157/315. Shuffled prompts gave 2,421 overall and 706
switches. Frame MAE fell from .06333 to .06279. Motion increased from
.00596 to .00665 versus .02865 for real clips. Internal agreement stayed
10/10, the independent probe stayed at 2/10 and real-clip probe accuracy
was 3/10. Visual improvement is unproven. The separate paired_trial.pt
changes only the task intent projection, video queries and video head.

## Reproduction

Use the prepared private [review artifacts](answer_review.md), all earlier
span caches, local SQuAD development data and CUDA. Keep the derived caches,
private model bundles and numeric event features local.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m scripts.arbitration_cache
& $py -m train.arbitration
& $py -m train.verified_choice
foreach ($name in 'selective','verified_choice') {
    & $py -m scripts.selective_check --model $name
    & $py -m scripts.selective_check --model $name --transfer
    & $py -m scripts.evidence_removal --model $name
}
& $py -m train.paired_retention
& $py -c "from scripts.video_transfer import run,Path; run(Path('train/runs'),('review','paired_trial'))"
& $py -m pytest -q
```
