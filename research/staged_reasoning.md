# Different operations on successive passes

The opt-in staged.pt extends [loop.pt](middle_loop.md). It uses two new
sets of adapters on the same frozen middle encoder blocks. One interprets
structured questions. The other learns when to spend more computation on
offline passage search. The model does not change its weights at inference.

## Independent questions

[Search](../model_core/staged.py) builds an evidence summary only after
reading the documents available to that stage. The [controller](../model_core/operation_loop.py)
retains a token for each completed stage. Each update uses the frozen
interior blocks with a distinct stage tag, adapter and prediction head.

1. Retrieve Simple English and English Wikipedia passages and estimate
   support and the potential value of searching further.
2. Expand title matches and aliases, form a draft and estimate whether
   the body index could improve it.
3. Search additional abstract bodies and check proposed spans against
   competing answers and the no-answer option.
4. Compare revision risk and expected gain to select the reviewed result
   or the earlier draft. The calibrated fallback never fired in the
   cached evaluation, so this last head has no demonstrated benefit yet.

The order is fixed. The model chooses exits, not arbitrary tools. Searches
that follow an exit are never called. The previous retrieval algorithms,
reader and selector still perform the underlying operations. Stage outputs
include the operations used, passage count and stop reason.

[Training](../train/operation_loop.py) used 1,600 cached training questions,
260 updates and seed 955. Auxiliary targets include reference substring
presence, eligible exact proposals and correct final answers. Improvement
targets compare exact, unanswered and nonmatching outcomes from successive
searches. Earlier inputs exclude later passages and outcomes. Labels are
weak, and the frozen reader saw some of these examples during earlier
training. The initial coarse threshold grid never exited. Development
quantiles gave a cautious setting that preserved all development matches
and a budget setting targeting at least 20% fewer optional searches.
The scores are learned logits, not calibrated probabilities.

### Paired live results

| 340 English MKQA questions | Exact / attempted | Searches skipped / optional | Passages read |
|---|---:|---:|---:|
| Full | 13 / 53 | 0 / 634 | 3,936 |
| Cautious | 13 / 53 | 68 / 634 | 3,788 |
| Budget | 12 / 48 | 274 / 634 | 3,336 |

317 questions used this reader. Earlier paths handled the rest. Cautious
exited after the first pass 34 times. Budget exited after the first pass
120 times and after the second 34 times. On 128 SQuAD questions with their
original passages withheld, full and cautious both matched 2/2 attempts.
Cautious skipped 28/254 optional searches. Budget skipped 203 and matched
only 1/1. Counts reflect search calls and read passages, not wall-clock
speed. Extra controller and reader calls can offset savings.

These are reused reporting splits. The full and cautious runs match the
prior open-domain result. There is no evidence here of increased general
factual accuracy. On cached reader-only outcomes, before structured routes,
budget got 17 matches versus a mean of 13.878 over 500 random permutations
with identical exit counts. 34 permutations did at least as well. Cautious
got 18 versus 16.954, with 153 permutations doing at least as well.
These small differences are exploratory.

## Structured reasoning

The [program model](../model_core/program_stages.py) identifies a terminal
field and hop count, binds an ordered relation sequence, then embeds the
proposal back into the shared blocks for checking. The verifier trains on
corrupted slots and can change a flagged slot only when its alternative
has higher confidence. In adaptive mode, confident one-hop goals can
exit on the first pass. Consistent goal, length and slot predictions can
exit on the second. Confidence cutoffs are fixed. The field and count
predictions themselves are learned.

The first trial mistakenly changed one correct draft. The second trained
450 updates with proposal feedback and the confidence safeguard. All
453 held relation templates decoded correctly with full and adaptive
passes. Adaptive used 914 passes, with 445 two-pass exits. Verification
detected 620/621 random corruptions and flagged 27/1,191 intact slots.
Swapping the first two active roles instead detected 902/906 changes and
reconstructed 449/453 programs using the flagged-slot correction probe.
This intervention measures artificial errors. Clean drafts were already
correct. The grammar and relation vocabulary remain limited.

The [two-path comparison](../model_core/dual_path.py) resolves each role
and its birth date separately. It checks the intermediate identity and
requested relationship, then compares exact dates. Missing paths, tied
dates and repeated identities block an answer. The model returned Hans
Zimmer when asked whether the director or composer of Inception was born
earlier. On four variants per film for 100 films, 296 answers matched
the source join and 104 were withheld. None of 100 broken second paths
elicited a guess. These tests use the same historical DBpedia data as
the executor and are not independent checks of real-world truth.
The original joins retained 73/100 two-hop and 32/100 three-hop matches.

## Interference and other capabilities

All 694 inherited model tensors matched the prior checkpoint exactly.
The staged model retained 2,558/5,165 action hits, 447/500 spoken digits,
8/10 action clips, 200/200 layouts, 1,000/1,000 landings, 13,996 known
year fields, 6,882 known-year comparisons and 194/194 attempted alias years.

In a separate staged_trial.pt run, shuffled-prompt contrast with the start
weights restored gave 2,562 action hits and 738 switches versus 716.
First actions stayed at 157/325 and recovery at 157/315. Shuffling test
tasks gave 2,435 overall and 706 switches. Motion contrast followed by
signed temporal training changed frame MAE from .06333 to .06279 and
then .06319. Final motion magnitude was .00595 versus .02865 on real
clips. Independent generated motion recognition stayed at 2/10 with
3/10 on real clips. Internal speech and video agreement stayed 10/10.
The small trial remains separate from the main reasoning experiment.

## Reproduction

Start with the prepared private loop checkpoint and arbitration caches.
Training uses CUDA. No live web requests are made during these evaluations.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m scripts.staged_cache
& $py -m train.operation_loop
& $py -m train.program_stages
& $py -m train.staged
& $py -m scripts.staged_check
& $py -m scripts.staged_check --cautious
& $py -m scripts.staged_check --transfer
& $py -m scripts.staged_check --transfer --cautious
& $py -m scripts.exit_control
& $py -m scripts.staged_programs
& $py -m scripts.dual_path_check
& $py -m train.staged_retention
& $py -c "from scripts.video_transfer import run,Path; run(Path('train/runs'),('staged','staged_trial'))"
& $py -m pytest -q
```
