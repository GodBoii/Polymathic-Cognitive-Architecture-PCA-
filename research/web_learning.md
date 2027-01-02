# Online fact discovery and regression analysis

The local autonomous trainer uses the original checkpoint at 55,542 as its initial baseline. It attempted 1,702 updates in 13 trials before the changes below. All 13 were rejected. The controller restored the original weights and optimizer but advanced its data sampling counters. Attempted steps should never be added to the accepted model's step count.

## Why the first three candidates failed

The comparison code stopped at the first failed condition per split. Recomputing every check from the original per-cycle reports reveals multiple failures. The two sets below are diagnostics and confirmation respectively.

| Trial | Target losses before → after | Evidence |
|---|---|---|
| Science, 64 steps | 4.181 → 4.070 and 4.161 → 3.995 | No exact science hits. Deduction fell from 10 to 4 and 14 to 5 of 32. Tracking loss increased by 0.346 and 0.235. Time loss increased by 0.212 on both. Mean relative loss also exceeded the cap. |
| Factual answers, 119 steps | 3.454 → 3.398 and 3.355 → 3.339 | No exact target hits. One additional incorrect acceptance moved the diagnostic mismatch rate from 1/22 to 2/22. Confirmation loss fell only 0.47%, below the 1% minimum for unchanged accuracy. The trial ended early for the controller upgrade. |
| Instruction following, 144 steps | 3.702 → 3.677 and 3.634 → 3.628 | No other guard failed. Both relative improvements were under 1% and full response matches stayed at zero. Full-string matching is a strict proxy for varied long answers. |

Across cycles 0–12, nine trials breached a yes/no accuracy threshold on at least one split, seven missed the target requirement, three breached deduction accuracy, two breached image accuracy and two breached mismatch limits. Categories overlap. In cycle 5 the numeric instruction target improved from 1/32 to 7/32 and from 0/32 to 8/32 while yes/no accuracy dropped eight answers on confirmation. Lower loss can coexist with fewer greedy hits. Shared decoder updates and small samples are plausible contributors. These logs do not establish a single cause or isolate the individual loss terms.

## Changes from cycle 13

- [Retention training](../train/retention_anchors.py) saves the accepted decoder's response distributions for up to 24 training cases per eligible story task, excluding the target. One four-example group per update supplies a KL penalty weighted 1.5. No confirmation examples enter this loss. The other objectives continue.
- Trial learning rates use 35% of normal when replay is active and 60% otherwise. The base rates are restored before checkpoint commit. The current trials run for 96 attempted steps. Shorter, more conservative updates may also limit the achievable target gain.
- The old span probe used a confidence exponent of 1 while the accepted reader uses 0.1 on supplied passages. The new probe uses the saved setting. It tests up to 96 passages per split instead of 24 and logs the mismatch denominator. Image matching uses 32 scenes per split instead of eight. One changed image previously cost 12.5 percentage points and could veto the entire trial. The original promotion thresholds and two-split requirement are preserved. Probe changes limit comparability with earlier absolute scores.
- The [web collector](../data_pipeline/web_facts.py) searches GitHub repository metadata and file trees every six hours at a cycle boundary using rotating public topic queries. It reads bounded JSON from discovered repositories and compares values against [PubChem](https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/CSV) and the [World Bank](https://api.worldbank.org/v2/country?format=json&per_page=400). Only fixed HTTPS hosts are contacted. Redirects and arbitrary links in documents are ignored. No repository code runs and no private prompts or weights are sent.
- Only exact matches to authoritative structured fields are admitted. Country and city case is normalized. Element symbol case matters. One disagreeing source blocks the record. Absent or stale evidence returns unverified. Mirrors may share upstream data, and names, transliterations and geopolitical definitions can disagree. This is a bounded corroboration check rather than a guarantee of truth.
- Discovery found three matching element datasets and two capital datasets. The cache recorded 118 element records, 149 capital matches and 25 disputed capital records. The extractor created 385 prompts partitioned by subject into 296 training, 36 diagnostic and 53 confirmation prompts. Earlier training included geography, so these are controller probes, not proof of novel knowledge. When another task is selected, one in eight extra lessons uses four verified online prompts. The web cache expires after seven days. A failed source refresh can retain the prior snapshot until expiry.

## First revised trial

Cycle 13 selected web facts and trained for 96 steps with 64 batches of four web prompts. The remaining targeted batches rehearsed coreference, yes/no and tracking. It cached 30 groups of response distributions and used 35% of the normal learning rates. Both comparisons passed and the accepted step advanced from 55,542 to 55,638. The original direct baseline and a separate copy of the promoted weights remain local.

| Measure | Diagnostic before → after | Confirmation before → after |
|---|---:|---:|
| Web answer loss | 4.250 → 3.277 | 4.146 → 3.083 |
| Exact web answers / 32 | 0 → 0 | 0 → 0 |
| Deduction / 32 | 13 → 14 | 12 → 12 |
| Tracking / 32 | 12 → 13 | 12 → 18 |
| Coreference / 32 | 12 → 18 | 11 → 14 |
| Yes/no / 32 | 18 → 16 | 15 → 13 |
| Incorrect passage acceptance | 14.13% → 14.13% | 5.21% → 6.25% |
| Image matching / 32 | 24 → 24 | 20 → 20 |

The gate accepts a sufficient target loss reduction at unchanged exact accuracy as long as the retention limits hold. It permits small losses on individual tasks. This run did not establish reliable factual generation. Changing several training and measurement settings together also prevents attributing the result to any one change.

## Commands and files

The new log is `train/runs/foundation/auto4.log`. Discovery evidence including source URLs, content hashes, authority, timestamp and conflicting values lives under `train/runs/private/foundation/auto/web`. Use the existing [controller stop procedure](autonomous_learning.md) and resume with `--autonomous --interval 96`. The controller uses its own accepted model slot rather than the older rolling foundation snapshot.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
& $py -m scripts.learning_status
& $py -m data_pipeline.web_facts --check France capital Paris
& $py -m data_pipeline.web_facts --check Oxygen number 9
& $py -m scripts.focused_answer "What is the atomic number of oxygen?" --accepted --verify
```

The optional verification response preserves the original guess alongside the reference and sources. Unsupported question wording returns unverified. An example from the baseline gave “The 2010” for oxygen's atomic number. The verifier flagged it as contradicted and supplied 8. A corrected lookup does not count as an independent answer.
