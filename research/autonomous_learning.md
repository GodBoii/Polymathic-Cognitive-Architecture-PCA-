# Autonomous PCA training

The [online discovery and regression report](web_learning.md) supersedes the original source and interval settings below. Use `auto4.log` and `--autonomous --interval 96` for the current run.

The controller continues the [121M direct-answer trainer](direct_answers.md) on a single GPU. Its unit of progress is a completed comparison. Live optimizer steps can repeat after a rollback. The original direct-run files stay intact. The controller manages accepted weights in two alternating local directories under `train/runs/private/foundation/auto`.

## Running and inspecting

From the repository root with the existing private parent, optimizer snapshot, tokenizer, foundation caches and supplemental data installed, inspect the active run with these commands.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
$d = 'train/runs/private/foundation'
& $py -m scripts.learning_status
Get-Content train/runs/foundation/auto3.log -Tail 4
& $py -m scripts.focused_answer 'Who repaired the clock?' --context 'Nina painted the door. Ravi repaired the clock on Sunday.' --accepted
```

For other commands, get the current accepted bundle with `$bundle = & $py -m scripts.learning_status --path` and pass it to `--bundle`. Resolve the path again after training advances. The older `latest.pt` is the direct-run baseline.

To request a stop, create `train/runs/private/foundation/STOP`. Wait for a stopped log record. A stop during updates triggers an early comparison. A partial candidate can be rejected. On a crash the next launch starts from the last committed checkpoint and may repeat unfinished work. The process pauses at battery checks, checks disk space and uses the foundation trainer lock. It does not install a startup service.

```powershell
# After a stop, only when ready to resume
if (Test-Path "$d/STOP") { Remove-Item -LiteralPath "$d/STOP" }
Start-Process -FilePath (Resolve-Path $py) -ArgumentList '-u -m train.foundation --autonomous --interval 144' -WindowStyle Hidden -RedirectStandardOutput 'train/runs/foundation/auto-resumed.log' -RedirectStandardError 'train/runs/foundation/auto-resumed.err'
```

An optional `--until N` caps attempted updates in that launch. Default operation continues until stopped, interrupted or blocked by a resource or runtime error.

## Decision process

1. [Acquire and validate](../data_pipeline/auto_lessons.py). Download only pinned training files from [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) and [bAbI NLI](https://huggingface.co/datasets/tasksource/babi_nli). Four sources are eligible initially, then one more per round until all seven are eligible. Check size and SHA-256 before parsing. Reject malformed choices, weak source scores, invalid labels, empty or overlong inputs, unknown token IDs and conflicting duplicates. Assign matching normalized story or science question keys to a single split. Require 16 or more usable items in each split. Unavailable or invalid sources are skipped and logged. Generated sums and numeric comparisons use separate operand groups and checked answers. No model-generated factual answer becomes its own label.
2. [Diagnose](../train/auto_evaluation.py). Use sampled development probes for science, factual recall, story reasoning, arithmetic, synthetic comparisons, instructions, reading, audiovisual recognition and image matching. Also track simple-English token loss and incorrect passage acceptance. Score eligible skills by 0.7 times error plus 0.3 times loss divided by one plus loss. Subtract 0.22 per recent selection in the last five cycles. These heuristics favor difficult open-ended tasks and do not put all skills on a common intelligence scale.
3. [Train](../train/autonomous.py). Keep foundation text, specialized tasks, focused supervision and direct generation. Add a targeted objective at weight 0.9. After rejection, allocate every third extra update to one of up to three recent regressions identified on diagnostics. Only training examples enter the optimizer. The first round is capped at 64 updates. The live replay run uses 144 per comparison.
4. Compare the candidate with its parent on identical diagnostic rows and a separate confirmation sample. Both must pass. Target accuracy must hold or rise. At equal accuracy target loss must fall by at least 1%. Reject a drop over eight percentage points on any tracked accuracy, loss above 1.08 times baseline plus 0.025, or a mean relative loss increase above 0.5% with denominator stabilized by 0.1. Small samples are noisy. Repeated selection can overfit development data. These checks do not replace independent long-run evaluation.
5. Write accepted model and AdamW state to the inactive slot, refresh recall keys, then atomically switch `control.json`. If rejected, restore the active model and optimizer, advance sampling counters and vary the next seed. Attempts and accepted steps are recorded separately. Per-cycle JSON files include all before/after metrics and both decisions. Only two bundle generations are retained. The small comparison log grows over time.

## First live trials

The direct run stopped cleanly at step 55,542. That snapshot became the first accepted model. The trainer downloaded seven pinned sources. Six contributed 6,179 eligible training rows in total, in addition to their reserved examples. The three-supporting-facts shard failed the minimum usable split check and was excluded.

| Target | Attempted updates | Diagnostic loss before → after | Confirmation loss before → after | Result |
|---|---:|---:|---:|---|
| Science | 64 | 4.181 → 4.070 | 4.161 → 3.995 | Rejected after deduction regressed |
| Factual answers | 119 | 3.454 → 3.398 | 3.355 → 3.339 | Rejected after incorrect passage acceptance rose and confirmation fell short |
| Instruction following | 144 | 3.702 → 3.677 | 3.634 → 3.628 | Rejected for insufficient improvement |

The factual trial ended at a requested stop for the controller upgrade. From the third trial onward, the trainer includes targeted replay after regressions, audiovisual evaluation and disjoint halves of the language development stream. In that trial it automatically rehearsed span verification, deduction and tracking. Each rejected trial restored the accepted model and optimizer. No improvement was established in those three trials.

## Boundaries

Collection is bounded to reviewed source revisions, the existing local data and generated exercises. The source list is finite. New domains require new approved entries and validators. Hashes check file identity. Schema and answer checks cannot establish the truth of every third-party label. Data from earlier pretraining may overlap the new evaluation pools. Audio, video and image probes sample specific tasks and cannot establish full multimodal retention. A cycle may retain the existing model indefinitely if all candidates regress.
