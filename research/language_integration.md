# Grammar in the recurrent workspace

The local language checkpoint contains 121,020,883 parameters. It combines the [116,003,329-parameter parent](expanded.md), the 5,000,000-parameter grammar reader and a 17,554-parameter projection. The previous bundles are unchanged. Select the new model explicitly with `--bundle`.

## What runs on a question

The reader proposes up to 32 spans. The [grammar bridge](../model_core/grammar_bridge.py) uses original text because the two readers hash tokens differently. It marks each proposal by exact offsets in a 64-token window, keeping repeated mentions distinct. After three grammar passes the bridge combines the 128-dimensional state and summary with one rank logit and three classification logits. A normalized projection adjusts the candidate keys, rank and verification logits on every workspace pass. The projection starts at zero. This path applies to neural passage reads, including library candidates. Direct fact lookups and symbolic shortcuts can bypass it.

[Continuous training](../train/language.py) updates 5,090,005 parameters across grammar, projection, workspace keys, ranking, verification and relevance. The rest stays frozen, including the shared recurrent cell. Gradients pass through that cell into the new inputs. Every update combines passage QA with one auxiliary batch. QA includes mismatched passages. Auxiliary tasks rotate through MNLI, QNLI, answer spans, role direction, time, causation and generated grammar. Steps 1–50 preceded grammar replay. Steps 51–443 replayed the initial contrasts. After a drop on event tests, training resumed with the full grammar and event replay set. The current code uses that final mix from the start for new runs.

## Checkpoint comparison

These are repeated diagnostics on the same 1,024 SQuAD development questions from earlier reports. The 256 mismatch probes pair questions with another passage lacking any listed answer string. An accepted mismatch is a proxy for unsupported answers. It does not establish that all possible answers are absent.

| Checkpoint | Correct top span | Accepted | Exact accepted | Incorrect accepted | Mismatches accepted |
|---|---:|---:|---:|---:|---:|
| Original 34M | 451 | 954 | 433 | 521 | 3 |
| Expanded 116M | 452 | 1,004 | 444 | 560 | 40 |
| Integrated step 250 | 454 | 962 | 434 | 528 | 2 |
| Integrated step 500 | 454 | 980 | 439 | 541 | 2 |
| Integrated step 750 | 457 | 947 | 436 | 511 | 2 |
| Step 750 with grammar disabled | 455 | 1,002 | 447 | 555 | 17 |

At step 750 the bridge reduced incorrect accepted reading answers by 44 and correct ones by 11 compared with disabling grammar at inference while retaining the trained workspace heads. The candidate generator found a correct span on 901 questions in every run. Changing the workspace alone cannot fix missed candidates.

| Grammar submodel | Standalone | Step 750 |
|---|---:|---:|
| SciTail correct / 2,126 | 1,357 | 1,442 |
| SciTail positive hits / 842 | 397 | 377 |
| SciTail neutral hits / 1,284 | 960 | 1,065 |
| Distinct grammar pairs / 152 | 146 | 145 |
| Event pairs / 1,280 | 1,280 | 1,280 |
| Handwritten pairs / 24 | 11 | 12 |

These probes use the embedded grammar reader alone with the existing actor binding and 0.33 cutoff. The science improvement came from more neutral hits. The earlier general semantic reader remains ahead at 1,489. The event set was used to diagnose forgetting. No reporting score is used directly in checkpoint selection.

## Operating the local run

From the repository root, with the local parent checkpoints and data caches present, use the following commands. The private directory contains derived personal data and remains ignored by Git.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
$dir = 'train/runs/private/language'
Get-Content "$dir/continuous.log" -Tail 5
& $py -m scripts.ask "Who built the bridge?" --context "Mira built the bridge in June." --bundle "$dir/best.pt"
& $py -m scripts.language_compare --ablate
```

The running process pauses on Windows battery power and checks free disk space. It writes a rolling optimizer, random state and workspace snapshot to `resume.pt` every 250 updates. It refreshes the full `best.pt` when development quality improves. Selection adds mean accuracy over six 384-row development slices to a reading score on 120 development questions. The reading score awards one point per correct answer, subtracts 0.35 per incorrect answer and one per accepted mismatch, then divides by 120. The fixed local copy `compared.pt` records step 750. Live best weights can change.

To request a graceful stop, create the marker and wait for the stopped record.

```powershell
New-Item -ItemType File -Path "$dir/STOP"
```

To resume after a stop or reboot, remove the marker if present and relaunch. Only one trainer can acquire the lock. The process does not install a startup task.

```powershell
if (Test-Path "$dir/STOP") { Remove-Item -LiteralPath "$dir/STOP" }
Start-Process -FilePath (Resolve-Path $py) -ArgumentList '-u -m train.language' -WindowStyle Hidden -RedirectStandardOutput "$dir/continuous.log" -RedirectStandardError "$dir/continuous.err"
```

Redirection starts a fresh log. Preserve prior logs first if needed. An interruption can lose updates since the last save. The trainer verifies both parent hashes when resuming.
