# Composing independently learned facts

The integrated 123,479,036-parameter parent gained a 197,868-parameter operation classifier, bringing the total to 123,676,904. The migration keeps the accepted training step at 57,366. These are architecture migrations with a separate classifier warm-up. They are not autonomous promotion wins. The original parent, first version and revision are preserved locally as `before-transfer.pt`, `transfer57366.pt` and `transfer-v2.pt` under `train/runs/private/foundation/auto`.

## How a question is answered

The [transfer module](../model_core/transfer.py) binds two subjects using fingerprints of names and relation coverage from the factual memory warm-up pool. The checkpoint stores coverage, never the answer strings in that index. It substitutes placeholders before classifying the operation. It asks the shared recurrent factual memory for each needed fact. Explicit arithmetic, comparison, text equality or alphabetic ordering then combines these predictions. A request for the winning element's symbol requires another memory read.

For instance, the revised checkpoint answered “Xe” for “Of xenon and technetium, give the chemical symbol of the element with the greater atomic number.” It answered “11” for their atomic-number difference. The model abstained on a comparison of their weights. It has no atomic weight relation.

The classifier has 12 outputs including an unsupported class. Training uses [synthetic prompts](../train/transfer.py) with two identical entity placeholders, 4,800 examples per fit, 420 GPU updates and additional rehearsal every fourth joint step. No real pair answers are supplied to the classifier. The 512-case operation check shares training forms and only checks the fit. The questions below use different wordings. The original diagnostics informed the second round of training. The fresh probes were created after that fit.

The new route returns Unknown for absent coverage on supported relations, unsupported operations, incompatible cues, low operation scores (below 0.75), low memory scores (below 0.9), and invalid numeric values. Equal numeric values produce Equal for winner questions. Coverage is a conservative fixed snapshot of subjects and relations, so it can block valid new facts. The thresholds are heuristics. Unsupported questions outside the router can still reach the ordinary generator. The passage reader is unchanged.

## Results

All three snapshots were run with the same deterministic [probe generator](../scripts/transfer_check.py). The comparison scores exact answers ignoring case. Only question text enters the model. During an additional replay of the revised checkpoint, network and Python file reads were blocked after loading the model and test prompts.

| Check | Parent | First | Revised |
|---|---:|---:|---:|
| Composition, original prompts | 0/104 | 80/104 | 96/104 |
| Composition, fresh wording | 0/60 | 24/60 | 48/60 |
| Correct abstentions on missing or unsupported cases | 0/40 | 40/40 | 40/40 |
| Single facts, known elements | 12/12 | 12/12 | 12/12 |
| Correct answers on 16 excluded planet names | 8 | 0 | 0 |
| Wrong answers on those 16 names | 4 | 0 | 0 |
| Abstentions on those 16 names | 4 | 16 | 16 |

The revised model abstained on all eight original earlier-discovery prompts and all twelve fresh sum prompts. The first version handled the former and missed the latter. The fresh set has five wording families, so a single parsing failure affects twelve questions. The known-fact tests use the original [catalog curriculum](integrated_facts.md). No correctness claim extends to arbitrary questions or unseen entities. Suppressing guesses sacrifices correct answers as well as errors. A trained classifier selects from a fixed set of operations, and the code executes the selected operation. The tests demonstrate limited composition, not open-ended reasoning.

## Operation

Training continues with the previous rehearsal schedule, recovery lock, rollback checks and factual memory. The global cycle checks test factual retention but do not separately gate promotion on the new composition suite. The active log is `train/runs/foundation/transfer2.log`. To reproduce locally, use the existing environment and caches.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
$d = 'train/runs/private/foundation/auto'
& $py -m scripts.focused_answer 'Between xenon and technetium, which has the lower atomic number?' --accepted
& $py -m scripts.transfer_check "$d/before-transfer.pt" "$d/transfer57366.pt" "$d/transfer-v2.pt"
& $py -m scripts.transfer_check --fresh "$d/before-transfer.pt" "$d/transfer57366.pt" "$d/transfer-v2.pt"
& $py -m scripts.learning_status
# After a clean stop and removal of the foundation STOP marker
& $py -m train.foundation --transfer --interval 96
```

The transfer flag migrates an existing integrated controller once per revision, then resumes the saved operation classifier and optimizer. Trial step numbers can repeat after rejections. Use the controller's accepted step to track retained progress.
