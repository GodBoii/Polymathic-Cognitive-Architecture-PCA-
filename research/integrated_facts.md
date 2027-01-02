# Neural factual memory in the unified workspace

The [integrated model](../model_core/factual_memory.py) starts with the accepted step 57,366 model and the saved 2,441,128-parameter topic decoder. The new projection, normalization and confidence layers bring the unified checkpoint to **123,479,036 parameters**. The original and migrated snapshots are `accepted57366.pt` and `integrated57366.pt` under the ignored `train/runs/private/foundation/auto` directory.

## Training and inference

The memory encodes the question with hashed word and character features. The same recurrent cell used for the rest of the workspace processes this representation three times. The final state contributes a learned residual to the answer representation and a confidence estimate. The decoder emits up to 39 UTF-8 bytes. A 0.9 minimum confidence threshold allows abstention. Confidence is heuristic and can be high on incorrect answers.

The [integration run](../train/factual_memory.py) used 900 CUDA updates, 48 positive examples per update and 12 generated decoys. The base model was frozen during this warm-up. The accepted model was migrated after a training recall check, separate from the regular promotion process. Its original step counter was retained. Continued full-model optimization rehearses catalog records alongside the other tasks, with gradients through the shared recurrent cell. Retention checks use known training facts. Candidate updates remain subject to the existing promotion checks.

The [collector](../data_pipeline/topic_research.py) advanced to architecture and Classics of Literature. A fallback to a page of popular titles allowed discovery after a book-topic request timed out. In this snapshot, 4,336 exoplanet discovery years, 11 single-author books and 32 publication years passed source checks. The full training pool also includes earlier chemistry and geography records. The warm-up used 839 subject-relation pairs in 3,719 questions.

| Learned relation | Warm-up count |
|---|---:|
| Discovery year | 512 |
| Capital | 116 |
| Atomic number | 90 |
| Chemical symbol | 90 |
| Publication year | 22 |
| Authorship | 9 |

The CLI routes supported question forms through the memory and keeps other questions on the existing decoder. Supplying a passage still uses the evidence path. Normalization recognizes six relation types and rewrites the question into a familiar phrasing. The subject comes from the question. No subject-to-answer dictionary, network call, verifier, or standalone head file is needed at answer time. Older bundles retain the previous behavior.

## Matched comparison

The [comparison](../scripts/memory_compare.py) samples up to 32 records per domain per group. Counts include abstentions in the denominator. The 191 warm-up facts include 63 from the compact research subset and 128 from expanded domains or additional planets. The new-subject probe uses 44 research records excluded by the training split. Other pretraining sources may overlap these subjects.

| Mode | Taught facts, new phrasing / 191 | Withheld subjects / 44 |
|---|---:|---:|
| Step 57,270 | 14 | 4 |
| Step 57,366 before integration | 13 | 5 |
| Standalone decoder at threshold | 50 | 4 |
| Integrated, raw phrasing, no recurrence | 19 | 1 |
| Integrated, raw phrasing, three passes | 60 | 7 |
| Integrated, normalized, no recurrence | 79 | 7 |
| Integrated, normalized, three passes | 191 | 9 |

With no threshold, the integrated decoder got 109/191 on raw wording and 191/191 on normalized wording. On the second wording, the old parent got 25/191 and 10/44, and the integrated model got 93/191 and 7/44 before normalization at the release threshold. Both normalized tests collapse to familiar forms. Normalization was developed after observing failures on the first test. Its 191/191 score measures template-assisted recall. A full known-fact check likewise scored 839/839 after normalization versus 231/839 before normalization at threshold.

On withheld subjects the normalized model attempted 19, answered 9 correctly and got 10 wrong. All nine successes were discovery years. Guessing 2016 throughout would get 11/44. The results do not show reliable generalization to new entities. Zero passes bypasses both recurrent feedback and its trained confidence input. This ablation measures their combined effect. The standalone head and integrated checkpoint also have different training coverage.

## Reproduction and operation

Use the private caches and project environment. Training continues in `train/runs/foundation/integrate1.log`. The controller restores the integrated architecture when its control file has the factual flag. The [existing stop procedure](autonomous_learning.md) applies. The integrated warm-up runs once on migration, and ordinary autonomous resume loads the saved optimizer and model.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
$d = 'train/runs/private/foundation/auto'
& $py -m scripts.focused_answer --accepted "Who authored Pride and Prejudice?"
& $py -m scripts.memory_compare "$d/integrated57366.pt" "$d/accepted57366.pt" "$d/accepted57270.pt"
& $py -m scripts.memory_compare --alternate "$d/integrated57366.pt" "$d/accepted57366.pt"
# Only after stopping and removing STOP
& $py -m train.foundation --integrate --interval 96
```

The evaluation reads the current catalog to build labeled questions. Snapshots can change at six-hour refreshes. Per-example predictions from this run are preserved in `auto/web/comparison.json` and `auto/web/alternate.json` until the next evaluation overwrites them.
