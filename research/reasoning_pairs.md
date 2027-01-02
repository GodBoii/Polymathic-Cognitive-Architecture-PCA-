# Continued pretraining with competing answers

The RTX 3050 resumed [supplemental training](supplement.md) at 52,128 and saved a baseline at 52,262. Paired reasoning continued from its optimizer and sampler state. All 121,020,883 parameters remain eligible for training.

## Training data

The [builder](../data_pipeline/reasoning_pairs.py) verifies pinned source hashes, uses only training files, filters duplicate questions and excludes the earlier supplemental questions and local evaluation prompts covered by the shared exclusion function. It reserves groups before training. Other facts and paraphrases may overlap prior runs.

| Dataset | Train | Dev | Reporting | Group |
|---|---:|---:|---:|---|
| [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) | 8,404 | 478 | 734 | Question concept |
| [QASC](https://huggingface.co/datasets/allenai/qasc) | 6,450 | 390 | 327 | Second fact |
| [QuaRTz](https://huggingface.co/datasets/allenai/quartz) | 2,440 | 124 | 118 | Evidence paragraph |

The 17,294 new training questions enter three batches of three per 21-step focused rotation. Base language pretraining, multimodal rehearsal and the 18 previous focused batches continue. The decoder learns to generate the reference and give it lower answer cost than a sampled rival. It sees shuffled choices with probability 0.65, subject to length limits. QASC uses the two facts and omits the supplied combined conclusion.

## Evaluation

Step 52,128 scored 3/256 English answers, 0/128 Natural Questions, 44/80 familiar instructions and 53/128 BoolQ. At 50,400 these scores were 4, 0, 43 and 61 respectively. On eight short yes/no contrasts the step 52,128 decoder gave the same answer under both opposing passages in every pair.

The [CPU comparison](../scripts/reasoning_check.py) uses one question per held-out group, at most 32 groups per source. Prompts omit choices. Direct matches require the full greedy answer including EOS. Ranking compares all supplied alternatives by mean token loss plus 0.35 times first-token loss, counting ties as misses.

| Correct first-ranked answers | Before, 52,262 | After, 52,502 |
|---|---:|---:|
| CommonsenseQA / 32 | 4 | 8 |
| QASC / 32 | 10 | 7 |
| QuaRTz / 13 | 8 | 10 |
| Combined / 77 | 22 | 25 |

The step 52,502 checkpoint had seen 33 training questions per new source. Direct generation went from zero exact matches to one QASC match across the 77 probes. The samples are small, and the mixed changes do not establish broad reasoning improvement.

## Local operation

The trainer logs to `train/runs/foundation/reasoning1.log` and `reasoning1.err`. Saves occur 48, 240 and 960 steps into the new mix and at multiples of 1,200. Use the [foundation stop and resume controls](foundation.md). Keep all private weights local.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
$d = 'train/runs/private/foundation'
& $py -m scripts.reasoning_check "$d/step52262.pt" "$d/step52502.pt"
# Only if the data is missing
& $py -m data_pipeline.reasoning_pairs
# Only when stopped and the STOP marker has been removed
& $py -m train.foundation --interval 1200 --reasoning
```
