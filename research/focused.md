# Focused generation training

The run continues [foundation training](foundation.md) with the same 121,020,883 trainable parameters. Step 27,590 is the last checkpoint before the change. Checkpoints and per-example reports remain in the ignored private folder. All measurements below use the saved weights on CPU while the RTX 3050 trains.

## Exposure and supervision

- Every step draws sixteen 129-token windows in two microbatches, previously eight. Each source now uses a deterministic permutation of disjoint windows with a saved position. Within-source repeats begin after a pass. Older random batches can overlap these data. The number of tokens per second depends on the added work.
- The original 24-step curriculum remains active. An additional 12-step cycle has two English QA, two instruction, two short instruction practice, two grounded QA, one event ordering and three dedicated image updates. The three loss weights are 1 for language, 0.35 for the original task, and 0.9 for the extra task.
- English generation trains on 6,007 training questions separately from multilingual rehearsal. Answer-only loss averages by response and gives extra weight to the first token. The decoder also practices 8,771 Dolly instructions plus generated copy, comparison and arithmetic tasks.
- For supplied passages, [the decoder](../model_core/grounded_decoder.py) combines token probabilities with support-weighted workspace spans. A span contributes only while its prefix matches the generated text. It receives gradients from the response loss as well as the normal reader objective. Mismatched training passages target “Unknown”. Independent questions use the decoder alone. The new CLI requires a matching candidate span in passage mode unless given `--raw`. This check blocks unsupported strings but cannot establish that a span answers the question.
- Dedicated image batches use five labeled scenes each, a conditional flow objective, direct rendering error, edge error and caption alignment. The original scene task continues in parallel. By step 38,400 these extra batches had covered 13,515 scene indices, plus 28,832 English question draws and 10,812 instruction draws. The focused sampler traverses all indices before repeating each pool.

## Matched evaluation

The [CPU comparison](../scripts/focused_check.py) uses the same decoder and scoring rules on all checkpoints. The generated passage answers here are raw, before the optional span restriction. Earlier reader-only results used a different output path. The ordering test reuses familiar sentence forms with different names. Both answers means getting first and last right for a single passage.

The trial uses exact token matches including EOS for the decoder tests. English uses 256 fixed MKQA questions without context. The 80 short instructions reuse formats with new inputs, including sums with the same result. The 64 reworded instructions include varied sums. Exact response matching is particularly strict for open-ended Dolly replies. Passage scoring uses the first 48 of the existing 1,024 comparison questions and up to 16 generated tokens. The same 16 held-out scene captions and targets measure pixel mean absolute error on the [-1, 1] scale. The three example prompts also have separate flow renders with a fixed noise seed.

| Fixed probe | 24,000 | 27,590 | 38,400 |
|---|---:|---:|---:|
| Mean text loss on seven small samples | 3.236 | 3.202 | 3.170 |
| English exact / 256 | 0 | 0 | 4 |
| Fixed-format instructions / 80 | 0 | 0 | 11 |
| Reworded instructions / 64 | 0 | 0 | 17 |
| Dolly full response matches / 64 | 0 | 0 | 0 |
| Ordering / 48 | 16 | 13 | 36 |
| Both answers / 24 | 0 | 0 | 12 |
| Answers from supplied passages / 48 | 11 | 11 | 14 |
| Image error, lower is better | 0.4164 | 0.4182 | 0.4184 |
| Image error with captions shuffled | 0.4768 | 0.4777 | 0.4714 |

The reworded score comprises 13/16 comparisons, 4/16 larger-number choices, 0/16 sums and 0/16 word repetitions. The ordering gains are specific to related templates. Image samples remained blurry, with no measurable paired-error improvement. Exact English responses remain rare. All three checkpoints used identical test inputs and the same new generation path. These comparisons cannot isolate changes due to more training time from changes due to the curriculum.

## Follow-up and operations

An illegal CUDA memory access stopped the first focused run after it logged step 39,600. The last committed checkpoint was 38,400. The cause is unresolved. Training resumed from 38,400 with optimizer and sampler state, reducing the save interval from 4,800 to 1,200. The twelve ordering errors at step 38,400 all generated names from the small training list that were absent from the supplied passage. The passage CLI now returns “Unknown” in that case.

At step 38,692 the process saved and resumed with wider name and instruction pools from training text, varied prompt wording and operands, duplicate-aware caption alignment and alternating object crops and full scenes. Crop prompts name the largest labeled object. The measurements at 38,400 predate these changes. The resumed run uses `train/runs/foundation/focus3.log` and `focus3.err`. Use the existing foundation STOP marker and remove it only when ready to restart. Resume with the focused flag to preserve this curriculum.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
$d = 'train/runs/private/foundation'
& $py -m scripts.focused_answer 'Who arrived last?' --context 'June arrived after Arun. Kai arrived after June.'
& $py -m scripts.focused_check "$d/step24000.pt" "$d/step27590.pt" "$d/step38400.pt"
& $py -m scripts.focused_check --transfer "$d/step24000.pt" "$d/step27590.pt" "$d/step38400.pt"
# Run only after a stop and removal of the STOP marker
& $py -m train.foundation --interval 1200 --focused
```
