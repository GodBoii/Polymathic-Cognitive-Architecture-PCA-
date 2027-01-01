# Continued training with factual answers, unsupported questions and image captions

The [focused curriculum](focused.md) trained through step 49,520 before the change. The full 121,020,883-parameter model, optimizer and sampler resumed from that step. The previous and new runs retain all original tasks. Each step uses 16 windows of 129 input tokens plus the base task and one focused objective.

## Previous run

[Fixed CPU checks](../scripts/focused_check.py) scored the same questions with greedy decoding, using token-level exact match including EOS on direct answers and raw generated text on passages.

| Measure | Step 38,400 | Step 49,200 |
|---|---:|---:|
| Independent English exact / 256 | 4 | 3 |
| Familiar instruction forms / 80 | 11 | 45 |
| Reworded instructions / 64 | 17 | 14 |
| Full Dolly response matches / 64 | 0 | 0 |
| Ordering / 48 | 36 | 48 |
| Both questions correct / 24 | 12 | 24 |
| Passage answers / 48 | 14 | 14 |
| Mean seven-source text loss | 3.170 | 3.153 |
| Matched image pixel error / 16 images | 0.4184 | 0.4166 |

The later training vocabulary and operand ranges can overlap the familiar instruction probes. The ordering test uses training sentence forms. The model now repeats “lamp” correctly but gives 7 for 7 plus 5. Addition and copying each scored 0/16 on reworded instructions. The three image samples remained unrecognizable. These observations motivated broader supervision.

## Added data and schedule

The [builder](../data_pipeline/transfer_training.py) pins revisions and checks hashes. Raw downloads remain local. Text uses training partitions only. The loader excludes normalized matches to held-out local knowledge and instruction questions and SQuAD development questions. It also holds out question hash buckets for the factual and boolean tasks and excludes held-out SQuAD article titles. This does not eliminate near-duplicates, earlier pretraining overlap or passage-level overlap between related Boolean questions.

| Source | Added data | Updates in each 18-step rotation |
|---|---|---|
| [Natural Questions Open](https://huggingface.co/datasets/google-research-datasets/nq_open) | 78,892 factual questions with first listed answer | Three batches of 12 without retrieval |
| [BoolQ](https://huggingface.co/datasets/google/boolq) | 5,781 short passage questions | One batch of five with yes/no responses |
| [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) | 33,428 unanswerable questions | Four paired with four answerable reading examples, training the reader and decoder to abstain |
| [COCO training captions](https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_train.json) | 128,946 human captions for 25,786 existing training images | Two batches of five with matching original pixels |

Remaining focused updates include two each of English answers, Dolly instructions, varied short practice, grounded QA and image rendering, plus one ordering batch. The new data replace some previous repetitions. The original rehearsal schedule and next-token pretraining continue. Full-scene and cropped object generation alternate outside the caption batches.

## First 240 additional updates

At step 49,760 the optimizer had processed 74,231,760 text positions across the entire foundation run. The added batches included 480 factual questions, 70 boolean prompts, 52 unsupported questions and 135 image-caption examples. The sampler has much more data available than it has consumed.

| Exact response | Step 49,520 | Step 49,760 |
|---|---:|---:|
| English MKQA / 256 | 3 | 2 |
| Natural Questions / 128 | 1 | 0 |
| BoolQ / 128 | 10 | 54 |
| Familiar instructions / 80 | 44 | 45 |

The [supplemental check](../scripts/supplement_check.py) uses first-listed factual answers and the first 128 eligible unique prompts in held-out hash bucket 2 per added task. For BoolQ, correct yes answers went from 4 to 16 of 82 and correct no answers from 6 to 38 of 46. Always predicting yes scores 82/128, higher than either model. This short run shows better response formatting with limited evidence for general comprehension. Both factual scores remain very low. No checkpoint has been promoted automatically.

## Checkpoint at step 50,400

The same CPU evaluation after 880 additional optimizer steps gave 4/256 exact English answers, 0/128 Natural Questions, 43/80 familiar instructions and 61/128 BoolQ responses. Of these yes/no hits, 31 were yes and 30 were no. Always predicting yes still gets 82/128. The measured weights and output are preserved locally as `step50400.pt` and `train/runs/foundation/check50400.log`.

The passage reader normally limits output to a supported span. The optional yes/no command instead uses the context-first training format and decodes greedily. Only a complete yes or no sequence including the end token is accepted. Every other response becomes Unknown. Both the parent and step 50,400 abstained on all 16 short examples in eight paired checks, including a lamp switched on or off. The prompts and answers are stored in the private foundation directory as `yes-no-49520.json` and `yes-no-50400.json`.

After a clean stop at 50,596 the trainer resumed with four additional contrast pairs per BoolQ update. Each pair uses the same question with opposite evidence about roles, colors, negation or ordering. The objective assigns 65% of that update's focused loss to the existing BoolQ batch and 35% to these short pairs. The preceding results predate this adjustment.

```powershell
.\lrm-matrix\Scripts\python.exe -m scripts.focused_answer "Is the lamp on?" --context "The lamp is on." --yes-no
```

## Local operation

The resumed trainer uses `train/runs/foundation/supplement2.log` and `supplement2.err`. The previous run used `supplement1.log`. Training writes `latest.pt` and `resume.pt` in `train/runs/private/foundation`. Preserve the cached supplemental files for repeatable resume. The first three additional saves are at 48, 240 and 960 new updates, then every 1,200 absolute steps. Use the existing STOP marker as described in [foundation training](foundation.md). After stopping and removing the marker, restart with the same supplemental flag.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
$d = 'train/runs/private/foundation'
& $py -m scripts.supplement_check "$d/step49520.pt" "$d/step49760.pt"
# Prepare once before first use
& $py -m data_pipeline.transfer_training
# Resume only when no trainer is running
& $py -m train.foundation --interval 1200 --supplement
```
