# Expanded PCA checkpoints

The [multitask](multitask.md) checkpoint grew from 33,992,870 to 116,003,329 parameters. The separate [grammar](grammar.md) checkpoint grew from 1,821,908 to 5,000,000. Both remain optional and local. The unified checkpoint contains weights derived from private activity and should stay in the ignored runs directory.

## Architecture

The [expansion layout](../model_core/expansion.py) adds a trainable residual network at each listed operation. Its last linear projection starts at zero so each component initially reproduces the existing output. The recurrent workspace applies its correction to the updated GRU state. Widths match the original 384-wide core, 6,998 calendar entities, and 208 task features plus a question flag. Additional capacity leaves the vocabulary, entity count, latent slots and reasoning depth unchanged.

| Component | Expanded operation | Total parameters |
|---|---|---:|
| Multimodal core | Latent feed-forward network | 50,000,000 |
| Recall | Initial question state | 5,000,000 |
| Reading | Initial passage query | 5,000,000 |
| Calendar | Year distribution | 5,000,000 |
| Workspace | Recurrent update | 5,000,000 |
| Media matching | Text representation | 5,000,000 |
| Image correction | Prompt projection | 5,000,000 |
| Sensory integration | Sensory projection | 5,000,000 |
| Visual feedback | Projection to core width | 5,000,000 |
| Answer ranking | Contrast features, grouped with span energy | 5,000,000 |
| Task understanding | Prompt projection | 5,000,000 |
| Response topics | Topic logits | 5,000,000 |
| Temporal feedback | Year feedback, grouped with order score | 5,000,000 |
| Landing policy | Hidden policy layer | 1,000,000 |
| Action and event prediction | Action logits, grouped with event embeddings | 5,000,000 |
| Evidence support | Existing document and support layers | 3,329 |

## Initial training and checks

The RTX 3050 run froze all original unified weights and trained 82,010,459 added parameters for 60 steps. Each step used tool and topic prediction, dates, passage reading, rotating speech/video/image data and separate landing rollouts. All 15 new output projections changed. Peak PyTorch allocation was 1,559 MiB. The trainer recomputed the 6,094 recall keys before saving. This is a short initial run. The losses and retention checks do not establish improved general intelligence.

| Unified diagnostic | Original | Expanded |
|---|---:|---:|
| SQuAD correct top candidate / 1,024 | 451 | 452 |
| SQuAD accepted answers | 954 | 1,004 |
| SQuAD accepted exact answers | 433 | 444 |
| Exact among accepted | 45.39% | 44.22% |
| Date fields recalled / 13,996 | 13,996 | 13,996 |
| Date ordering / 6,882 | 4,414 | 4,418 |
| First action / 325 | 157 | 156 |
| Landing without search / 1,000 | 998 | 998 |

The SQuAD comparison used the same previously evaluated development sample from [independent_qa](../scripts/independent_qa.py), with sample(root, fresh=True) and evaluate(session, rows) on each CUDA session. The model gave 11 more correct answers and 39 more incorrect answers. Date checks include memorized entities. First-action checks exclude missing initial labels.

For grammar, two additional epochs trained the entire expanded reader on 56,800 pairs each. The extra capacity is in the initial reasoning state. Distinct generated pairs stayed at 146/152 and previous event pairs stayed at 1,280/1,280. Handwritten pairs fell from 13/24 to 11/24. SciTail increased from 1,334 to 1,357 of 2,126, below the general reader's 1,489.

## Local commands

Run from the project root with the original private bundle, local data caches and grammar checkpoint available. Training restarts from the original checkpoints and replaces the expanded files.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
& $py -m train.expanded --steps 60
& $py -m train.event_bridge --grammar5m
& $py -m scripts.grammar_check
& $py -m scripts.ask "Who built the bridge?" --context "Mira built the bridge in June." --bundle train/runs/private/expanded.pt
& $py -m scripts.meaning_qa --events grammar5m --claim "Is the sentence grammatical?" --evidence "one pilot beside two bakers is waiting."
& $py -m pytest tests -q
```
