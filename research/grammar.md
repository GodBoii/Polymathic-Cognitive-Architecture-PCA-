# Grammar and event reasoning

The local multitask PCA checkpoint in `train/runs/private/pca.pt` contains 33,992,870 model parameters. The [semantic reader](semantic_loop.md) is a separate network. Its original and event variants each contain 1,649,620 parameters. The grammar variant has 1,821,908, an increase of 172,288 (10.44%). These counts use `sum(p.numel() for p in model.parameters())` and exclude buffers, optimizer state and knowledge indexes.

## What changed

Two residual convolutions of width seven expand the 64-channel local representation to 192 channels and project it back before claim alignment. The final projection starts at zero so the expanded network initially matches the parent. All weights then train together. The recurrent reader still uses three passes. The grammar model scores a claim against a short passage. It does not generate or correct sentences.

The final run starts from `varied.pt` and trains locally on the RTX 3050 for six epochs with AdamW at 0.00065. Each epoch includes 28,000 prior event pairs, 14,400 grammar and ordering pairs and 14,400 additional variations. Every pair has one supported and one unsupported example. For agreement the claim is always “Is the sentence grammatical?” and the evidence is the sentence being judged. All new training examples come from [local generators](../data_pipeline/grammar.py).

The initial run with partial replay scored 1,022/1,152 on the grammar contrasts but lost 89 of 1,280 earlier event pairs. The second run used full replay and more varied examples. It solved all grammar contrasts but rejected both sides of all 160 precedence pairs. The final run adds causal modifiers and timing distractors. Each run restarted from the same parent. The contrast sets and prose probes were inspected during development. They are diagnostics, and gains cannot be attributed to parameter count alone.

## Final comparison

| Correct pairs | Varied parent | Grammar |
|---|---:|---:|
| Relative clauses | 0/192 | 192/192 |
| Passive voice | 111/192 | 192/192 |
| Negation | 0/192 | 129/192 |
| Recipient identity | 90/192 | 192/192 |
| Subject–verb agreement | 0/192 | 192/192 |
| Two-step ordering | 20/192 | 192/192 |
| Distinct generated grammar pairs | 17/152 | 146/152 |
| Earlier event suite | 1,280/1,280 | 1,280/1,280 |
| Three handwritten sets combined | 6/24 | 13/24 |

The new model ranked the better passage first on all 152 distinct generated pairs and 17 of 24 handwritten pairs. Six distinct negation pairs failed the threshold test. Handwritten results include the previous eight pairs, eight written for the first run and eight written during the second run. The last group scored 3/8, up from 1/8.

On the reused SciTail test split, the general reader scored 1,489/2,126, the varied event reader 1,452/2,126 and the grammar reader 1,334/2,126. Balanced accuracies were 68.88%, 62.35% and 59.63% respectively. Only the event routes apply name and year binding. This comparison measures each inference path as used. Generalization to ordinary scientific statements declined. Keep the grammar reader opt-in and retain the original QA weights.

## Reproduce

First prepare the [semantic checkpoints and SciTail cache](semantic_loop.md#reproduction), including `varied.pt`. Run from the repository root. Training replaces only the local grammar checkpoint. GPU results can vary.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
& $py -m train.event_bridge --grammar
& $py -m scripts.grammar_check
& $py -m scripts.meaning_qa --events grammar --claim "Is the sentence grammatical?" --evidence "one pilot beside two bakers is waiting."
& $py -m pytest tests -q
```

## Interpretation

Both predictions must fall on the correct side of the inherited 0.33 support threshold for a pair to count. Ranking only requires the supported passage to score higher. The generated evaluation changes vocabulary and modifiers while keeping familiar sentence structures. Name binding and repeated sampling reduce 1,152 grammar cases to 152 distinct pairs. Capitalized words can be mistaken for names. The order task can also be solved using local word positions, so it cannot by itself demonstrate general multi-step reasoning.
