# Breaking down the 13/340 plateau

December 28, 2026. The parent is the [natural checkpoint](natural.md) at 769dff4. Experiments ran locally using CPU graph ranking and the RTX 3050 Laptop GPU for neural reader and video runs. All checkpoints, text caches, private examples and predictions remain under ignored train/runs. No default routing or parent weights changed.

## Why the old system stopped improving

The [baseline](../scripts/plateau.py) reproduced 13 exact answers from 52 attempts. Of 288 abstentions, 159 reported no reliable winner, 96 insufficient or competing evidence, 15 no eligible evidence and 18 other reasons. All 13 successes had a matching candidate in the full cached search. The diagnostic below compares the complete cached passage pool to the live decisions, which can stop earlier or take structured routes.

| Where the reference disappears | Questions | Interpretation |
|---|---:|---|
| No normalized substring in any cached passage | 241 | More reranking of these spans cannot recover the literal answer |
| Substring present, absent from the top five PCA proposals per passage | 23 | Reader or answer-boundary failure |
| Proposed but filtered | 1 | Lost at eligibility |
| Final candidate available, live model abstained | 51 | Search, routing or selection failure |
| Final candidate available, live answer differed | 11 | Wrong selection or override |
| Exact match | 13 | Baseline successes |

Normalization folds case and Unicode, trims whitespace and removes trailing question marks. A substring can be incidental. Aliases, lists, alternative dates and valid paraphrases can also fail exact scoring. These counts diagnose the available evidence, not factual correctness. The [coverage probe](../scripts/coverage_probe.py) dropped interior query terms to relax the strict conjunction. Reading 822 extra abstracts added four substring matches. Before the echo fix, the retry moved from 16/68 to 16/71 exact per attempt. This expansion stays out of inference.

## Language understanding, independent QA and shared evidence

A frozen [DistilBERT extractive reader](https://huggingface.co/distilbert/distilbert-base-cased-distilled-squad/tree/564e9b582944a57a3e586bbb98fd6f0a4118db7f) reads local text and proposes up to two spans per passage. Its 320-token window can truncate evidence. The [comparison network](../model_core/evidence_loop.py) pools normalized answers and uses source support, lexical overlap, confidence, answer form and PCA agreement. It learns to score each candidate against a null option. Only this network was trained for this experiment. The external reader brings prior language and SQuAD supervision. Neither reader receives benchmark answers when extracting spans.

The second reader proposed normalized references on 72 questions, 67 literally. PCA already proposed 76 normalized references. The extra value comes from complementary rankings. Masking PCA agreement at inference changed the selected network from 17/48 to 5/16 exact per attempt. Top-ranked hits actually rose from 30 to 32. This ablation mainly shows sensitivity to calibration. It does not establish end-to-end transfer.

| MKQA route | Exact / 340 | Attempts | Exact per attempt | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Natural baseline | 13 | 52 | 25.0% | 0 | 0 |
| Live retry on abstentions | 16 | 68 | 23.5% | 3 | 0 |
| Also review prior passage answers | 17 | 68 | 25.0% | 5 | 1 |
| Retry with echo guard, replay | 16 | 66 | 24.2% | 3 | 0 |
| Review with echo guard, replay | 18 | 66 | 27.3% | 5 | 0 |

Review changed seven previous answers before the guard. It corrected two author questions but replaced an actor with the character in the prompt. The earlier single-word check missed multiword echoes. A contiguous token check now retains the previous decision when a proposed answer repeats a phrase in the question. This can reject legitimate answers. The [audit](../scripts/reader_audit.py) checked every paired source span and replayed the last decision only. The guard was informed by the reporting set. The 18/340 outcome is exploratory and still leaves 48 nonmatches and 274 abstentions.

On 128 SQuAD questions excluding the earlier 128 transfer prompts, with passages withheld, exact answers moved from 1/5 attempts to 2/6. A further 64 questions excluded both earlier samples. Live review scored 1/3 attempts against the parent's 1/2. The samples share a dataset and may share articles. They cannot establish broad generalization.

## Multi-step reasoning

[Bounded graph search](../model_core/path_search.py) considers parenthesized name variants, explores both directions, keeps up to 513 rows per direction and prioritizes smaller neighborhoods and lexical matches under a 16-intermediate budget per anchor. Truncation makes uniqueness unsafe. This is a program-ranking experiment only. It cannot certify a final endpoint.

Training used 340 filtered LC-QuAD questions, 335 with proposals, 65,193 programs, and four out-of-fold cue tables. The 85 development questions set the threshold to 0.60. The same filtered 110 test questions yielded the following.

| Path length | Reachable | Top match | Correct / accepted |
|---|---:|---:|---:|
| One | 66/81 | 52/81 | 47/57 |
| Two | 14/29 | 7/29 | 4/6 |
| Total | 80/110 | 59/110 | 51/63 |

Earlier totals were 70 reachable, 54 top matches and 40/44 accepted matches. Two-hop reachability doubled from seven and accepted matches rose from one to four. Overall accepted precision fell from 90.9% to 81.0%. Only 110 of 1,000 test questions met the original filter. Neither the 70% program target nor the 40% two-hop target has been reached.

## Repeated reasoning and autonomous updates

[Training](../train/evidence_loop.py) used 1,600 training questions and 319 development questions. The null option has a fixed zero logit. Training triples the loss weight on questions with a matching candidate. Development maximized four times exact hits minus attempts. Two updates feed a probability-weighted summary back into each candidate. The direct control bypasses these updates. Both used 100 full-batch steps. Compute and active parameter counts differ.

| Seed | Direct exact / attempted | Two updates | Direct top hits | Two-update top hits |
|---|---:|---:|---:|---:|
| 17 | 19/75 | 17/55 | 31 | 33 |
| 31 | 13/40 | 17/48 | 32 | 30 |
| 53 | 15/44 | 18/55 | 31 | 29 |

Development selected seed 31, two updates and threshold 0.42 before the test comparison. These are standalone cached scores. The small inconsistent differences provide no firm evidence for a general benefit from extra reasoning.

[Self-training](../train/self_label.py) withheld labels on alternating training rows. The initial network trained on 800. Pseudo-labels required a score of at least .45 plus PCA agreement or two source URLs. Replaying the original 800 for 40 updates served as the control.

| Seed | Correct normalized pseudo-labels | Parent exact | Replay exact | Replay plus pseudo-labels | Old top hits before / after pseudo-labels |
|---|---:|---:|---:|---:|---:|
| 17 | 59/126 | 19 | 10 | 20 | 101/100 |
| 31 | 47/114 | 17 | 11 | 17 | 100/100 |
| 53 | 54/125 | 18 | 12 | 17 | 102/100 |

Total test hits across seeds tied the parent. The parent threshold stayed fixed, so falling attempt counts affect replay scores. Fewer than half the proposed labels matched. No automatic updates were promoted.

## Video generation

The [isolated trial](../train/temporal_detail.py) reset the parent before each 240-step run and reused the same sampled clips. Only video queries and the video head could change. Evaluation used ten held clips.

| Objective | Frame MAE | Mean motion | Pooled motion error | Internal generated action hits |
|---|---:|---:|---:|---:|
| Parent | .06333 | .00596 | .02347 | 10 |
| Pixels | .06275 | .00618 | .02339 | 2 |
| Pixels and motion | .06302 | .01287 | .02169 | 2 |
| Also retain action identity | .06322 | .01100 | .02223 | 10 |

Real motion averaged .02865. The internal action classifier is part of the last loss. An independent real-frame motion probe fell from 2/10 to 1/10 on generated clips and scored 3/10 on real clips. Extra motion has not established better video quality. Keep detail_trial.pt separate.

## Reproduction

Use the prepared [natural](natural.md) data, private checkpoints, arbitration caches, CUDA environment and existing SQuAD development file. The optional model download is pinned by revision and SHA-256. Dependency installation below assumes the existing PCA environment with its PyTorch and data packages. The hidden directory keeps optional packages out of pytest collection. No question text is sent to the model host.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
$env:PYTHONPATH = 'train/runs/.reader_deps'
& $py -m pip install --target $env:PYTHONPATH --no-deps transformers==4.52.4 tokenizers==0.21.4 safetensors==0.5.3 huggingface-hub==0.33.4 regex pyyaml tqdm colorama
& $py -m data_pipeline.second_reader
& $py -m scripts.plateau
& $py -m scripts.expert_cache
& $py -m train.evidence_loop
& $py -m scripts.paired_reader --evaluate
& $py -m scripts.review_reader
& $py -m scripts.reader_audit
& $py -m scripts.unseen_reader
& $py -m scripts.coverage_probe
& $py -m train.path_search
& $py -m train.self_label
& $py -m train.temporal_detail
& $py -c "from scripts.video_transfer import run,Path; run(Path('train/runs'),['natural','detail_trial'])"
& $py -m pytest -q -p no:cacheprovider
```

Current code includes the echo guard. To reproduce the original unguarded reader calls use the scripts at commit 916e15d. Rebuild paired predictions whenever the baseline, reader, indices or thresholds change. Review reuses the retry records for abstentions. The coverage probe operates directly on cached proposals and does not apply the final echo guard.

For one question after setup, run the following. I verified that this example returned Lynley Dodd with the supporting clause and retained the original prediction of New Zealand in the audit field.

```powershell
& $py -m scripts.review_reader "Who wrote the Hairy Maclary series of books?"
```

The final project suite passed 203 tests with two existing deprecation warnings. The largest unresolved issue remains obtaining evidence that actually contains the answer. Before another training cycle, separate alias and date-format mismatches from missing articles, missing body text and failed retrieval on a new question set. Track exact coverage and wrong answers together.
