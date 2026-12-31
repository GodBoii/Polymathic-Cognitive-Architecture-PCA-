# Evidence recovery and learned program construction

The parent is [native QA](native_qa.md) at 09095c1. The new discovery command runs offline. It uses the local PCA retriever, recurrent span reader and source voter. Both new networks started with random weights and trained on the local RTX 3050. No external pretrained model, teacher predictions or hosted inference service was used. Historical Wikipedia and DBpedia data remain the knowledge sources. The original commands and checkpoints are unchanged.

## Where search helps

| Questions | Native wider exact / attempts | With discovery exact / attempts | Retries |
|---|---:|---:|---:|
| MKQA development, 319 | 8 / 49 | 12 / 57 | 263 |
| MKQA reporting, 340 | 19 / 65 | 21 / 75 | 271 |
| SQuAD without passages, 128 | 1 / 3 | 1 / 3 | 122 |
| Separate SQuAD articles, 96 | 1 / 4 | 1 / 5 | 91 |

The 340-question exact rate rose from 5.59% to 6.18%. Precision among attempted answers fell from 29.23% to 28.00%. No previous exact match was lost on those 340. Only two of ten additional answers matched. These reporting splits have been reused. The last two samples are disjoint by article from one another and were previously evaluated by the parent. The results do not demonstrate general transfer.

The [live reproduction](../scripts/discovery_transfer.py) reran both gains without supplying answers. The search found Jules Verne in an abstract about a video game adapted from Around the World in Eighty Days. The abstract explicitly credits the author. For Hairy Maclary it returned Lynley Dodd after adding evidence, but the highest-scoring pointer was a section heading about the author's books on another page. The name matched the reference. That excerpt alone does not verify authorship of the series. The agent should eventually verify the requested relationship across the supporting passages before accepting a span.

## Detecting gaps and changing queries

The [cache builder](../scripts/retry_cache.py) reuses initial native trajectories and records three potential new searches for each question, independent of its label. The [search engine](../model_core/rediscovery.py) looks for exact title phrases and unique redirects, relaxes conjunctions using observed anchor frequencies and missing modifiers, or looks up up to two capitalized candidate names as bridge entities. Each action can introduce up to five abstracts. Merging deduplicates passage text and remaps span indices.

The [controller](../model_core/retry_policy.py) takes 18 observations including coverage, missing anchors, candidate concentration, question role, cue matches, semantic proximity and the native voter's confidence. It learned four sigmoid outputs from 900 training trajectories over 100 full-batch updates. One predicts absence of a normalized reference string from all initial windows. The other three estimate a new reference occurrence from each action. A string occurrence is a proxy for useful evidence, susceptible to aliases and incidental mentions. Of 707 training questions missing that string, title, relaxed and bridge searches found it on 54, 63 and one respectively, with overlap. The bridge action has little training support.

At inference no reference is available. After an initial wider abstention the controller skips low estimated gaps below .35 and ranks available actions. It attempts up to two, skipping a second below .025 estimated gain. It rescans candidate support after each operation and stops on an accepted answer. Search order is predicted from the initial state. Query operators are programmed, and the network selects among them. It does not synthesize unrestricted queries. The new answer threshold of .50 maximized five times exact gains minus added attempts on development.

| Gap detection, lower Brier score is better | Learned | Constant training prior |
|---|---:|---:|
| Development | .14782 | .15699 |
| MKQA reporting | .13514 | .16693 |
| SQuAD 128 | .17541 | .17538 |

On MKQA 268 of 340 lacked an initial reference occurrence. The 271 retries used 530 operations and added 2,454 passages. The controller chose relaxed search first 218 times and title search first 53 times. The first choice found new reference text on 15 questions, tying always using relaxed search. Both steps together recovered 19, all that any of the three cached actions could recover among retried questions. Fixed title, relaxed and bridge actions alone yielded 13, 15 and three new occurrences and produced 1/7, 1/6 and 0/11 additional exact answers per attempt. The two-action result used more computation. Learned ordering has no demonstrated advantage over a fixed order at equal cost. On SQuAD 128 the policy added 918 passages and 12 new reference occurrences without a single new exact answer.

## Constructing unfamiliar programs

The [bidirectional GRU compiler](../model_core/program_induction.py) predicts a field or skip at each token. A deterministic decoder reverses the tagged fields to get execution order. It masks the final entity, supports quoted names containing “of”, checks confidence and field count, and rejects unknown prefix words, several unsupported operators and chains longer than four. [Training](../train/program_induction.py) generated 4,008 phrases for 334 distinct one- and two-field programs with 18 fields. Eight ordered pairs were explicitly withheld. Six epochs ran at batch size 96. The model decoded all eight held pairs, 256 triples and 256 four-step paths correctly. Each longer path contained a withheld pair. This measures syntax within the same generated grammar, including programs whose field types make little semantic sense. Natural phrasing beyond the vocabulary remains unsupported.

The [executor](../model_core/discovery.py) follows exact intermediate identities and stops on conflicting values, missing steps or cycles. When a mapped link is absent it tries a matching historical abstract, applies the local positive-clause extractor and returns the new evidence with the path. No unverified claim is promoted into the persistent graph.

| Generated questions from 1,302 acquired film titles | Original complete | After archive lookup | Missing | Competing | Cycle | Rejected or different |
|---|---:|---:|---:|---:|---:|---:|
| Director then birth year | 603 | 607 | 358 | 299 | 0 | 38 |
| Director, birthplace, country | 139 | 139 | 468 | 657 | 0 | 38 |
| Director, birthplace, country, capital | 120 | 120 | 475 | 659 | 10 | 38 |

These are [unique recorded paths](../scripts/program_execution.py), not independently verified answers. A live four-step query returned 3 Needles → Thom Fitzgerald → New Rochelle, New York → United States → Washington, D.C. No compiled program fired on the 340 MKQA questions. Their gains came from retrieval. The main remaining problems are ambiguity, relation verification and sparse coverage of natural language.

## Reproduction

Start with the local [native artifacts](native_qa.md), original train/dev/test/transfer JSONL traces, historical abstracts.sqlite, aliases.sqlite and matching recheck.sqlite from the [evidence review pipeline](answer_review.md). The native inputs and reader must match the saved traces. Regenerate retry caches after changing the retrieval code, source indexes or native weights. All generated data and weights stay under ignored train/runs/native.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
& $py -m scripts.retry_cache
& $py -m train.retry_policy
& $py -m train.program_induction
& $py -m scripts.program_execution
& $py -m scripts.discover_answer --audit
& $py -m scripts.discovery_transfer
& $py -m scripts.discover_answer 'What is the capital city of the country of the birthplace of the director of 3 Needles?'
& $py -m scripts.discover_answer 'who wrote the book around the world in 80 days'
& $py -m pytest -q -p no:cacheprovider
```

The reporting audit replays cached retrieval and verifies passage offsets. The transfer command runs live. The local test suite passed 224 tests with two existing deprecation warnings.
