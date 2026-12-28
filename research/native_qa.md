# Offline knowledge acquisition and question answering

## Outcome

The native route reached 19 exact answers on 65 attempts across 340 English MKQA questions in wider mode. The conservative setting answered 13 and matched eight. Neither route loads an external pretrained model. The existing default assistant and its checkpoints are unchanged.

| Route | Exact / 340 | Attempts | Exact per attempt |
|---|---:|---:|---:|
| Earlier natural checkpoint | 13 | 52 | 25.0% |
| Earlier external reader with post-hoc guard, replay only | 18 | 66 | 27.3% |
| First native policy with structured routing | 4 | 10 | 40.0% |
| Native source voting | 8 | 13 | 61.5% |
| Native source voting, wider | 19 | 65 | 29.2% |

This reporting set has informed several rounds of development. The [paired comparison](../scripts/native_comparison.py) found eight retained hits, 11 gains, five losses and 316 questions missed by both the original natural route and the wider native route. The latter produced 46 nonmatches and 275 abstentions. It answered more often than the earlier natural system. One extra exact answer relative to the previous [external-reader experiment](plateau.md) is weak evidence. Neither comparison isolates a single architectural change.

## What runs locally

The route uses the project's [recurrent span reader](../model_core/reader.py) previously trained on local reading examples and updated by [span rewards](../train/span_policy.py). A randomly initialized retriever and two answer selectors were trained on the RTX 3050 Laptop GPU. CPU code builds SQLite databases, searches them and checks provenance. No DistilBERT weights, outputs, teacher labels, external embeddings, vision checkpoint or online service enter native training or inference. The optional comparison script reads prior decisions only for reporting. Wikipedia and DBpedia are external data sources stored locally. The route cannot discover facts outside those snapshots.

## 1. Identify the requested information

[Question analysis](../model_core/article_search.py) recognizes nine relation families plus an open category and extracts anchor terms and alternative cues. An independently trained five-way head estimates the form of the requested answer, distinguishing four-digit years, other numbers, title case, other initial capitals and remaining text. These are noisy shape labels. The head predicted 522 of 850 held-out forms correctly. The parser handles a limited English vocabulary and the learner uses hashed tokens. It cannot fully resolve paraphrases or negation.

## 2. Detect missing or conflicting evidence

The [claim importer](../data_pipeline/native_facts.py) reads four checksum-verified November 2023 Wikipedia files. It requires title-aligned clauses and retains competing claims, dates, source URLs and excerpts. The first run recorded 39,551 rows. A 2033 death in a 2023 snapshot exposed a bad biography. Rejecting dates beyond the snapshot removed the two derived rows. The final 39,549 records include 25,292 birth years, 11,932 death years, 1,303 director and 528 written-by statements.

The [claim audit](../scripts/native_claims.py) compared distinct claims for mapped properties against exact subject identities in historical DBpedia. Of these, 16,963 matched at least one existing value, 699 differed and 20,966 had no corresponding value. The counts omit unmapped properties and collapse duplicate statements. Agreement between related sources does not independently verify a fact. A missing typed field on a one-step question can trigger passage search. A failed two-step chain returns the unresolved subject and field. Competing results stop the chain. For unstructured questions the trained null option represents insufficient evidence.

## 3. Generate alternative searches

The first query combines up to six long anchor terms. A second query combines the strongest three anchors with role-specific alternatives, or relaxes the conjunction for long open questions. These deterministic queries use parameterized FTS5 searches with up to seven articles each. Learned semantic scoring reranks windows after retrieval. This is bounded query expansion, with no learned free-form query generator.

The [retriever](../train/native_search.py) trained for five epochs over 79,177 question and local support-window pairs from training-partition SQuAD articles. It uses 96-dimensional shared word embeddings, a learned query projection, 20% random query-term removal, in-batch negatives and answer-form prediction. Several questions can share a supporting sentence, introducing false negatives. Final in-batch training hits were 75,758. This training figure is not a test score.

| Held-out supporting paragraph selection | First / 850 | Top five / 850 |
|---|---:|---:|
| Lexical | 608 | 778 |
| Learned similarity | 277 | 503 |
| Combined | 641 | 788 |

The [controlled test](../scripts/native_retrieval_eval.py) grouped up to eight held-out articles, using one question per paragraph. The correct paragraph was in each pool. The learned scorer alone lagged lexical search. In full-library MKQA, lexical top-eight windows contained references for 72 questions versus 68 with hybrid ranking. The final policy reads their union. Across that union, initial article hits covered 67 questions, alternative-only articles covered 18 and the union covered 72. Five were unique additions. This compares provenance within retained windows, not a rerun with expansion disabled.

## 4. Read full articles

The [article builder](../data_pipeline/full_articles.py) indexed 710,654 complete records from Simple English and the three available English shards. The full-text database occupies 3,015,397,376 bytes. Previously the English index retained up to three opening chunks per article. The new route scans paragraphs throughout each selected article, keeps up to six windows per article and uses overlapping 800-character windows on long lines. It reads the union of two top-eight rankings. This does not guarantee every paragraph reaches the reader.

Of 19 wider matches, eight came from offsets beyond character 2,000. The original and new passage pools differ. On the new wider route, the [source verifier](../scripts/native_transfer.py) checked all 63 MKQA and three first-transfer passage answers against the original article text. Exact source alignment cannot establish that a clause answers the requested question.

## 5. Construct and verify intermediate steps

The [planner](../model_core/native_paths.py) maps supported forms to one or two typed fields. The second hop requires the precise intermediate identity. Missing objects, cycles and conflicting values block execution. A live question about the director of 10,000 BC (film) resolved Roland Emmerich and then 1955. Both steps returned an article excerpt and a DBpedia statement.

Among 1,828 generated author and director birth-year probes, 831 produced unique paths, 590 stopped on a missing link and 407 on competing claims. Forty paths had at least two evidence records for each step. These probes were generated from the acquired database and measure path completion only. In wider MKQA evaluation two structured answers were returned, one exact. Structured routing added no exact hits over the same voting policy alone.

## 6. Learn from successful and failed trajectories

[Trace collection](../scripts/native_traces.py) ran question-only retrieval and recurrent extraction before attaching labels. The training subset contained 900 English MKQA questions, with 319 separate development questions. No test labels entered optimization. The first selector trained on 133 trajectories containing a normalized matching candidate and used the others as null examples. Three seeds ran for 180 steps each. Development chose seed 139 at 0.56. Only four of ten attempts matched on MKQA.

[Source voting](../model_core/native_votes.py) combined both ranked lists with title overlap, local role cues, candidate shape, recurrent agreement, source counts and lexical features. The union provided 137 positive training trajectories. A regularized linear head trained against a null score for 400 steps. Development selected the checkpoint and threshold by five times exact hits minus attempts, breaking ties by hits. This trains final decisions from trajectory features. It does not train the full sequence of search actions jointly.

The 0.63 threshold scored 5/12 on development. After observing low coverage, a separate wider experiment targeted the original attempt rate of 52/340 using only development scores. The threshold of approximately 0.212 produced 8/49 on development. It trades precision for more answers. On MKQA the union contained a literal answer among eligible candidates on 52 questions. The voter ranked 24 correctly before abstention and retained 19 in wider mode. Missing evidence and incorrect ranking remain substantial bottlenecks.

## 7. Transfer to unfamiliar questions

Both evaluations withheld the supplied SQuAD passage and used only the local indexes. The first sampled 128 questions from SQuAD development. The second sampled 96 from 645 eligible questions after excluding articles used by the first sample and training article titles. These samples are separate from one another but were not screened against every historic PCA evaluation.

| Sample | Lexical / hybrid reference coverage | Conservative exact / attempts | Wider exact / attempts |
|---|---:|---:|---:|
| 128 questions | 29 / 28 | 0 / 0 | 1 / 3 |
| 96 disjoint-article questions | 22 / 21 | 0 / 0 | 1 / 4 |

On the first transfer set the negation guard suppressed one otherwise exact answer. Transfer is weak. A useful next experiment would train against unrelated articles and hard negatives from new domains, then freeze both retrieval and acceptance before a prospective evaluation.

## Reproduction

Run from the project root with the existing PCA CUDA environment. Required local inputs are the four Wikipedia parquet files, typed and dated DBpedia indexes, local reading and MKQA data, SentencePiece model, SQuAD development file and PCA span_policy.pt. The native commands do not fetch missing inputs. Generated databases, checkpoints and traces stay under ignored train/runs. Space is needed for a temporary second copy when rebuilding the full index.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
& $py -m data_pipeline.full_articles
& $py -m data_pipeline.native_facts
& $py -m scripts.native_claims
& $py -m train.native_search
& $py -m scripts.native_retrieval_eval
& $py -m scripts.native_traces
& $py -m train.native_policy
& $py -m train.native_votes
& $py -m scripts.native_budget
& $py -m scripts.native_qa --audit --first-policy
& $py -m scripts.native_qa --audit --wider
& $py -m scripts.native_transfer
& $py -m scripts.native_qa "What year was the director of 10,000 BC (film) born?"
& $py -m scripts.native_qa --wider "when did abba win the eurovision song contest"
& $py -m pytest -q -p no:cacheprovider
```

Optional paired reporting requires the historical baseline-mkqa.jsonl file and runs with `python -m scripts.native_comparison`. The final local test suite passed 216 tests with two existing deprecation warnings. The new route is experimental. Keep the historical model for comparisons and check the cited passages before relying on an answer.
