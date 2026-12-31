# Native evidence verification and unfamiliar questions

January 1, 2027. The parent is [discovery search](discovery_search.md) at d1a6fb1. These commands are experimental and leave the original route intact. All three neural models were initialized locally and trained on the RTX 3050. No external pretrained model, teacher output, hosted inference or external embedding was used. Wikipedia, DBpedia, SQuAD and MKQA are local historical sources. The new external material was the [WebQuestions dataset at a pinned revision](https://huggingface.co/datasets/stanfordnlp/web_questions/tree/0e473cbe21d1e91ec18da343644498be6a3f5454).

## Decision

Keep both verification modes opt-in. More exact answers on the reused MKQA set came with lower precision. Generalization remains weak. Counts below are literal matches against any supplied reference, followed by attempts. For list questions a single matching member counts, so these are not official WebQuestions scores. A nonmatch is not necessarily a factual error.

| Reporting sample | Parent | Workspace | Strict, after negation correction |
|---|---:|---:|---:|
| English MKQA, 340 | 21 / 75 | 22 / 84 | 19 / 66 |
| SQuAD without supplied passages, 128 | 1 / 3 | 1 / 5 | 0 / 1 |
| WebQuestions first 160 | 7 / 27 | 7 / 42 | 6 / 33 |
| WebQuestions second 160 | 6 / 24 | 7 / 30 | 6 / 22 |

On MKQA the workspace gained four exact answers and lost three. Precision fell from 28.0% to 26.2%. On the first WebQuestions set it gained two and lost two. On the second it gained one and lost none. Combining the two new sets gives 13/51 for the parent and 14/72 for the workspace. Those small changes do not establish a reliable improvement. Strict mode preserved six total hits on the second sample, with one gain and one loss.

## How the evaluation was separated

The [partitioner](../data_pipeline/web_holdout.py) verified both downloaded parquet files with SHA-256, removed normalized overlaps with four prior native QA splits, and reserved subjects using Freebase URL keys. It assigned 3,435 questions to training and 342 to development. The first 160 test subjects were frozen before training. The [parent run](../scripts/web_parent.py) passed only the questions to inference. The test labels did not enter optimization. The development metric combined the 342 WebQuestions and 319 MKQA examples. It maximized five times exact matches minus attempts and three times lost matches, selecting .15 for passage scores and .70 for inferred roles. Development went from 24/111 to 41/134. Development was reused for question model selection.

After the first transfer result, [another 160](../scripts/verification_holdout.py) were reserved with no shared WebQuestions subjects, also excluding the titles of mined training clauses. Both sets can still mention entities present in the underlying snapshots, reader training or graph. This is question and subject separation within the named splits. The first set informed strict mode. Before the final negation correction, strict scored 6/31 and 6/21 on the two WebQuestions samples, 18/65 on MKQA and 0/1 on SQuAD. The correction followed inspection of a reused MKQA example, so the post-correction comparisons are exploratory.

## Seven changes

### 1. Extract relations from text

[Mining](../data_pipeline/relation_windows.py) scanned 54,308 subject keys and paired exact graph objects with mentions in unambiguous local abstracts. Ambiguous property labels were skipped. Unmatched names supplied weak negative examples. A [bidirectional GRU](../model_core/claim_encoder.py) reads masked mention windows, trained on 18,122 windows, selected on 3,548, and evaluated on 3,362. It predicted the recorded role for 2,465 (73.3%), compared with 1,451 for the most common class. Graph alignment is noisy. This measures classification at supplied spans, not end-to-end extraction from arbitrary prose. The free-text extractor proposes capitalized names and is most useful on English prose. A live synthetic sentence about a film directed by Ada Gray produced the director label and an exact span.

A second GRU predicts a question role and subject tokens. One exact graph predicate matching the training answer provides a weak label. Other cases count as unknown. On development, 260 of 342 roles matched, including 32 of 47 positive roles. Only 195 full subject masks matched. Predicting unknown everywhere would match 295 roles but recover zero positives. Inferred relationships alone were unreliable on new subjects.

### 2. Verify across documents

The [workspace](../model_core/proof_workspace.py) groups candidate spans, validates offsets, scores local context, and includes the strongest additional votes. An overlapping fragment from the same URL or a repeated normalized clause cannot independently increase the source count. Search candidates come from the union of all three existing retrieval actions and additional synthesized searches. This costs more than the parent's selective inference. The comparison measures the complete pipeline, not a matched-compute ablation.

### 3. Address disagreement

The [decision layer](../model_core/verified_discovery.py) abstains on competing typed links, broken identities, unsupported hops, strong graph-versus-text disagreement and close passage rivals. Strict mode [checks subject alignment and distinct witnesses](../model_core/corroboration.py), treating a DBpedia resource and its English Wikipedia counterpart as one origin. New passage answers need two distinct witnesses. Overlap does not guarantee entailment, and shared upstream facts may survive deduplication.

A live check initially withheld Lynley Dodd because a sentence denied that the author had specified the dog's breed. The revised guard checks the requested predicate within the negative clause when the role is recognized. A negative sentence still cannot supply a positive vote. The corrected route cited three relevant passages for the author, including a direct attribution in the Hairy Maclary article. Unrecognized roles retain a broad negation guard. Conflicting claims are withheld rather than silently resolved by majority.

### 4. Learn intermediate reasoning steps

[Training](../train/proof_workspace.py) used 892 nonempty native candidate groups and 300 completed director-to-birth-year paths. Two steps per path each produced a valid-versus-corrupted choice and a corrupted-only control, adding 1,200 training items. Ten epochs trained ranking, per-candidate verification and answerability jointly. Corruptions removed the proposed value from the evidence match. These are easy negatives. A high score is not a calibrated probability that a real-world claim is true.

### 5. Generate search queries

The [query composer](../model_core/query_synthesis.py) combines inferred subject words with previously absent terms chosen from a 2,564-key translation table learned from SQuAD training contexts around answers. Each input produces at most two new local FTS conjunctions. The grammar and budget are bounded. This goes beyond a fixed role synonym list but does not generate unrestricted prose. It produced new queries for 316/340 MKQA, 111/128 SQuAD and 132/160 and 131/160 WebQuestions prompts. Additional retrieved windows contained reference strings previously missing on two, two, four and zero questions respectively. The baseline for this diagnostic includes all three earlier action pools. Reference presence alone cannot establish support.

### 6. Integrate compiled reasoning into PCA

The adapter projects 42 evidence signals into the existing PCA Deliberation architecture. Three recurrent rounds score competing spans and review completed compiler steps before release. A four-step live question successfully followed 3 Needles through its director, birthplace and country to Washington, D.C. The graph executor still constructs and joins the steps. The workspace reviews those steps with a separately trained instance of the central module. This is not joint retraining of the multimodal backbone or compiler.

### 7. Test unfamiliar domains

The [paired audit](../scripts/verify_answers.py) uses frozen native evidence and the same questions for both policies. In particular, the two unseen-subject sets expose how poorly the large development improvement transfers. The most useful next experiment is to train on hard negatives that contain both correct entities but express a different relationship, using a new independently labeled entailment set.

## Reproduction

Start with the native and discovery checkpoints and matching retrieval caches. Only the first step downloads new public data if absent. All new learned weights, source text, caches and predictions remain ignored under train/runs/native. Do not regenerate parent traces with a different native checkpoint without regenerating downstream caches.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
& $py -m data_pipeline.web_holdout
& $py -m scripts.web_parent
& $py -m data_pipeline.relation_windows
& $py -m train.claim_encoder
& $py -m scripts.synthesis_cache
& $py -m train.proof_workspace
& $py -m scripts.verify_answers --fit
& $py -m scripts.verify_answers --audit
& $py -m scripts.verification_holdout
& $py -m scripts.verify_answers --audit --final
& $py -m scripts.proof_probe
& $py -m scripts.verify_answers --strict --question "Who wrote the Hairy Maclary series of books?"
& $py -m pytest -q -p no:cacheprovider
```

The local suite passed 239 tests with two existing deprecation warnings. The additional tests exercise role masking, duplicates, ambiguous attribution, source integrity, disagreement, denial scope and invalid intermediate bindings.
