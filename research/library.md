# Why question-only inference fails

The default [contrast model](contrast.md) has access to exact stored questions
and training articles. It declines missing evidence. Its generative recall
decoder is available only as an explicit unverified comparison. The earlier
zero score therefore measures coverage and decision policy as well as reading.
[Measurements](library_results.jsonl) use the English MKQA partition.

## Where answers disappear

1. The training and test questions were intentionally split by underlying
   question. None of the 340 test queries hit an exact stored query or a
   supported structured reference pattern. The nearest-question list is
   advisory and never supplies answer labels.
2. The original search required up to twelve terms to occur together in
   one of 17,066 article passages. It supplied a passage 19 times. Only
   three passages contained the literal reference as a substring. Fourteen
   candidates were rejected and none of the five emitted matched.
3. The optional local library indexes 517,299 chunks from 241,787 source
   records in [Wikimedia's November 2023 Simple English Wikipedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia).
   The local copy retains article URLs and is segmented, normalized and indexed
   using SQLite FTS5. See [Wikimedia's terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use)
   for attribution and reuse. The download is SHA-256 checked.
4. Search uses stemmed full queries, adjacent term pairs and title matches.
   Among up to six results per query, 336 questions retrieved a result,
   293 had a passage clearing the overlap filter and 77 had a literal
   reference substring somewhere in the retrieved results. A substring
   can be coincidental, especially for numbers. Reference absence can
   also miss aliases and alternative formats.
5. Even before cross-document selection, the existing reader proposed
   the exact answer somewhere for just 16 questions. This sets an upper
   bound of 4.7% exact on this particular extractive path for these results.
   The reader was trained on answerable passages. Retrieval often returns
   partial topic matches or the wrong event. Names, dates, lists and
   ambiguous titles need stronger disambiguation. The snapshot cannot
   establish current answers.

## Training and limits

A new logistic evidence selector saw 6,858 proposed spans for 1,600
training questions. Only 172 matched exactly. Features cover reader
confidence, lexical coverage, answer type, proximity, title and agreement
across articles. Reference answers are loaded after retrieval and prediction.
Development selection rewarded correct answers and penalized wrong answers
by 0.25. The resulting cutoff of .90 emitted nothing on development and
five answers on test, of which one matched. That is insufficient for
automatic use. The earlier untrained selector sweep was exploratory and
the same test set was inspected before this experiment. These are diagnostics.

Use the library explicitly. Strict mode allows structured facts, including
source dates, while declining open-ended encyclopedia guesses. It does
not validate the historical accuracy of a source. A separate year memory
learned two fields each for 6,998 extracted title IDs. It achieved 13,996
in-sample year matches after seven epochs with replay. At use time every
pair is checked against explicit dates in the article. A mismatch produces
an abstention for the supported timeline questions. Arithmetic uses the
full source dates. On 500 sampled pairs the system matched all 1,500
generated comparisons. These templates test composition of known records,
not new facts, general semantic reasoning or accuracy of the encyclopedia.

## Commands

Run from the repository root with prepared contrast artifacts. The first
command runs the baseline audit. The rebuild sequence downloads public data
and replaces local derived artifacts. Training and benchmark scripts use CUDA.
The library is a separate local resource, not embedded in model weights.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m scripts.knowledge_audit
& $py -m data_pipeline.encyclopedia
& $py -m scripts.library_candidates
& $py -m scripts.library_candidates --train
& $py -m scripts.library_eval
& $py -m train.evidence_rank
& $py -m train.date_memory
& $py -m scripts.timeline_check
& $py -m scripts.autonomous_check
& $py -m scripts.ask "Who lived longer, Ada Lovelace or Marie Curie?" --library --strict
```

## Optional local workspace planner

The planner is independent from the QA bundle. It requires a locally
prepared schema and numeric features in the ignored private run directory.
The schema contains a bounded vocabulary and a list of action categories.
Each JSONL row has an opaque group number, input term indices, response
term indices, observed successful action indices and a question flag.
The training split excludes held-out threads and identical input feature
sets. Tool labels are heuristic, especially for compound commands. The
predictor estimates categories and response topics. It cannot reproduce
the conversations or learn arbitrary command syntax from these features.
Do not publish the local examples or learned parameters.

```powershell
& $py -m train.private_tasks
& $py -m scripts.local_planner "check the git status and project files"
& $py -m scripts.ask "check the git status and project files" --workspace
```

The first inference command suggests actions. Workspace mode can count test
and model modules and run a fixed read-only Git status operation. It never
passes user task text to a shell, writes files, invokes a connector or sends
a message. Its observations are generated from the workspace at query time.
