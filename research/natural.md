# Free-text programs and search order

The optional natural.pt extends [staged reasoning](staged_reasoning.md).
The main changes are a neural ranker for directional graph programs, a
phrase lexicon induced from article leads, and an action policy trained
by comparing the outcomes of alternative searches. Existing structured
handlers still run first. The policy chooses the next retrieval operation
after initial evidence. It cannot generate arbitrary commands.

## Language and program construction

The [graph builder](../data_pipeline/open_relations.py) indexed 15,211,628
rows across 641 predicates in the existing [DBpedia 2016-10 object dump](https://downloads.dbpedia.org/2016-10/core-i18n/en/).
This includes earlier records and duplicate statements. Queries use parameterized
lookups in both directions. A caret denotes traversal in reverse.

The [annotation reader](../data_pipeline/natural_programs.py) parses a
restricted subset of [LC-QuAD](https://github.com/AskNowQA/LC-QuAD/tree/data).
It never runs the supplied SPARQL. One anchored ontology path and a recognizable
entity mention were required. This retained 425 of 4,000 training questions
and 110 of 1,000 test questions. Of the 425, every fifth row went to development,
leaving 340 for training. Four folds kept each training row out of its own
word-to-predicate counts. No test annotations entered the optimizer. These
filtered scores cannot be compared with full LC-QuAD results.

The [program ranker](../model_core/free_program.py) uses the raw question
at inference. It locates up to five graph names, masks each mention,
generates candidate paths, and scores ordering, lexical matches,
direction, learned cues and induced phrases against a null option.
It is bounded to 40 tokens, exact name spans up to 14 tokens and one or two
edges. High-degree neighborhoods are skipped. Counts, temporal queries
and negation are outside this route. A small set of explicit checks guards
against returning a director for an award question or an album for a
songwriter question. Unresolved questions can reach the earlier reader.

| Filtered test diagnostic | Count |
|---|---:|
| Annotated anchor and path reachable | 70/110 |
| Top candidate exactly matched | 54/110 |
| Accepted programs matching anchor and path | 40/44 |
| Accepted with masked wording absent from train and development | 30 matches in 34 |
| Matches using paths absent from train and development | 14 |
| Matches using predicates outside the previous typed index | 36 |
| Accepted two-edge matches | 1 of 29 eligible two-edge questions |
| Unique endpoint with correct anchor and path | 25 of 28 returned |

These are program matches, not external verification of the final facts.
The first trial accepted 54 and matched 46. The stricter trial traded
coverage for precision. Broader exploration increased reachable two-hop
paths from seven to ten. It matched neither of two accepted two-step
questions, so exploration remains a diagnostic. The dominant failure is
that most second-hop programs never reach the ranker.

## Relationship discovery

The [phrase learner](../train/discover_phrases.py) aligned English lead
clauses to unambiguous graph objects for the first 160,000 article leads.
It required at least eight distinct supporting titles and 90% agreement.
A deterministic title split yielded 60,711 training and 14,840 held phrase
observations. Of 372 retained phrases across 51 predicates, 33 predicate
types were outside the prior typed index. On held titles 3,132 phrase
occurrences fired and 3,017 matched their weak labels. Several nested
phrases can describe one statement. These counts do not represent
independent facts. Correlation can mislead, for example when a person
grew up in their birthplace.

The [claim extractor](../data_pipeline/induced_claims.py) tests conservative
attributions on the remaining leads. A first run misattributed a film
credit to an actor mentioned in the same sentence. After tightening the
subject checks, 178 of 200 comparable proposals agreed with existing
objects. Another 22 proposals filled absent subject-predicate pairs,
including 10 directors, 11 authors and one artist. They stay in
induced.sqlite with their source and clause. They are excluded from
answering and training until verified. The learned vocabulary still
depends on predicates present in the original dump.

## Choosing the next operation

The [cache](../scripts/branch_cache.py) replays initial reading, title
expansion, body search without title expansion and both sources. It
re-queries the body index to avoid revealing future alias results.
[Training](../train/operation_choice.py) uses outcomes of these branches
for 1,600 questions. The policy can stop or pick an unused source. It sees
only the initial and current summaries. When body search precedes title
expansion, it reconciles overlapping sources and reuses exact passage reads.
A development-calibrated logit offset favors continued retrieval.

| Live evaluation | Staged | Natural |
|---|---:|---:|
| MKQA exact / attempted, 340 | 13/53 | 13/52 |
| MKQA passages read | 3,788 | 3,622 |
| Passage-free SQuAD exact / attempted, 128 | 2/2 | 2/3 |
| SQuAD passages read | 568 | 516 |

On MKQA 315 questions reached the policy. It stopped immediately 55
times, expanded titles alone 15 times, searched bodies alone twice,
used titles then bodies 227 times and took the reverse order 16 times.
Two questions reached the natural graph decision and neither matched.
The new route made no net accuracy gain on these reused splits. Passage
counts exclude graph probes and do not measure elapsed time.

## Retention and separate trial

All 694 inherited tensors in natural.pt matched staged.pt. Checks retained
194/194 attempted alias years, 447/500 spoken digits, 8/10 real clips,
200/200 layouts, 1,000/1,000 landings, 13,996 memorized year fields and
6,882 comparisons. The [trial](../train/natural_retention.py) trained
a margin against inappropriate repeat actions and used motion contrast.
Action hits rose from 2,558 to 2,568 of 5,165, switches from 716 to 749,
and recovery from 157 to 158. First actions stayed at 157. Shuffled
prompts scored 2,441 overall. Frame error fell from .06333 to .06279.
Generated motion reached .00665 versus .02865 for real clips.
The independent motion probe stayed at 2/10 with only 3/10 on real clips.
The trial is separate because perceptual improvement remains unproven.

## Reproduction

Use the earlier staged caches, prepared local data and CUDA environment.
Graph construction and annotation loading fetch pinned files when absent.
All trained bundles and caches remain local.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m data_pipeline.open_relations
& $py -m train.discover_phrases
& $py -m data_pipeline.induced_claims
& $py -m train.free_program
& $py -m scripts.free_program_check
& $py -m scripts.path_recovery
& $py -m scripts.branch_cache
& $py -m train.operation_choice
& $py -m train.natural
& $py -m scripts.natural_check
& $py -m scripts.natural_check --transfer
& $py -m train.natural_retention
& $py -m pytest -q
```
