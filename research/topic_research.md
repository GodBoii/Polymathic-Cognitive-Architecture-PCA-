# Researching new subjects and testing offline recall

The [collector](../data_pipeline/topic_research.py) runs every six hours at an autonomous training boundary. It starts with broad topic seeds and alternates them with public catalog suggestions from matched bookshelves and research topics. The first two passes visited astronomy and British Literature, with 35 subjects queued. The latter pass timed out on Gutendex and still obtained seven matching publication records. No private text or model parameters enter search queries. All requests use fixed HTTPS API origins, bounded responses, no redirects and no downloaded code.

## What gets verified

| Claim | Matching rule | Latest agreed | Disputed |
|---|---|---:|---:|
| Planet discovery year | Same normalized planet name and year in [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) and [Open Exoplanet Catalogue](https://github.com/OpenExoplanetCatalogue/oec_tables) | 4,336 | 459 |
| Book author | Identical normalized title and matching single author in [Gutendex](https://gutendex.com/) and [Open Library](https://openlibrary.org/) | 6 | 2 |
| Publication year | Same DOI, title and publication year in [OpenAlex](https://openalex.org/) and [Crossref](https://www.crossref.org/) | 17 | 0 |

Disagreements do not enter the new training pool. Public catalogs may share upstream data, names can collide, and online and print dates can differ. Agreement is evidence rather than proof. Only structured fields enter training. Metadata, hashes, source URLs, conflicts and timestamps are kept in the private web cache. Records expire after 30 days without refresh. Trained weights can retain older associations. Topic discovery follows catalog links within the supported record types. It cannot validate arbitrary claims about the contents of a paper.

## Two independent learning paths

The unified 121,020,883-parameter GPU model keeps the previous curriculum. Subject hashing assigns the new prompts to 10,431 training, 1,362 diagnostic and 1,284 confirmation rows. Three forms of each question are used. Extra research batches rotate in every eight updates when another skill is targeted. Only promoted candidates affect the accepted weights. The inference command below provides the raw question only.

A separate 2,441,128-parameter [offline decoder](../model_core/topic_decoder.py) learns short answers on CPU. It maps hashed question features to output bytes, with no catalog, search index or answer dictionary at inference. [Training](../train/topic_memory.py) samples up to 96 training subjects per record type by deterministic hash order. This run covered 112 subjects, three question forms each, for 400 updates. A replacement must match or beat the old head on the fourth phrasing. The CLI abstains if any predicted byte through the end marker falls below 0.9 probability. The threshold is heuristic, not calibrated. The head is opt-in and separate from the GPU checkpoint.

## Comparison on the second catalog snapshot

The [evaluation](../scripts/topic_compare.py) excludes the verifier, retrieval and source text from both inference paths. The reference answers are used to score outputs. The fourth phrasing is a selection metric, not an independent generalization test. Training-pool membership does not mean the accepted GPU model has seen every example. The withheld subjects come from the controller evaluation pools, so they may have influenced checkpoint selection. Other pretraining sources may also overlap.

| Fourth phrasing | 112 training-pool subjects | 31 withheld subjects |
|---|---:|---:|
| Unified step 56,022 | 0 | 0 |
| Unified step 57,270 | 37 | 5 |
| Topic head before abstention | 110 | 4 |
| Topic head at CLI threshold | 103 | 2 |

The 37 hits were 35 planets, two papers and zero books. The best constant answer within each domain would total 37 on this sample. The neural head abstained nine times on known subjects and 23 times on withheld subjects. Six of its eight attempted answers on withheld subjects were wrong. The small sample is dominated by exoplanet dates. It measures learned associations, not general research ability.

### Additional wording excluded from head selection

The fifth wording was created after the second snapshot was trained. On the same 112 training-pool subjects, step 56,022 gave 0 correct, step 57,270 gave 22 and the optional head gave 94 with 18 abstentions at its CLI threshold. On 31 withheld subjects the scores were 0, 6 and 2 respectively, with 20 abstentions for the head. The unified model's six hits were all discovery years. The head without abstention scored 110/112 and 6/31. The majority-year effect, the limited number of paraphrases and the weak results on new subjects all constrain interpretation.

## Local commands

The active run uses `train/runs/foundation/auto5.log`. Use the [existing stop and resume controls](autonomous_learning.md) with `--autonomous --interval 96`. Topic snapshots update during regular cycles. Additional manual research is available with `python -m data_pipeline.topic_research --next`. The next cycle fits the head on updated snapshots. Comparison files are scoped to their catalog snapshot and should be regenerated when it changes.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
$d = 'train/runs/private/foundation/auto'
& $py -m scripts.focused_answer 'Which author wrote the book Pride and Prejudice?' --topic
& $py -m scripts.focused_answer 'Which author wrote the book Pride and Prejudice?' --accepted
& $py -m scripts.topic_compare --fresh --samples "$d/accepted56022.pt" "$d/accepted57270.pt"
& $py -m scripts.learning_status
```
