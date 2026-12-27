# Repeating the middle encoder layers

The opt-in loop.pt extends [verified choice](arbitration.md). In its
four-block PCA encoder, block 1 encodes a masked question and four output
slots. Blocks 2 and 3 repeat with shared weights. Block 4 reads out the
ordered relationships and stop markers. The original pointer reader and
workspace retain their existing recurrence. The new route handles a
bounded vocabulary of relation questions, leaving other inputs to those
earlier paths. It does not run on user-supplied passages or in strict mode.

## Matched encoder trials

The trained components are the input vocabulary, learned positions and
slots, bottleneck, normalization, optional gate and output projection.
The shared encoder is frozen, with gradients through its operations. Each
trial uses seed 811, the same 2,191 training templates and 220 updates
of 32 examples. Repeated models also receive intermediate supervision.
Equal update counts do not imply equal computation. Full relation paths
are disjoint between training, development and test. Vocabulary and
sentence patterns recur. This experiment measures controlled composition.

| Training mode | 1 pass | 2 passes | 3 passes | 5 passes |
|---|---:|---:|---:|---:|
| Direct, trained once per question | 451 | 390 | 190 | 74 |
| Direct, trained for three passes | 450 | 452 | 451 | 450 |
| Residual, trained for three passes | 451 | 452 | 452 | 452 |
| Gated, trained for three passes | 447 | 441 | 439 | 437 |

Entries are exact argmax programs out of 453 test templates. Direct
iteration replaces the state, residual iteration averages it with the
proposal and gated iteration learns a token-specific blend with a skip
from the first block. All four got 430/430 on development. An initial
tie selected the single pass. To ship a repeated model, I reran with
the same seed and selected among repeated models by development loss.
This picked residual at depth three. A one-question gain over the
single-pass baseline is too small to establish a general advantage.

Optional adaptive stopping requires stable slot predictions and at least
.95 confidence in every slot. It stopped after two passes on 433 of 453
questions and used 926 passes versus 1,359 fixed. With a .75 decoding
threshold it returned 448 exact programs. Adaptive inference runs the
readout at each pass, so pass counts do not measure elapsed time saved.

## Evidence and memory

The [dated record builder](../data_pipeline/datable.py) adds 1,142,679 rows
from the historical [DBpedia English 2016-10 mapping literals](https://downloads.dbpedia.org/2016-10/core-i18n/en/).
There are 630,392 birth dates, 197,025 death dates, 79,046 birth names,
23,926 founding dates and 212,290 release dates across 876,251 subjects.
These are extracted statements and can be incomplete or inconsistent.
The original DBpedia object index supplies the other relations.

The extra calendar learned 49,152 birth and death years for 24,576 names
outside the prior calendar in five epochs. These are in-sample recalls.
Only 70 English article leads in the separate local collection had an
extractable same-title birth date in this check. All 70 birth years agreed.
A date conflicting with recalled years blocks a loop answer. Matching
the source that trained the memory is a consistency check only.

A second shared loop propagates a probability distribution over graph
nodes with a missing-evidence state. The training graphs have random local
IDs, distractors and one or two transitions. After 400 updates the model
matched all 1,024 generated queries at each depth from one through six.
The graph and relation IDs are supplied, and the synthetic generator has
a regular topology. This does not show six-hop natural language reasoning.

Live execution uses up to three steps. It makes a fresh local graph at each
step, requires a unique subject and value for the requested relation,
checks the learned edge choice against the exact record and preserves
the supporting source URLs. Multiple values, cycles or an unverified
transition lead to refusal. A missing single-hop record returns control
to the existing search. A missing intermediate step ends the chain.

On the first 100 distinct eligible database joins for each pattern,
adaptive decoding returned 73 matching director birth names and 32
matching birth names of directors' spouses. All emitted values matched
the joins. These are execution checks using the same underlying database,
with a simple title filter and no independent verification of factual truth.

## General questions and interference

The first integrated run lost one existing answer because a missing
single-hop title suppressed the earlier reader. Restoring fallback
returned the paired 340-question MKQA evaluation to 13 exact out of 53
attempts, identical to verified choice. Only two questions matched the
loop grammar. Both were rechecked after attaching the extra calendar.

The separate [recurrent candidate comparison](../train/loop_rank.py)
uses a tied Transformer over answer alternatives and an abstention token.
With thresholds frozen, linear selection scored 18/55 emitted on 277
eligible questions, one pass scored 18/58 and three scored 16/49.
After deleting supporting URLs, the corresponding emission counts were
11, 10 and 9 out of 84. It remains a separate experiment. The loop
checkpoint preserves the prior open-domain selector.

Existing model tensors matched the parent exactly. The packaged model
retained 2,558/5,165 next actions, 447/500 spoken digits, 8/10 real action
clips, .06333 frame error, 200/200 layouts, 1,000/1,000 landings and
194/194 attempted alias years out of 250. The unchanged open-domain
result and the narrow grammar remain the main limitations.

## Reproduce locally

Use the earlier private verified-choice artifacts, local article and
typed indexes, CUDA and the same repository environment. The first
command downloads the pinned compressed source if needed. The remaining
commands operate on local files.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m data_pipeline.datable
& $py -m train.middle_loop
& $py -m train.edge_loop
& $py -m train.loop_memory
& $py -m train.loop_bundle
& $py -m scripts.loop_check
& $py -m scripts.loop_memory_check
& $py -m train.loop_rank
& $py -m scripts.selective_check --model loop --parent verified_choice
& $py -m pytest -q
```
