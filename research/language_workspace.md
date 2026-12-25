# From sentences to a working memory

December 24, 2026 · [Previous experiments](revival.md) · [All 75 measurement rows](language_results.jsonl) · [Progress log](../progress.md)

## What changed

Previously the caller supplied an explicit dictionary of object locations. Now the caller can type a short story with facts in any order and ask which room contains an object. A supervised reader assigns roles to words. Python binds those words to addresses. The frozen [addressed workspace](../model_core/addressed_workspace.py) performs repeated reads. A second neural network writes a short answer from the predicted room, copying the question's object name.

The experiment asks whether the structured result survives a language interface. It does on this synthetic grammar. The interface does not learn an arbitrary graph schema or interpret unrestricted English. The original three-phase text model remains a separate experiment. There is no finding here that more latent updates improve ordinary language modeling.

## Try it

Run from the repository root. On the original machine the checkpoints already exist.

```powershell
python scripts/language_experiment.py --ask "The box holds the pouch. The cart is in the kitchen. The ball is inside the pouch. The crate contains the box. The cart holds the crate. Where is the ball?"
```

The demo returned the following fields.

```json
{
  "facts": {
    "pouch": "box",
    "cart": "kitchen",
    "ball": "pouch",
    "crate": "cart",
    "box": "crate"
  },
  "query": "ball",
  "reads": 5,
  "room": "kitchen",
  "answer": "ball is in the kitchen."
}
```

Inspect the facts as well as the answer. A graph can have the right destination for the wrong reason. Change the cart's room and repeat the question. The other four relations should stay fixed.

### Input contract

* Supply 1–20 objects and one question. Use periods between statements and a question mark or period after the question. Each clause supports up to 14 words.
* Use single-token names such as ball, pouch or blue_box. Names are lowercased and start with an ASCII letter. Digits, hyphens and underscores are allowed after the first letter. Grammar words are reserved.
* Terminal rooms are kitchen, hall, garden and office. Each named object needs a unique outgoing location. Every path must reach a room, including unrelated objects. Multiple objects may share a parent.
* Supported examples include “The key is inside the box”, “Box holds key”, “In the hall is the box”, and “Which room contains the key?” See [templates](../scripts/language_experiment.py) for the measured grammar.
* Negation, pronouns, changes over time, contradictory updates, invented rooms and unrestricted prose are outside the experiment. Validation catches many malformed stories. A grammatical-looking unsupported clause can still produce a wrong answer. The system has no calibrated confidence score.

## Reproduce on a fresh clone

Use Python with PyTorch, NumPy and SentencePiece from [requirements.txt](../requirements.txt). The recorded language runs used Python 3.13 and CPU PyTorch 2.12.1, with three PyTorch threads in the language driver. No language model download or GPU is needed. Weights and generated run directories stay local. Both training programs create new outputs and refuse to overwrite prior results.

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force train/runs/structured
python scripts/replay_experiment.py --align --output train/runs/structured/aligned.jsonl
python scripts/language_experiment.py
python scripts/language_experiment.py --ask "Box contains key. Box is in office. Where is key?"
python -m unittest discover -s tests -v
```

The first training command recreates the structured checkpoints for seeds 42–44, with and without replay. The second trains one reader and renderer per seed, loads matching no-replay checkpoints and evaluates all conditions. The demo selects seed 42. To repeat only the language phase, pass a new directory with `--output` for training and again for the demo. Use `--workspaces` to point to a different directory of aligned checkpoints.

| Local artifact | Purpose |
|---|---|
| train/runs/structured/aligned.42.0.pt | Structured memory with address matching, seed 42, no replay |
| train/runs/language_v2/reader.42.pt | Default demo reader, renderer and vocabulary |
| train/runs/language_final/results.jsonl | Final local rerun with both transfer controls |
| research/language_results.jsonl | Git-tracked copy of the final rerun |

The earlier local language_v2 run omitted the unconstrained transfer control. Its three state dictionaries were compared tensor by tensor against the final run with zero tolerance. All matched. New runs of the default command include all five conditions.

## Component boundaries

| Stage | Learned computation | Supplied structure |
|---|---|---|
| Read | A bidirectional GRU predicts ignore, child, parent or query for each word. | Punctuation splits clauses. A 26-entry vocabulary maps names to one shared placeholder. |
| Bind | The reader chooses direction even when the parent comes first. | Exact string equality identifies repeated names. Python checks role counts, duplicate parents, missing endpoints and cycles. It assigns contiguous IDs in first-child order. |
| Retrieve | The frozen workspace updates a continuous query using a learned projection, attention over addresses and a weighted sum of values. | One outgoing edge per object, four terminal self-links and a maximum of 20 reads. The nearest terminal address ends retrieval. |
| Render | A room embedding initializes a GRU. Greedy decoding emits six symbols. | One fixed output pattern, one symbol for copying the query name, and punctuation cleanup. |

The language module has 17,438 trainable parameters. The independent 3,652-parameter memory was already trained on paths one to three links long. The language loss cannot update that memory. Role decisions and the predicted room are discrete. The graph validator checks that every component terminates but does not furnish a room label to the renderer.

The reader trains for 250 AdamW updates at 0.005 with batches of 64 clauses sampled from ten fact and five question forms. Synthetic labels identify the roles of the placeholders. The renderer receives all four correct room IDs and their answer sequences on each update. Training uses teacher forcing. Evaluation feeds the predicted room and generated prefixes. This is a narrow test of reliable output conditioning, with no evidence of open-ended writing ability.

## Evaluation protocol

Each condition uses seeds 42, 43 and 44. For every depth in 1, 3, 5, 10 and 20, the generator builds 256 worlds with 20 objects. It randomizes the names, shuffles the statements, and adds off-path edges to earlier objects or rooms. Each base world gets a second version in which only the destination of the last relevant edge changes. The question and surface forms stay fixed. Each row therefore scores 512 stories. At depth 20 every object belongs to the path.

The familiar and novel suites reuse world seeds 18000 plus depth. Transfer uses 27000 plus depth and a separate set of six fact and three question forms. Each suite reuses its examples across model seeds and inference settings. Across the three seeds there are 7,680 predictions per condition, made on 2,560 distinct story instances per suite. The finite number of distinct role patterns is much smaller. These repetitions do not turn templates into independent samples of English.

The evaluator caches role predictions for identical input token sequences. All names share one vocabulary ID, so this optimization preserves the model's inputs. Name binding still uses the original strings for each story. Evaluation calls the same role model, graph construction and renderer as the demo. The CLI also performs sentence splitting on raw strings.

### Reading the measurements

| Suite | Grammar constraint | Exact sentence | Both variants correct | Rejected predictions |
|---|---|---:|---:|---:|
| Familiar wording | On | 100% | 100% | 0 |
| Novel wording | Off | 82.73% | 82.73% | 1,326 |
| Novel wording | On | 100% | 100% | 0 |
| Transfer wording and new worlds | Off | 100% | 100% | 0 |
| Transfer wording and new worlds | On | 100% | 100% | 0 |

The first unfamiliar wording test exposed a specific failure. Seed 43 tagged both the object name and “currently” as the queried entity in “Where is the Q currently located?” That gave the parser two query candidates. Across the five depths that seed rejected 1,326 of 2,560 stories. Seeds 42 and 44 made no errors. The fix masks grammar words and padding out of the role candidates. It does not tell the reader which entity is the child or parent.

The novel suite informed that change and is a development set. The transfer suite was created afterward. Both masked and unmasked versions passed transfer, so this suite does not establish an independent gain from masking. The mask remains a useful validity constraint within the declared grammar.

| Transfer path length | Single read room accuracy | Adaptive room accuracy | Mean adaptive reads |
|---:|---:|---:|---:|
| 1 | 100% | 100% | 1 |
| 3 | 25.26% | 100% | 3 |
| 5 | 24.41% | 100% | 5 |
| 10 | 24.67% | 100% | 10 |
| 20 | 24.80% | 100% | 20 |

One read and adaptive reads use the same parsed memory and weights. The single-read column scores the predicted room directly. The full answer is checked separately. At longer depths, a single read gives about the four-room chance level. A conventional program following pointers would also solve the supplied graphs. This experiment does not compare speed or claim a neural advantage over such a program.

### JSONL fields

Each line records one seed, training step count, suite, constraint setting, depth and story count. The metrics are fractions except for counts and mean reads.

* `graph` compares the complete predicted child-to-parent dictionary, including distractors. `query` compares the extracted name.
* `one_read` and `room` measure terminal classification with a fixed single update and adaptive stopping respectively.
* `exact` requires the entire lowercased answer including the copied name and punctuation. `paired` requires both versions of one world to pass.
* `rejected` counts input or graph validation failures. They score zero on every accuracy metric. Only `mean_reads_accepted` excludes rejected inputs.

To inspect one result without retraining, run this from the repository root in PowerShell. It selects each seed’s 20-link transfer scores with the grammar constraint enabled.

```powershell
Get-Content research/language_results.jsonl | ConvertFrom-Json |
    Where-Object { $_.suite -eq "transfer" -and $_.constrained -and $_.depth -eq 20 } |
    Select-Object seed, one_read, room, exact, paired, rejected
```

## What remains open

The present reader learns clause roles under direct supervision. Exact names, sentence boundaries and terminal semantics are supplied. A stronger follow-up should separate aliases from distinct entities, introduce multiple dated location updates, and score abstention on unanswerable questions. Hold out complete linguistic constructions before tuning and compare against a deterministic parser with the same vocabulary. Keep graph accuracy, counterfactual accuracy and answer quality separate to identify which component fails.

### Implementation index

* [Reader, renderer, binding and inference](../model_core/language_workspace.py)
* [Frozen memory and stopping rule](../model_core/addressed_workspace.py)
* [Language generator, supervision and scoring](../scripts/language_experiment.py)
* [Structured pretraining](../scripts/replay_experiment.py)
* [Regression tests](../tests/test_language_workspace.py)
