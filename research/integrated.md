# Integrated PCA and pre-render decisions

The local artifact `train/runs/integrated/pca.pt` contains 32,572,337
parameters, the SentencePiece tokenizer, read-only training evidence and
the English retrieval vectors. Its SHA-256 is
`d4f72dcf931d188ab2def965122023e3399b756c85d72c195948d13b82c2921d`.
Keep this local because it contains dataset material. Load trusted
checkpoints only. The code uses the project's Python environment and
SQLite with FTS5 and deserialization support.

## Architecture and limits

The model has one parameter tree. The new recurrent workspace is trained on
frozen features from the PCA encoder, the question-only recall network
and the evidence reader. These are the [recovery modules](recovery.md).
Audio, video, image, construction and the landing policy retain their
previous parameters. No shared optimizer retrained them. The session
can run without the original checkpoint or external database.

For passage QA, four reader passes propose eight spans of at most 32
words or punctuation tokens. A recurrent state compares candidate features
and checks both answer quality and passage relevance. Training combines
ranking, candidate classification, passage matching and a penalty for
accepting swapped question states. Only after the last check can the
renderer copy the chosen span from the passage. There is no autoregressive
fallback on abstention. Three rounds are the default. The optional adaptive
mode can stop after two if the winner is stable, the score changes by less
than .02 and is above .90 or below .01. The score is a decision signal
and has no calibrated probability interpretation.

Explicit containment chains use a separate bounded graph check. Unique
stored facts use source identity and consistency checks, including for
translation. Source identity cannot establish factual truth or freshness.
Unmatched English questions may return related questions without answers.
Limited English relation guards address observed subject and predicate
mismatches. Broad negation, contradictions and ambiguous language remain
open. Long questions and passages have explicit limits. This is extractive
QA with separate symbolic checks, not unrestricted reasoning.

Media rendering uses the approved answer as its conditioning text when
requested. Direct rendering, two-view recognition and simulated landing
are separate tasks inside the bundle. Rendering does not guarantee semantic
fidelity. Recognition agreement is a consistency test. Landing verifies
simulated trajectories in the previous simplified environment.

## Experiments

The initial workspace gave 513 correct accepted answers. Swapping the
question state gave 514. This exposed weak dependence on the state.
The revised model retains the query during refinement, learns a compatibility
score and trains on mismatches. Selection uses development data, maximizing
accepted exact answers under a 2% unrelated-passage acceptance limit.
Strict mode chooses the largest development coverage with at least 100
accepted cases, 70% exact across accepted cases and at most 1% acceptance
on unrelated passages. Test performance may fall below these targets.

Before rule checks, the revised model ranked 526 correct spans out of
1,413. The initial reader proposal ranked 509. The correct answer appeared
among the eight candidates in 920 cases. At the default threshold, exchanging
the question states reduced positive-passage acceptance from 1,174 to 98,
and accepted exact answers from 488 to 43. The ranker alone did not improve
under this comparison. The intervention mostly affects verification.
One round yielded 173 accepted exact answers using the three-round threshold.
Different confidence scales confound this comparison. It is not evidence
that repeated steps alone teach reasoning.

Negatives are mismatched passages from the same partition, excluding
passages containing the reference string. They are usually easier than
plausible near misses. Test sets have been inspected multiple times.
Results are diagnostics on known splits. Independent validation on new
questions and adversarial contradictions remains necessary.

### Rendered answers

[Recorded results](integrated_results.jsonl) include the network controls
and the final public inference path. Counts below include relation guards.

| Mode | Answered of 1,413 | Exact | Wrong | Accepted of 1,406 mismatches |
|---|---:|---:|---:|---:|
| Default | 1,168 | 485 | 683 | 44 |
| Strict | 325 | 228 | 97 | 8 |

Strict precision on answered positive examples was 70.2% with 23.0%
coverage. Including the eight mismatches drops precision to 68.5%.
Default mode lost 25 exact matches relative to the previous always-answer
reader. With no supplied passage, 15 of 340 English MKQA questions received
answers and only one matched. None came from exact source lookup. The
previous unverified decoder matched seven. Evidence coverage remains the
main limitation of this mode.

## Usage

Run from the repository root after building the artifact. The normal QA
command requires the bundle. Explicit legacy and model-only comparisons
remain available through the older command.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m scripts.ask "Where was Mira born?" --context "Mira was born in Oslo in 1902." --strict
& $py -m scripts.integrated --question "What is the outermost container of key?" --context "key is in bag. bag is in car."
& $py -m scripts.integrated --landing 0 0 9 4 4 1 1
& $py -m scripts.integrated --render "run" --out train/runs/integrated/demo
& $py -m scripts.workspace_check
& $py -m scripts.index_check
& $py -m scripts.evaluate_workspace
& $py -m scripts.evaluate_workspace --strict
& $py -m unittest discover -s tests
```

For repeated inference use a single session, which loads the bundle once.

```python
from model_core.inference import Session

with Session(strict=True) as session:
    result = session.answer("Where was Mira born?", "Mira was born in Oslo in 1902.")
    print(result)
```

Rebuild using the prepared continual and recovery artifacts. Training
and calibration use CUDA. These commands overwrite derived integrated files.

```powershell
& $py -m train.workspace
& $py -m train.calibrate_workspace
& $py -m scripts.pack_workspace
```
