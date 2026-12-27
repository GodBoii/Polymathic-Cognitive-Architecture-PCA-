# Private multitask PCA experiment

The opt-in model lives in `train/runs/private/pca.pt`. Keep that directory
local. A single state dictionary contains the reader, recall network, shared
workspace, rankers, trajectory and response-topic heads, calendar, grounded
media and construction modules, and landing policy. The bundle also contains
source edges, tokenizer and original fact index. The separate local Wikipedia
index supplies passages and provenance checks for library mode.

## What was trained together

Each of 300 CUDA steps combined five objectives before one backward pass.

* Teacher-forced next-tool categories conditioned on restricted task features
  and previous events, plus response-topic supervision from the start state.
  The failed-event marker is input only. The end token is omitted for capped
  histories. Conversation groups are disjoint and identical feature vectors
  in the held-out set are removed from the training set.
* Date reconstruction and chronological comparison from learned entity IDs.
  The order head compares both directions to cancel any intercept.
* Open-domain candidate support using cached retrieval features and a live
  question encoder. The retrieval engine does not receive gradients.
* Passage ranking, span generation and relevance with both ordinary articles
  and retrieved examples. The additional retrieved positives use literal
  answer inclusion, which can be misleading for dates and short strings.
* Rotating image, speech and video batches with reconstruction or generation,
  recognition and a shared workspace correction to text matching.

All five paths use the same recurrent cell. The initial media feedback
projection starts at zero to preserve prior predictions. The first speech
step therefore had zero gradient through that projection into the cell.
Gradients were observed through the subsequent video and image steps.
The pilot, hard top-k operation, SQLite search, graph traversal, calendar
arithmetic and tool execution remain outside the differentiable objective.
The 3D tasks were tested for retention rather than retrained.

## Local data and operating boundaries

Private sequence rows store a numeric conversation group, prompt features,
final-response features, ordered tool categories, question flag and
truncation flag. The representation discards the wording of tasks and
commands, actual outputs, private reasoning and identity strings. Labels
come from a heuristic classification of completed tool activity. A recorded
action is not necessarily the right action. Neither the numeric features
nor private weights should be committed.

The planner predicts the next category. Only explicit read-only mode runs
operations. Scope comes from task words. The network chooses the order
among eligible module counts and repository status checks. It does not
authorize arbitrary commands, write files or transmit messages. A failed
check contributes a failure event before the next decision. Generated
answers in this mode use actual observations, not predicted response words.

## Acquisition and reasoning

The extractor reads the local [encyclopedia snapshot](library.md). It accepts
a small set of affirmative, title-matched patterns and stores each subject,
relation, object, source URL and matching clause. The resulting 695 edges
include birthplace, death location, capital, location, director and founder.
Two-hop questions require compatible intervening entities. Ambiguity and
cycles lead to abstention. This is a bounded symbolic operation, not
general natural-language inference. Automatically extracted claims can
still be false or incomplete.

## Evaluation

[Public benchmark diagnostics](multitask_results.jsonl) compare the
[contrast parent](contrast.md) and the joint model. The reporting splits
are reused. The first post-training check was overly conservative.
A development-only recalibration set the normal threshold to .513 and
strict to .58. The normal setting accepts more answers. The comparison
below uses the final bundle.

| Evaluation | Contrast | Multitask |
|---|---:|---:|
| Internal exact / emitted | 521 / 1,240 | 520 / 1,288 |
| External exact / emitted | 432 / 868 | 433 / 954 |
| Unrelated passages accepted | 40 / 1,406 | 38 / 1,406 |
| English library exact / emitted, 340 questions | 1 / 5 | 1 / 6 |
| Spoken digits | 447 / 500 | 447 / 500 |
| Action clips | 8 / 10 | 8 / 10 |
| Primitive layouts | 200 / 200 | 200 / 200 |
| Verified landings | 1,000 / 1,000 | 1,000 / 1,000 |
| Generated video labels matched internally | 1 / 10 | 2 / 10 |

The increase in emitted answers reduced precision. Frame error rose from
.05838 to .06063. Spectrum error changed from .06951 to .06943. The
grounding test uses related classifiers and does not assess perceptual
quality. The new checkpoint remains explicit so ordinary commands continue
to use the parent.

## Usage

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m scripts.ask "What is the birthplace of Gabriela Montero the capital of?" --unified
& $py -m scripts.ask "Who lived longer, Ada Lovelace or Marie Curie?" --unified --library --strict
& $py -m scripts.ask "check git status and inspect project files" --unified --workspace
& $py -m scripts.private_agent "investigate the failed build" --observed inspect validate failed
& $py -m scripts.integrated --bundle train/runs/private/pca.pt --landing 0 0 9 4 4 1 1
```

To rebuild locally, the existing numeric feature schema and sequence file,
prepared public datasets and earlier weights must be present. Training
commands replace their own derived files. The personal examples and model
are absent from GitHub by design.

```powershell
& $py -m data_pipeline.relations
& $py -m scripts.prepare_multitask
& $py -m train.multitask
& $py -m scripts.calibrate_multitask
& $py -m scripts.select_multitask
& $py -m scripts.trajectory_check
& $py -m scripts.multitask_check
& $py -m scripts.autonomous_check --bundle train/runs/private/pca.pt
& $py -m unittest discover -s tests
```
