# Dynamic world understanding in PCA

December 24, 2026 · [Progress log](../progress.md) · [Previous language experiment](language_workspace.md) · [Structured-memory evidence](revival.md)

**Result.** The system can follow changes to a small world described in controlled English. On the generated benchmark all 25,920 question evaluations matched the expected answer or unknown status across three seeds. On a separate set of 12 hand-written stories, each seed answered eight correctly and rejected four. The state machine provides the event rules and history. The learned components read clauses, retrieve rooms and render short answers.

## Run the demo

From the repository root on the original machine:

```powershell
python scripts/query_dynamic.py --trace
```

The built-in story reads:

> A ball is inside a box. John carries the box into the kitchen. He removes the ball and takes it to the garden. Mary moves the empty box into the office.

| Event | Change | Ball's location after the event |
|---|---|---|
| 1 | Ball inside box | Unknown because the box has no known room |
| 2 | John carries box to kitchen | Kitchen through ball → box → John |
| 3 | John removes ball | Kitchen, detached from the box |
| 4 | John takes ball to garden | Garden through John |
| 5 | Mary moves box to office | Garden |

In this world a carrier retains everything held until a later event breaks that link. John therefore also carries the empty box to the garden at event 4. The box finishes in the office. An off-screen transfer such as Mary's move is permitted without simulating her path to the box.

The CLI returns current and historical answers, an event index, final retrieval count, hidden flag and status. Add `--trace` for every resolved event, its direct location edges, hidden items and aliases. Omit it for just the answers. Each call starts a new world. Multiple questions share the same timeline.

### Try a handoff

```powershell
python scripts/query_dynamic.py --story "The key is in the bag. Tom carries the bag to the hall. Ava enters the office. He hands the bag to Ava. She walks to the garden." --pronouns '{"tom":"he","ava":"she"}' --ask "Where is the key?" --ask "Where was the key after event 4?" --ask "Where was the key before Tom handed the bag to Ava?"
```

The verified answers are garden, office and hall, respectively. Each final lookup took three reads. An explicit pronoun map avoids inferring gender from names. The CLI expects JSON for this map.

## What the words mean

This is a small, deterministic world with a learned interface. It supports up to 100 events and 20 distinct non-room entities including people. Kitchen, hall, garden and office are the only terminal locations. Statements are period-separated, and questions go in separate `--ask` arguments. Use short clauses with simple names starting with an ASCII letter. Digits, hyphens and underscores are allowed afterward. Names are case-insensitive. Avoid reserved grammar words. A normalized event can contain at most nine tokens.

| Event | Example | State transition |
|---|---|---|
| Placement | The pouch contains the key. | Establish key → pouch. A conflicting static assertion is rejected. |
| Move | Jo moves pouch to hall. | Replace the pouch's outgoing edge. Its contents stay linked. Jo's location does not change. |
| Carry | Jo takes pouch to kitchen. | Set pouch → Jo and Jo → kitchen. |
| Walk | Jo enters office. | Change Jo's room. Held objects move implicitly. |
| Pick up | Jo picks up book. | Set book → Jo. The book's room can become unknown if Jo's location is missing. |
| Drop | Jo drops book. | Require possession. Freeze the book at the holder's current room and remove the link. |
| Remove | Jo removes key from pouch. | Check the source if specified. Detach at the current room. This does not imply that Jo keeps holding the key. |
| Give | Jo gives pouch to Max. | Require Jo to hold pouch. Set pouch → Max even if Max's room is unknown. |
| Hide | Jo hides key. | Mark key as hidden without deleting its parent. A hidden object can travel inside a moving container. |
| Lose | Jo loses pouch. | Remove the known outgoing edge for pouch. Contents remain linked and can become locatable again when the pouch is found. |

Picking up, carrying, moving or otherwise directly updating an item clears its hidden flag. The flag describes that item only. A hidden parent does not propagate the flag to every child. Hidden means out of view with location memory retained. This is object permanence under explicit rules, with no camera input or model of what another person believes.

### Time and references

* `Where is key?` reads the latest snapshot. `Where was key initially?` asks for the first **known** room. `Where was key previously?` searches backward for the latest known room different from the current one. When the current room is unknown, it returns the last known room.
* `Where was key before event 3?` uses state 2. `Where was key after step 3?` uses state 3. Snapshot 0 is empty. A sentence with two coordinated actions advances twice. Alias declarations do not advance time.
* `Where was key two events ago?` selects a relative snapshot. One, two, three and positive numeric counts within the history are supported.
* `Where was key before Jo moved the pouch to the hall?` looks for exactly one matching action with named participants. Missing or repeated matches require an event number. A bare “where was” is ambiguous and rejected.
* “It” selects the last focused non-person item. “They” selects the latest acting person. “He” and “she” require one compatible mentioned person. Unassigned people remain possible candidates, so specify the map for multiple actors. “He removes the ball and takes it to the garden” inherits the actor on the second action. This rule does not resolve every plausible reference in English.
* `The blue bag is called parcel.` declares a story-wide alias. Answers use the canonical name. Alias chains and conflicting declarations are rejected. The compound-name rule joins red, blue, green, black, yellow or white with the following word. More general noun phrases are untested.
* A limited set of passive movements and source rooms is recognized. “Bag is carried by Sam from hall to garden” checks a previously known source room if available. It does not fill in an unknown past retroactively.

### Unknown versus rejected

A valid question can have insufficient evidence. An unmentioned entity, a missing container endpoint or a lost holder produces `status="unknown"`, a null room and zero final reads. An unrelated known location cannot close that path. The program checks reachability before using the four-way neural classifier.

Contradictions, cycles, invalid empty-container descriptions, unsupported negation, ambiguous references and invalid history indices cause rejection. The CLI emits JSON with a reason and exits with code 2. Events are validated before writing a snapshot. A rejected story does not yield partial answers. A learned parser can still accept malformed English incorrectly. The score threshold is a heuristic and there is no calibrated uncertainty estimate.

## Architecture and training

| Component | Mechanism | Training in this stage |
|---|---|---|
| [Event reader](../model_core/event_reader.py) | 24-dimensional word embeddings, bidirectional GRU with 32 units per direction, pooled action classifier and per-token role classifier | 13,030 parameters trained from scratch for each seed |
| [Timeline](../model_core/dynamic_world.py) | Role binding, alias normalization, pronoun focus, consistency checks, edge updates and independent snapshots | Explicit Python rules |
| [Addressed memory](../model_core/addressed_workspace.py) | Soft retrieval over entity addresses with terminal-based stopping | Frozen 3,652 parameters from the no-replay aligned runs |
| [Language module](../model_core/language_workspace.py) | Room-conditioned GRU and a copied subject | Reuses the renderer from the 17,438-parameter language checkpoint. Its static reader is not used for events. |

Training uses 300 AdamW updates at 0.005 with batches of 64 single clauses sampled with replacement. The generator supplies ten event labels and four roles including ignored words. The loss sums cross-entropy for action and token roles. Entity names become one shared placeholder. Function words, inflection normalization, passive rewrites, candidate validation and punctuation handling supply strong structure. The model never trains on entire 52-event stories or backpropagates through snapshots. It learns neither the physics of the world nor the meaning of time from text alone.

The timeline stores one direct location per entity. A move changes an edge, not all descendants. A read uses the selected snapshot, checks whether the requested path terminates and passes a numeric graph to the frozen model. Drop and removal also read the previous room when creating a snapshot. A small per-model cache reuses identical encoded graphs, queries and read budgets. The reported read count is logical depth for the final lookup, excluding earlier searches, cache effects and state updates. Changing the answer tense and producing an unknown response are deterministic formatting steps.

## Reproduce the work

The experiment ran locally on CPU with PyTorch 2.12.1+cpu, three threads and seeds 42, 43 and 44. The small event model did not need a GPU. The original PC already has the checkpoints. On a fresh clone, run the commands below from the repository root. Run each training stage once. Output files are created exclusively so previous measurements are preserved.

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force train/runs/structured
python scripts/replay_experiment.py --align --output train/runs/structured/aligned.jsonl
python scripts/language_experiment.py
python scripts/dynamic_experiment.py --train --output train/runs/dynamic/results.jsonl
python scripts/query_dynamic.py --trace
python -m unittest discover -s tests -v
```

To evaluate existing weights, omit `--train` and use new output names. These three commands also work on the original machine.

```powershell
$run = "train/runs/check_$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory -Path $run
python scripts/dynamic_experiment.py --output "$run/results.jsonl"
python scripts/dynamic_probes.py --output "$run/probes.jsonl"
python scripts/dynamic_holdout.py --output "$run/holdout.jsonl"
```

The dynamic commands accept `--root` with a directory containing structured, language_v2 and dynamic subdirectories. The demo defaults to seed 42. The event trainer refuses to replace a prior checkpoint. The published run trained into a separate root using copies of the frozen upstream checkpoints. All three event state dictionaries matched their first local training runs exactly. No checkpoints or environments are committed. The evidence files, source and instructions are tracked.

## Measurements

### Paired generated histories

[Generator and scoring](../scripts/dynamic_experiment.py) · [33 per-seed records](dynamic_results.jsonl)

Each of 11 families has 96 pairs, with a single destination changed in the second story. There are 2,112 generated stories and 8,640 questions per seed. The three seeds reuse those stories. They provide repeated model evaluations, not 25,920 independent examples of English. Rejected stories count against accuracy. Both stories must answer every question correctly to pass a pair.

| Family | Question evaluations across seeds | What the pair checks |
|---|---:|---|
| Separation | 2,304 | Removing a child allows different final rooms |
| Hidden | 1,728 | Hidden contents follow their carrier |
| Drop | 1,728 | Dropped contents stop following the carrier |
| Transfer | 1,728 | The recipient's movement determines the new location |
| Missing | 2,304 | Lost containment paths and unmentioned objects |
| Recovery | 1,728 | New information closes an unknown path |
| Pickup | 1,728 | Focus, pickup and release |
| Reordered | 1,152 | Inverse containment wording and unchanged child after removal |
| Deep | 1,152 | Twelve shuffled containment links plus holder and room |
| New syntax | 1,152 | Recombined verb and preposition patterns |
| Random 52 | 9,216 | Long histories with an independent flat room ledger |

All 3,168 pair evaluations passed. There were 5,760 correct unknown responses and 20,160 correct known-room responses. These totals combine learned reading, supplied constraints and explicit state transitions. The generated scorer tests the predicted room, query identity and rendered sentence for known rooms. For unknown targets it scores a null room and correct subject. The full CLI path, including the unknown string, is exercised separately.

| Control | Correct | Accuracy |
|---|---:|---:|
| Full system, all questions | 25,920 / 25,920 | 100% |
| One final read, same selected snapshots | 14,842 / 25,920 | 57.26% |
| One final read, known answers only | 9,082 / 20,160 | 45.05% |
| Final state only, historical questions | 1,623 / 12,096 | 13.42% |
| Final state only, randomized historical questions | 1,623 / 4,608 | 35.22% |
| Correct snapshots, randomized historical questions | 4,608 / 4,608 | 100% |

The one-read control changes only the final read. Snapshot selection, earlier detachments and unknown detection still use the full system. The latest-state control keeps adaptive retrieval and replaces the chosen historical state with the final state. The first ten families deliberately ask about changed locations, which makes the pooled latest-state baseline unusually weak. The randomized comparison is more informative.

The independent simulator initializes one courier, a bag and eight objects. It records ten setup events, samples forty actions and ends with a placement and a move. Its answer key directly updates room labels for all objects currently in the bag. It never calls the timeline to construct labels. Each story has eight current questions and eight random historical questions. The second story differs in the last room, so the past must stay unchanged. This simulator tests a narrow distribution of possible worlds.

### Language probes and failure history

[Probe source](../scripts/dynamic_probes.py) · [Initial](dynamic_probes_initial.jsonl) · [Intermediate](dynamic_probes_intermediate.jsonl) · [Final](dynamic_probes.jsonl)

1. The initial 27 cases per seed passed 66 of 81 checks. All seeds rejected the five challenges involving passive voice, an explicit origin, a named alias, a color-qualified noun and relative time.
2. Normalization and time support fixed those examples. Six more cases per seed exposed a failure on “they enter” after a coordinated drop. The intermediate result was 96 of 99.
3. Adding base-verb normalization after “they” brought the development probes to 99 of 99, including expected rejections. This is a regression result on examples used during development.

### Separate phrasing check

[Prompts](../scripts/dynamic_holdout.py) · [Every response](dynamic_holdout.jsonl)

After the fixes, I wrote 12 additional stories and left the implementation frozen. Each seed answered eight correctly and rejected four, for **24 of 36 evaluations (66.67%)**. The failures included “brings”, a clause beginning with “Before leaving”, a fronted “After putting” construction, and agentless passive movement. None produced a wrong room on this small set. The check is too small to estimate general English accuracy. It shows why the generated benchmark alone is insufficient.

## How to inspect the data

The benchmark records counts, not percentages. Each row contains the seed, suite, number of paired worlds and a set of counters. Missing counters are zero. The most useful fields are `exact`, `queries`, `pairs_correct`, `unknown_correct`, `one_read_correct`, `history_correct`, `historical` and `latest_correct`. The probe files use one row per case with the expected outcome, actual result and any rejection message.

```powershell
Get-Content research/dynamic_results.jsonl | ConvertFrom-Json |
    Where-Object { $_.suite -eq "random52" } |
    Select-Object seed, queries, exact, historical, latest_correct, history_correct
Get-Content research/dynamic_holdout.jsonl | ConvertFrom-Json |
    Where-Object { !$_.passed -and $_.seed -eq 42 } |
    Select-Object story, expected, actual, detail
```

## Remaining research questions

The next useful comparison is a deterministic clause parser versus the learned reader on the same independently authored stories. Separate unfamiliar verbs from unfamiliar syntax and collect ambiguous cases before tuning. Also test multiple viewpoints, delayed observations and competing reports. The present system stores a single timeline with explicit updates. It cannot reason about private beliefs, uncertain evidence, simultaneous actions or arbitrary physical consequences.
