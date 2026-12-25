# Predicting world changes and choosing a plan

December 25, 2026 · [Earlier timeline experiment](dynamic_world.md) · [Progress](../progress.md)

## Finding

A small model learned to update a structured world from examples of the state before an event, the event and the state afterward. It reproduced every deterministic trajectory in the generated test. Simulating alternate outcomes helped it choose plans when pickup could fail. Estimating the risk with a frequency counter improved decisions further.

This is a new experimental path. The earlier timeline still supplies rule-based history, explicit validity checks and pronoun handling. The planner uses the earlier event reader with explicit names and a separate transition network. The simulator is used to generate training observations and check evaluation outcomes. It is absent from the planner's inference path.

## Local demo

From the repository root on the original computer:

```powershell
python scripts/plan_world.py
python scripts/plan_world.py --option case,safe,0.45 --option pouch,risky,0
python scripts/plan_world.py --seed 44 --counted --option case,safe,0.25 --option pouch,risky,0
```

The default story puts a key inside a pouch, the pouch inside a case, and the case in the hall. A bag stays in the hall. Lee moves the case to the office and Sam enters the office. A second observer misses event 6, the move. The model predicts the key is in the office, while the observer still places it in the hall.

Sam's goal is to deliver the key to the garden. The default seed 42 run produced these forecasts:

| Candidate pickup | Predicted delivery | Handling cost | Expected utility |
|---|---:|---:|---:|
| Case, safe | 0.998080 | 0.15 | 0.848080 |
| Pouch, risky | 0.728903 | 0 | 0.728903 |
| Bag | Unavailable | — | — |

At cost 0.15 the planner picked the case. At 0.45 it chose the pouch. The bag fails a supplied availability check because it is in another room. No physical action is executed.

Use `--story`, `--actor`, `--query`, `--goal` and repeated `--option object,safe|risky,cost` flags together for a new problem. Repeat `--miss N` for actions unseen by the other observer. Event numbers start at 1. A custom story without this flag is fully visible. Aim for up to 20 entities, the largest tested size. Use the [supported verbs](../model_core/event_reader.py) with explicit names. The planner does not resolve pronouns, validate every possible action, infer missing steps or search for arbitrary action sequences. It compares supplied pickups followed by walking to the goal. The actor must share a known room with a candidate. A goal already reached, an unknown query location or no positive available utility returns no plan.

## Learned and supplied components

[Network](../model_core/learned_dynamics.py) · [Simulator](../scripts/transition_data.py) · [Training](../scripts/train_dynamics.py)

Each entity has a direct parent and a hidden flag. Parents point to another entity, one of four terminal rooms, or an unknown address. An event encodes its action, actor, item, target and a risk indicator. Each entity receives a one-hot action, three role indicators, its hidden bit and the risk bit. The same 4,502-parameter neural network predicts a hidden logit and a distribution over five possible sources for its next parent:

1. Its previous direct parent.
2. The event's actor.
3. The event's target.
4. Its previously resolved room.
5. Unknown.

The network has two hidden layers of widths 64 and 48 with SiLU activations. Candidate probabilities for the same address are added before the loss. This avoids treating a correct address as wrong when several choices coincide. Training minimizes negative log likelihood of the observed next address plus binary cross-entropy on hidden flags. No label identifies which candidate to copy.

The network learns **which address to write**. The address representation, eligible candidates and graph traversal are supplied. Room lookup follows links by pointer doubling, with cycles and open paths mapped to unknown. This module uses a deterministic graph readout instead of the previous trained soft retrieval block. The event reader sees controlled English only in the demo and language checks. Numeric experiments receive structured actions. A perfect numeric score is evidence about this narrow transition task.

### Observations and training

* Seeds 42, 43 and 44 each generate 2,048 episodes of eight steps in worlds of six entities. Each model has 16,384 observed transitions, including 853–857 risky pickup attempts.
* Each run samples batches of 128 with replacement for 600 AdamW updates at learning rate 0.005. Training and evaluation ran locally on CPU with three threads and PyTorch 2.12.1+cpu.
* Room changes, containment, possession, hiding, loss and missing events follow the toy simulator. A risky pickup succeeds with probability 0.7. The model receives only the risk indicator and observed outcomes. A failed attempt leaves the state unchanged.
* The [pilot](dynamics_pilot.jsonl) saves the final update. The [averaged version](dynamics_averaged.jsonl) takes the arithmetic mean of weights after updates 301 through 600. The averaging change was motivated by the pilot's low probability estimates. Both conditions use the same sampled data and updates per seed.

## Results

### Deterministic generalization

[Evaluation code](../scripts/evaluate_dynamics.py) · [Averaged measurements](dynamics_averaged.jsonl)

A separate generator seed produced 256 episodes of 64 actions each in 20-entity worlds. Every action after the initial state was supplied to the predictor, but previous predictions supplied the state during rollout. No ground-truth correction was applied. The test excludes risky pickup failures.

| Measure per training seed | Outcome |
|---|---:|
| Complete trajectories with every parent and hidden flag correct at every step | 256 / 256 |
| One-step exact states given the actual preceding state | 16,384 / 16,384 |
| One-step exact states when simply copying the preceding state | 2,551 / 16,384 |
| Correct predictions on transitions that actually changed something | 13,833 / 13,833 |

Every pilot and averaged seed achieved these counts on the same test trajectories. Larger worlds and longer histories reuse the same discrete action vocabulary and local rules. The model was not asked to learn new physical laws.

### Different observers

Each of 512 worlds contains a nested object, a container and three moves through distinct rooms. Four input streams see all moves, only the first, only the second, or none. Unseen event arguments are replaced by a special unobserved input. Each model returned all 2,048 last-observed locations correctly. Using the actual final room for everyone got 512 correct. This measures separate observation histories under supplied visibility masks. It does not demonstrate inference of another person's intentions or whether they witnessed an event.

### Choosing between futures

The forecast branches over possible parent addresses for one affected entity at one designated event. It rolls each branch forward and sums the probability mass arriving in each terminal room. Other entities, hidden flags and later actions use the most probable updates. This approximation supports one uncertain write. It does not preserve arbitrary joint uncertainty through multiple stochastic events.

In the first delivery test, an outer container held the target at depths 1, 5 or 12. Among five plans there was a safe and risky version of the same useful pickup and three distractors. Expected delivery success averaged 34.88% for one step, 85.66% for the most likely trajectory and 100% for branching. The duplicate useful option makes that task susceptible to shortcuts.

The [harder comparison](../scripts/planning_tradeoffs.py) gives four distinct containers. One useful container has a safe pickup with a cost and another offers a free risky pickup. Two distractors share these prices and risk flags. All plans include two walks after pickup. Each case uses 20 entities, random address assignments and a path of 2–15 links. The score is the probability of delivery minus the handling cost, paid whether or not delivery succeeds. The independent simulator enumerates success and failure to determine true expected utility. Results describe expected value, not individual realized deliveries.

[Price-grid results](planning_tradeoffs.jsonl) cover 1,024 scenarios per seed, equally divided among safe handling costs of 0.15, 0.25, 0.35 and 0.45. A rational choice switches at 0.30 in this world.

| Policy | Optimal decisions across seeds | Mean true utility |
|---|---:|---:|
| One-step prediction, before walking | 699 / 3,072 | 0.3220 |
| Most likely trajectory | 1,536 / 3,072 | 0.7000 |
| Always choose the useful safe container, with oracle path information | 1,536 / 3,072 | 0.7000 |
| Branching, last update | 2,048 / 3,072 | 0.7250 |
| Branching, averaged weights | 2,816 / 3,072 | 0.7458 |
| Perfect expected-value decision | 3,072 / 3,072 | 0.7500 |

Seed 44 estimated a 78.28% success probability for the risky route after averaging. It selected the risky alternative for all 256 cases at safe cost 0.25, even though the safe route has true utility 0.75 versus 0.70. The apparent number of independent decision types is small. Randomizing the graph does not change the four cost thresholds.

### Can simple counting improve the model?

[Calibration code](../scripts/calibration_audit.py) · [Measurements](calibration_audit.jsonl)

A second test used 2,048 newly generated cases and continuous prices drawn uniformly from 0.10 to 0.50. A simple alternative counts training attempts where failure and success produce distinct parent addresses. It observed 755, 757 and 743 identifiable attempts, estimating rates of 68.61%, 69.75% and 70.39%. This hybrid supplies the two possible pickup outcomes, grip or stay, and uses the observed rate to weight them. It retains learned state updates elsewhere. It assumes the success rate is constant and reliable pickups always work.

| Method | Best decision | Mean utility | Mean loss relative to perfect decisions | Brier score |
|---|---:|---:|---:|---:|
| Learned branch probabilities | 90.07% | 0.74606 | 0.003418 | 0.21481 |
| Counted pickup probabilities | 98.31% | 0.74939 | 0.000090 | 0.21191 |

The ideal mean utility is 0.74948. Brier score is squared probability error against sampled binary outcomes, lower is better. Many changed decisions are close to the tipping point, so the large accuracy difference yields a smaller utility gain. Prefer counted risk for this fixed-probability environment. These results do not justify a constant rate in worlds where risk depends on weight, context or prior failures.

### Language integration

[English test generator](../scripts/planning_stories.py) · [Results](planning_stories.jsonl)

Each seed read the same 128 shuffled controlled-English stories twice. The safe cost changed from 0.18 to 0.42. Every seed correctly located the target, reported the alternate observer's outdated room, excluded the inaccessible option and switched plans on all 128 pairs. These prices are deliberately farther from the boundary than the calibration audit. The same clause forms recur, so this is an integration check rather than an estimate for unrestricted language.

## Reproduction

Run these PowerShell commands in the repository root on a fresh clone. Python with PyTorch is sufficient for the numeric experiments. The repository requirements also install the other project dependencies. Checkpoint directories and result files are exclusively created. Use new paths when rerunning. No local weights or virtual environments are tracked.

```powershell
python -m pip install -r requirements.txt
python scripts/train_dynamics.py --last-iterate --output train/runs/dynamics
python scripts/train_dynamics.py --output train/runs/averaged
python scripts/evaluate_dynamics.py --models train/runs/dynamics --output train/runs/dynamics/pilot.jsonl
python scripts/evaluate_dynamics.py --models train/runs/averaged --output train/runs/averaged/evaluation.jsonl
python scripts/planning_tradeoffs.py --output train/runs/averaged/tradeoffs.jsonl
python scripts/calibration_audit.py --output train/runs/averaged/calibration.jsonl
python -m unittest discover -s tests -v
```

The calibration audit creates a pickup rate JSON file per seed next to its results. The demo reads those files only with `--counted`. For English input, the existing PC has the event-reader weights. On a fresh clone, run the [dynamic training steps](dynamic_world.md#reproduce-the-work) through the event reader before the next commands.

```powershell
python scripts/planning_stories.py --output train/runs/averaged/stories.jsonl
python scripts/plan_world.py
```

For a quick read-only check of the published data:

```powershell
Get-Content research/calibration_audit.jsonl | ConvertFrom-Json |
    ForEach-Object { [pscustomobject]@{ Seed=$_.seed; Cases=$_.n; Learned=$_.learned.optimal; Counted=$_.counted.optimal } }
```

The [regression suite](../tests/test_learned_dynamics.py) checks address permutation, cycles and missing endpoints, duplicate candidates, gradients, immutability under branching, direct branch enumeration, calibrated probability handling and independent scoring. The complete repository suite passed 29 tests.

## Open questions

A harder next experiment should vary success rates with observable context, include two uncertain events in one plan, and compare against a conditional frequency table. A second direction is learning from partial observations without explicit parent labels. The current model sees the whole graph during transition training, and candidate generation already encodes important domain knowledge.
