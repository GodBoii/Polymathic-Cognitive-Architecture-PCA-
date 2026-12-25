# Learning to plan with demonstrations, returns and simulation

December 25, 2026 · [Earlier planner](hierarchical_planning.md) · [Progress](../progress.md) · [Raw mission records](learned_missions.jsonl)

## Decision

Use the learned value ranker when simulation is expensive. Use full lookahead for the best completion rate among the learned policies tested. Keep the previous hierarchical search available. It won the stricter layout comparison. Neither learned compute gate established a convincing advantage over random allocation at a similar budget.

The new path learns a preference over cargo and destination pairs, predicts whether a proposed delivery will lead to mission success, and estimates whether a mission warrants additional simulation. It extracts reusable programs from primitive demonstrations. It can inspect candidate rooms when an object's location is hidden. The separate online experiment updates source probabilities from observations as the environment changes.

The environment still supplies actions, legal moves, room maps, addresses, delivery goals and the deadline. A neural network ranks a finite set of possible subgoals. The system does not invent a physical action language, learn an unconstrained search algorithm or understand arbitrary natural language.

## Run locally

On the original machine, from the repository root:

```powershell
python scripts/learned_delivery.py
python scripts/learned_delivery.py --mode value
python scripts/learned_delivery.py --mode budget
python scripts/learned_delivery.py --hide crate --prior '{"garden":0.8,"hall":0.2}' --regime certain --budget 20
python scripts/planning_summary.py
```

The default courier needs to deliver a coin and key to the garden and a book to the office. In the verified seed 42 run, full lookahead evaluated 16 candidate continuations and completed all three goals in ten primitive attempts. The value-only policy used no candidate rollouts and finished in 14. These examples use paired simulator draws. They are individual demonstrations, not average performance.

The hidden demo removes the crate's location after the reader has encoded the initial scene. Its true location is retained only for the simulated sensor. The courier checked the hall on its way to the garden, received a negative observation, then found the crate in the garden. It completed the mission in 13 total actions with reliable movement. Partial observation here means hiding one directly located object. The underlying English sentence is available to the scene builder, not to the inspection planner.

### Controls and output

Use the same controlled-English placement facts and JSON goals as the [earlier CLI](hierarchical_planning.md#supply-a-mission). Select `--map ring`, `line` or `star`. Custom stories require explicit `--goals`. The other inputs include `--actor`, `--grips`, `--budget`, `--regime`, `--draw` and `--seed`. Checkpoints are local under `train/runs`.

| Mode | Decision |
|---|---|
| greedy | Execute the highest imitation score until the proposed skill finishes or fails. |
| primitive | Use the same proposal model but commit only the first action, then decide again. |
| value | Rank by predicted return plus 0.10 times the log proposal probability. |
| no_value | Simulate the best four proposals with terminal and immediate progress scores, omitting the learned continuation value. |
| lookahead | Simulate the best four proposals and estimate remaining mission value. This is the demo default. |
| adaptive | Use the first learned gate to select greedy or lookahead for a complete mission. |
| budget | Use the second gate to select value or lookahead. This experimental mode requires the additional budget checkpoint and a fully visible mission. |

The JSON records the chosen cargo, destination, predicted return and proposed primitive sequence. The execution trace records what was actually attempted. A failed pickup or walk interrupts the sequence. A rerun may select the same goal or switch. The simulation count measures candidate programs evaluated, not neural calls, wall time, FLOPs or physical actions. The reported predicted return is a learned score trained on demonstration outcomes. Do not treat it as a calibrated probability for every alternative.

## What was learned

### 1. Search demonstrations and reusable skills

[Task generation](../scripts/planning_dataset.py) · [Skill library and scores](../model_core/planning_policy.py) · [Training records](planning_training.jsonl)

A breadth-first teacher searches legal walk, pickup and release primitives on four-room ring maps. It receives no candidate transport programs or preferred delivery order. It solved all 400 training tasks, selected by indices 1000–1399. Transitions for this deterministic teacher are explicit. The teacher does not run in the learned policy's inference loop.

A supplied segmentation rule ends a segment at each release. Mining replaces object IDs with parameters and collapses repeated walks into a variable-length shortest route. It counts complete segments and interruption suffixes, retaining patterns seen at least five times. The resulting programs were:

| Canonical program | Occurrences including suffixes |
|---|---:|
| walk → drop | 1,194 |
| pick → walk → drop | 934 |
| drop | 934 |
| walk → pick → walk → drop | 524 |

Counts overlap. They do not represent distinct missions. The pilot omitted standalone release. When the one-step control reached its destination while carrying an item, it could not propose dropping it there. I corrected the mining rule, added intermediate-state supervision and a regression test, retrained all models and moved the main evaluation to new indices. The pilot is excluded from the published comparison.

The library learns which sequences recur under a chosen representation. Release boundaries, verb meanings, object binding and route grounding are supplied. The primitive control uses the same learned subgoal generator. It tests the cost of repeated decisions, not independent discovery of an action vocabulary.

### 2. Neural subgoal scoring and value prediction

[Training driver](../scripts/train_planning.py) · [Learned execution](../model_core/learned_planner.py)

For each decision, enumerate feasible object and room pairs, including irrelevant cargo, and ground a compatible mined program. The ranking network sees 18 relational features, including goal coverage, nesting relationships, distance, remaining turns and local estimates of failure risk. It receives no absolute object names. Its shared encoder has hidden widths 48 and 32, with separate proposal and value heads. The model including the first compute gate has 2,691 parameters.

Each seed executes 400 demonstrations four times. One repetition uses reliable actions and three use stochastic actions with deadlines of 8–14 attempts. The training simulator retries failed actions within the budget. The three seeds yielded 4,800 executions, including 2,831 successes and 1,969 failures. There were 43,678 labeled decision records across seeds. Intermediate states whose demonstration target could no longer be grounded within the deadline are skipped.

Training uses 600 AdamW updates per seed, batches of 96 and a learning rate of 0.006. The proposal loss is cross-entropy against the teacher's next cargo and destination. Binary cross-entropy predicts the eventual success of the demonstrated continuation. This is supervised imitation and return prediction. It is not online policy-gradient training. The value head is trained on chosen teacher actions, so scores for other proposals may extrapolate poorly.

### 3. Imagining alternative futures

The frozen [transition model](learned_dynamics.md) predicts the all-success result of each proposed program. Shorter programs are padded with an unobserved event. The lookahead rank adds predicted continuation value, 0.12 per completed goal and a relative imitation term, then subtracts 0.08 per estimated extra retry turn. The continuation is the value of the next highest-proposal action in the simulated state. Terminal completion gets value one. Retry overhead is the sum of 1/p − 1 over steps under the current reliability estimates.

This is one level of alternative simulation. It does not explicitly branch over every sequence of failures like the earlier search planner. The runner observes actual outcomes, updates context counts within the episode and replans on failure. No cross-episode strategy counts from the previous benchmark are loaded.

## Visible mission results

[Evaluation driver](../scripts/evaluate_planning.py) · [All trials](learned_missions.jsonl) · [Summarizer](../scripts/planning_summary.py)

Each domain uses 120 scenarios per model seed and three seeds, 42–44. The seeds share layouts and use distinct action draws. All methods see the same scenario and context-based random draws within a trial. The training map is a ring with seven entities and a 14-action budget. Transfer maps are a line and a star, each with nine entities, deeper containers and a 17-action budget. The larger budget is a deliberate design choice. Compare methods within a map. Differences between maps also reflect changes in topology, nesting and budget.

| Method | Ring / 360 | Line / 360 | Star / 360 | Total / 1,080 | Candidate simulations |
|---|---:|---:|---:|---:|---:|
| Greedy imitation | 267 | 268 | 304 | 839 | 0 |
| Replan every primitive | 268 | 267 | 306 | 841 | 0 |
| Value ranking | 273 | 276 | 331 | 880 | 0 |
| Simulation without continuation value | 270 | 284 | 331 | 885 | 22,079 |
| Full lookahead | 275 | 290 | 337 | 902 | 21,903 |
| First learned gate | 265 | 279 | 325 | 869 | 9,766 |
| Random routing | 268 | 280 | 320 | 868 | 9,679 |

Lookahead won 76 paired comparisons and lost 13 against imitation. Its completion rate was 83.52% versus 77.69%. It also won in aggregate for each training seed. The learned continuation improved aggregate completions by 17 over the same lookahead heuristic with that term removed. These comparisons do not isolate the model from all the supplied features and heuristics.

Committing to the mined program reduced proposal decisions from 13,233 to 6,001 relative to reconsidering every primitive, a 54.65% reduction. It finished two fewer missions. The evidence favors reduced decision work, not a success advantage for the longer commitments.

### Layout overlap and a stricter test

[Canonical layout audit](../scripts/check_layout_transfer.py) · [Audit and comparison records](layout_transfer.jsonl)

Different random indices can still describe the same world. The audit canonicalizes each room's rooted containment forest, sorting siblings and retaining actor identity and destinations. Ignoring grip materials, 63 of the 120 primary ring scenarios matched a training layout, and 86 matched training or first-gate examples. The second ring test had 73 of 160 training matches and 125 matches including its gate dataset. With grip materials retained there were zero exact matches in either test. The broad ring numbers therefore measure a mixture of familiar and unfamiliar structures.

For the stricter comparison I removed layouts used in training, both gate datasets, the pilot ring and the two published ring splits. I selected 48 distinct remaining structures and ran all three seeds on them. Numbered rooms are preserved. The filter does not remove every possible graph symmetry or equivalent policy feature vector.

| Method | Completed / 144 |
|---|---:|
| Imitation | 90 |
| Primitive commitment | 90 |
| Value ranking | 92 |
| No continuation value | 97 |
| Full lookahead | 99 |
| First gate | 95 |
| Earlier hierarchical search | **104** |

The earlier planner remains competitive. It can enumerate alternative routes, whereas the mined programs use a single shortest path. On the smaller first-12-per-domain search comparison from the main grid both full lookahead and hierarchical search completed 88 of 108. Neither comparison matches compute. The strict sample was selected after the overlap audit and may overrepresent unusual structures. The line and star tests also share underlying delivery rules and motifs with training.

## Does the model know when to think longer?

[First gate](../scripts/fit_imagination_gate.py) · [Training gains](imagination_gate.jsonl) · [Second experiment](../scripts/budget_experiment.py) · [Second results](planning_budget.jsonl)

The first gate trains on 300 separate paired missions per seed. It predicts the difference in binary outcomes between full lookahead and imitation. Inputs include proposal confidence, margin, candidate count, deadline, predicted return and retry cost. The cutoff is the training gain score's 67th percentile. The chosen mode is fixed for the mission. The evaluation distribution need not route one third of missions.

It routed 471 of 1,080 missions to lookahead. A randomized baseline selected the same number within each seed and domain from the paired outcomes. The learned gate won 15 and lost 14 against this draw. It reduced simulations by 55.41% relative to always looking ahead, but lost 33 completions. It was also worse than simple value ranking, which used no rollouts.

A second gate used 600 more training comparisons per seed and richer top-four features. It chose between the stronger value-only and full lookahead policies. Evaluation used 160 new scenarios per seed per domain.

| Second comparison | Completed / 1,440 | Candidate simulations |
|---|---:|---:|
| Value only | 1,176 | 0 |
| Adaptive | 1,190 | 12,085 |
| Always look ahead | 1,210 | 29,651 |

The gate sent 564 missions to full lookahead. Random allocation within each seed and domain at those counts has an expected 1,185.76 completions, calculated from the two paired policies. The observed advantage of about four missions is weak. The gate saved 59.24% of simulated candidates relative to full lookahead. This is not a measured latency improvement. These tradeoffs motivated keeping full lookahead as the demo default.

## Hidden objects and uncertain beliefs

[Online inspection experiment](../scripts/check_observation_learning.py) · [Outcome stream](observation_learning.jsonl)

One root container is masked with the unknown address. The planner sees two adjacent candidate rooms. A noiseless sensor reveals whether the object is present only when the courier enters a candidate room. The planner removes negative observations and recomputes the inspection route. Its dynamic program minimizes expected walking distance under the supplied prior, including intermediate observations. Failed crossings use budget and update reliability counts. On finding the root, the agent writes the observed location and runs the adaptive delivery policy. No hidden room ID is supplied to the policy.

The first control chooses the closest candidate, breaking ties by room number. Both candidates are initially adjacent, and the higher-numbered candidate is the one assigned 80% probability. This setup deliberately tests a priority ordering. It does not establish a general solution to partial observability.

| Prior condition | Nearest-first completions | Belief-based completions | Mean search actions, nearest / belief |
|---|---:|---:|---:|
| Correct 80/20 prior | 226 / 360 | 260 / 360 | 2.71 / 1.48 |
| Reversed distribution, prior unchanged | 256 / 360 | 233 / 360 | 1.46 / 2.74 |

The logged `inspections` field counts movement attempts during inspection, not sensor calls. The root was found in every episode. Completion also depends on the courier's position and remaining time. These two conditions use different task draws. Within each condition the methods are paired.

In a separate stream of 200 missions per seed, the true probability of the higher-numbered room switches from 0.8 to 0.2 halfway through. The online estimator starts at effective counts 4 and 1. After an observed location, it multiplies counts by 0.9 and adds one to the observed room class. It sees no change-point signal. The informed control knows the current distribution, not the true location.

| Method | Whole stream / 600 | After reversal / 300 | Mean search actions | Probability Brier score |
|---|---:|---:|---:|---:|
| Fixed starting prior | 418 | 188 | 2.09 | 0.3440 |
| Online counts | 443 | 213 | 1.52 | 0.1781 |
| Informed prior | 447 | 217 | 1.47 | 0.1600 |

The online improvement came from updating a small frequency model. This leaves the neural weights unchanged. The command-line demo uses an explicit prior per invocation. The multi-episode update lives in the separate stream experiment.

## Reproduction

All experiments ran locally with CPU PyTorch 2.12.1. The policy training driver uses two threads, and the gate and evaluation scripts use one. No remote model, external dataset or GPU is required. Trained weights stay under the ignored `train/runs/learned_planning` directory. The Git history contains code, training metadata and measured outputs.

For a clean clone, install dependencies, build the averaged transition model, then run the following commands from the repository root. The event reader is only required for the English demo. To create it, follow the [dynamic reader setup](dynamic_world.md#reproduce-the-work) through the event reader training command. Skip existing training stages on the original machine. The scripts intentionally refuse to overwrite their own training outputs.

```powershell
python -m pip install -r requirements.txt
python scripts/train_dynamics.py --output train/runs/averaged
python scripts/train_planning.py
python scripts/fit_imagination_gate.py
python scripts/budget_experiment.py --output train/runs/learned_planning/budget.jsonl
python scripts/evaluate_planning.py --output train/runs/learned_planning/missions.jsonl
python scripts/check_layout_transfer.py --output train/runs/learned_planning/layouts.jsonl
python scripts/check_observation_learning.py --output train/runs/learned_planning/observations.jsonl
python scripts/planning_summary.py --input train/runs/learned_planning/missions.jsonl
python -m unittest discover -s tests -v
```

On an existing installation, rerun evaluation with a fresh path for each output and leave the trained policy and gates in place. The checked-in [summary tool](../scripts/planning_summary.py) reads the published primary records by default and requires only the standard library. It rejects duplicate trial IDs. Raw trial records contain the seed, domain, scenario index and mode-specific outcomes. The summary reports success counts, decisions, candidate simulations, physical actions and the first decision's value prediction error. The strict layout file begins with a metadata record followed by 144 comparisons. The second gate file contains aggregates per seed and map. The observation stream records every decision and outcome.

The repository suite passed 45 tests, including [eight new checks](../tests/test_planning_policy.py) for primitive demonstrations, variable-length skill binding, release after interruption, masking, batched prediction, negative observations, unreachable sources and layout canonicalization.

## Limits and next experiment

The learned planner can issue irrelevant or unhelpful subgoals. It has a bounded action budget and no guarantee of optimality. It relies on known maps, a fixed primitive vocabulary and hand-designed relational features. The belief test uses one uncertain object and perfect observations. It does not infer arbitrary hidden worlds. Scores across seeds reuse task layouts and should not be interpreted as independent human-language tests.

The best follow-up is a prospective comparison on procedurally generated maps with more rooms, unseen object configurations, randomized material reliability and a fixed computation budget. Freeze the layouts before training. Compare the value-only policy, learned simulation allocation, a simple uncertainty threshold and the earlier search planner at matched wall time.
