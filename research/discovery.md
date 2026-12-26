# Discovering delivery rules through experiments

PCA selects controlled trials, learns which inputs influence pickup, crossing and spill, and plans short deliveries with the resulting model. It can keep several explanations for each outcome and return to an older one. This is a separate simulator experiment using PCA's legal action transitions. It does not change the default English planner or require a pretrained policy.

[Structure learning](../model_core/causal_discovery.py) · [Consequence learning](../model_core/consequences.py) · [Simulator](../scripts/intervention_world.py) · [Experiment](../scripts/discover_rules.py) · [Trial records](discovery.jsonl) · [Summary](../scripts/discovery_summary.py) · [Tests](../tests/test_discovery.py)

## What is supplied and what is inferred

The test bench exposes six binary settings in order of metal, heavy, wet, tag, boost and brace. It can independently manipulate settings during experiments, subject to a held-out set. During delivery the first four are fixed, and the policy selects the last two once per delivery. The tag never affects a true outcome. Each probe yields three independent binary sensor readings and a successor state from each of four starting states. This is privileged instrumentation relative to an ordinary delivery.

The learner receives the input and sensor columns, available training settings, state indices, terminal goal and five-turn budget. It receives no true probabilities, input groupings, context count, schedule, switch labels or held-out delivery outcomes. The three sensors and the state vocabulary are predefined. The agent learns how the readings affect state transitions and what drives their probabilities. It cannot invent an unmeasured sensor.

The table shows the simulator's hidden probability rules. Each cell gives a condition followed by its probability when true and when false. Digits in schedule codes select one column for each row, in row order.

| Reading | 0 | 1 | 2 |
|---|---|---|---|
| Pickup | boost equals metal, .94 / .20 | boost differs from metal, .90 / .12 | brace equals heavy, .93 / .16 |
| Cross | wet without brace, .17 / .96 | heavy without boost, .19 / .92 | boost differs from wet, .89 / .15 |
| Spill | heavy without brace, .78 / .04 | boost and wet, .86 / .05 | metal differs from brace, .72 / .03 |

For instance, in environment 000 a heavy parcel has a .78 spill probability without a brace and .04 with one. In 111 the brace has no direct effect on spills. Wet conditions and boost now determine that risk. This reversal of which variables matter tests whether the learner can revise its explanation.

## Learning and action

1. **Generate explanations.** For each reading, enumerate the constant model, six single inputs and fifteen input pairs. Each input assignment has independent Beta(1,1) counts. A parent set of size k has prior weight proportional to 2 raised to minus k. Update each explanation's log weight by the predictive probability of each observation. The report names the highest posterior parent set. Forecasts average over all 22 candidates within the selected context.
2. **Choose experiments.** For each allowable setting and reading, compute entropy of the average probability minus average conditional entropy over candidate models and contexts. Add a weighted bonus of 0.5 divided by the cell count plus one, including prior counts. Sum across readings and randomly break numerical ties among maxima. This is an uncertainty heuristic, with no access to the simulator's true probabilities.
3. **Reuse, revise or replace.** Compare the current context, stored alternatives and a fresh model by sequential predictive evidence. With one stored context the prior is .90 current and .10 new. With more, allocate .80 current, .10 across older alternatives and .10 new. Only the winner keeps the batch updates. Each output can select a different winner. A previously unseen rule can therefore coexist with earlier rules. The archive has no preset number of slots or pruning policy.
4. **Check for a switch.** The split treatment also tests cuts after probes 4, 8, 12, 16, 20, 24 and 28. It compares an intact batch to a prefix consolidated separately followed by a suffix. Prior odds of any cut are 1 to 4, shared across seven cuts. This approximate evidence comparison selects at most one common cut after all 32 probes. Prefix consolidation makes a hard context choice. It cannot repair experimental decisions already made during that batch.
5. **Learn consequences.** Record observed successor states for each of eight possible sensor patterns. Unseen combinations predict no movement. For instance, a spill from the loaded starting state drops the parcel back at the source even if the crossing sensor succeeded. A new pickup is then required. A successful crossing with no spill still needs a release. The test suite checks the learned transition table against an independent probability calculation once all patterns have been observed.
6. **Deploy.** Assuming independent sensor forecasts, weight the learned successor table by pattern probabilities and propagate the probability of reaching the goal for five turns. Choose the boost and brace combination with highest predicted success. The evaluator separately computes the best fixed setting from the true probabilities and exact transition rules. It uses matched random draws to execute both choices.

## Protocol

The design enumerates binary tuples lexicographically. Four of the 16 combinations of metal, heavy, wet and tag are excluded from training with every possible boost and brace setting. Their binary codes are 0000, 0111, 1010 and 1101. That leaves 48 experimental settings and 16 test settings. Testing never updates the learner. Passive sampling further limits the training set to the 12 settings where tag equals metal and boost equals wet. This deliberately creates ambiguity. Its comparison with interventions also measures the benefit of wider coverage.

Each run contains ten reviews with 32 probes per review. Each review evaluates all four held-out conditions with four five-turn deliveries per condition. Seeds 42–47 share the same layouts and hidden mechanisms, with different draws. Conditions share sensor uniforms at equal probe positions and delivery draws at equal test positions. The simulator resets between probes. The data are correlated within streams and across treatments.

| Schedule | Environments at ten reviews | Switch placement |
|---|---|---|
| Stable | 000 throughout | None |
| Joint | 000 000 111 111 222 222 000 000 111 111 | Between batches |
| Partial | 111 111 211 201 202 102 112 111 000 111 | Between batches, including one-output changes |
| Offset | 000 111 111 222 222 000 000 111 111 222 | After 13, 21, 8, 17 and 24 old probes in changing batches |
| Irregular | 222 222 000 111 111 000 222 222 111 000 | After 19, 6, 26, 11, 15 and 22 old probes in changing batches |

The initial pilot used the simulator's known state consequences for planning. The published run replaces that shortcut with observed transitions for every treatment. The offset pilot exposed failures on mixed batches. The split comparison and irregular schedule followed that observation. Random sampling with the same split check was added as a matched control. The offset results are exploratory.

## Results

The final run contains 2,100 review records across six seeds, five schedules and seven treatments. They cover 67,200 experimental probes and 33,600 held-out policy deliveries, plus paired informed comparisons. The informed outcome is repeated across methods. Each method gets 960 deliveries per schedule.

| Method | Stable | Joint | Partial | Offset | Irregular |
|---|---:|---:|---:|---:|---:|
| Passive correlated observations | 807 | 649 | 624 | 555 | 569 |
| Random experiments | 952 | 736 | 731 | 600 | 575 |
| Active, pool all observations | 952 | 604 | 612 | 515 | 611 |
| Active, discard replaced contexts | 952 | 735 | 721 | 585 | 577 |
| Active with archive | 952 | 742 | 729 | 629 | 576 |
| Random with archive and split check | 952 | 730 | 731 | 655 | 618 |
| Active with archive and split check | 952 | 742 | 729 | 666 | 634 |
| Informed setting choice | 952 | 747 | 736 | 731 | 744 |

The strongest gain on mixed batches came from separating old and new evidence. Splitting raised active completions from 1,205 to 1,300 out of 1,920. With the split check held constant, deliberate selection gained 27 completions over random probes. The active split method still trailed informed selection by 175. On partial changes alone, random probes completed two more deliveries than active probes.

### Did PCA recover the right causes?

Each pair of schedules gives 360 input-set checks per treatment, one per reading, review and seed. An exact match requires every true parent and no extras. The evaluator derives truth by flipping each input over the complete simulator grid. Effect error is the mean absolute difference between predicted and true changes in sensor probability when toggling boost or brace, holding the other five inputs fixed on held-out conditions. It measures conditional intervention contrasts. A value of .05 means five percentage points of absolute error on average.

| Method | Joint + partial exact | Effect error | Offset + irregular exact | Effect error |
|---|---:|---:|---:|---:|
| Passive | 122 | .21218 | 78 | .29167 |
| Random | 345 | .06195 | 200 | .24330 |
| Pool | 196 | .23328 | 118 | .30142 |
| Replace | 338 | .06870 | 187 | .24480 |
| Active | 353 | .05570 | 227 | .21477 |
| Random with split | 344 | .06472 | 245 | .18039 |
| Active with split | 353 | .05557 | 250 | .15864 |

The active split method detected 55 of 66 within-batch changes and placed 53 within three probes of the true switch. It raised three false alarms in the other 234 reviews, all on schedules with between-batch changes. These are retrospective estimates. The learner does not announce a change immediately when it occurs. The inert tag appeared in eight selected explanations on mixed batches and none on joint or partial batches for this treatment.

On the joint schedule, the unsplit active method created 54 slots across six seeds and three outputs, exactly three per output per seed in the observed run. It selected archived alternatives 36 times. Stored explanations improved combined joint and partial completions by 15 over discarding replaced contexts. On the stable schedule the active method used only its 18 initial slots. Counts alone cannot establish that a recalled explanation is correct, hence the separate parent and effect checks.

The summary's mse field averages squared sensor probability error on the 16 withheld settings. Regret is the average loss in true completion probability relative to the informed fixed setting. On mixed batches, active splitting lowered regret from .13527 to .08622. The matched random split control reached .10416.

### Scope and failures

This test supports causal claims within a controlled simulator with independent manipulation and known ground truth. The hypothesis family contains all the true mechanisms by design. It excludes causes involving three or more inputs, latent confounders and direct dependencies among sensors. The state mapping is deterministic and fixed even when sensor probabilities change. The experiment has one parcel, one route and a fixed choice of controls per deployment. Six seeds repeat the same underlying rules. These results do not establish general causal reasoning, or a statistically reliable advantage over random experimentation in every environment.

## Reproduction

Python 3.13.3 and NumPy 2.4.5 ran locally on CPU. Install the repository requirements for the shared PCA modules. No checkpoint download or GPU is needed. Run from the repository root with a fresh output name.

```powershell
python scripts/discovery_demo.py --schedule irregular --mode split --seed 42 --cargo 7
python scripts/discover_rules.py --output train/runs/discovery_new.jsonl
python scripts/discovery_summary.py --input train/runs/discovery_new.jsonl
python scripts/discovery_summary.py
python -m unittest discover -s tests
```

The [live demo](../scripts/discovery_demo.py) prints selected inputs, posterior support, inferred boundaries, action choices and predicted differences when toggling each control. The summary defaults to the published JSONL. Each row identifies a seed, schedule, method and zero-based batch. Trials contain setting index and the three sensor bits. Predictions follow held-out condition order with boost and brace in binary order 00, 01, 10, 11. Choices index those four options. The report describes the last segment after a split. Its event counts exclude prefix decisions. Confidence is the selected context probability, and support is the leading input set probability within that context.

The final seven-treatment ledger reproduced byte for byte on a second full local run. All 63 repository tests passed, including eight discovery checks.
