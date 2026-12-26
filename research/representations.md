# Learning object categories and reusable relationships

**The main benefit appeared when examples were scarce.** In a follow-up with 12 new seeds, PCA learned a second environment from 24 examples and completed 1,252 of 2,304 deliveries using transferred concepts. Starting from scratch produced 968 completions. At 96 examples the two approaches scored 1,628 and 1,635. Transfer helped the learner get started. The data give no evidence of a lasting advantage at the largest budget.

[Representation learner](../model_core/abstractions.py) · [Concept memory](../model_core/concept_memory.py) · [Simulator](../scripts/latent_world.py) · [Study](../scripts/representation_study.py) · [Paired records](representations.jsonl) · [Summary](../scripts/representation_summary.py) · [Tests](../tests/test_abstractions.py)

## See one decision

Run the [demo](../scripts/representation_demo.py) from the repository root. The first invocation learns and saves source categories and useful groupings. The second loads them and fits the destination rules without source training. Use a fresh filename for each save. Keep the same seed when reloading because the simulator rotates the sensor channels for each seed.

```powershell
python scripts/representation_demo.py --seed 42 --save train/runs/my_concepts.json
python scripts/representation_demo.py --seed 42 --load train/runs/my_concepts.json
python scripts/representation_demo.py --seed 42 --load train/runs/my_concepts.json --examples 24 --case 2
```

In the default case, the gate has no visible readings. Each of four learned identities starts with probability .25. Three controlled probes move the probability of the second category to .772, .955 and .991. PCA predicts delivery probabilities .324, .020, .841 and .080 in boost/brace order 00, 01, 10, 11. It enables boost alone and succeeds. The saved and reloaded runs reproduced this trace. A high posterior can still be wrong when the rules change, as the frozen control below illustrates.

## What PCA learns

The previous [discovery study](discovery.md) named the inputs to the causal learner. Here the learner gets two tracked objects, four frames per object, 16 unnamed real-valued channels, missing readings, two binary controls and the pickup, crossing and spill responses. Neither category labels nor the generating attributes enter training.

1. **Perception.** Fit spherical Gaussian mixtures with one to six categories on the first 160 source pairs. For each count try three initializations and 16 expectation-maximization updates. The likelihood ignores missing cells and shares one identity over the frames of a track. Select the lowest Bayesian information criterion with a uniform category prior and one shared variance. An entirely missing track returns the prior. The source fit chose four categories on 17 of 18 seeds. Seed 56 selected five.
2. **Concept formation.** Generate all binary groupings of the learned categories, excluding empty and constant groupings and counting complements once. Four categories yield seven possible groupings for each object role. For instance, an inferred group may contain categories 1 and 3. The numeric labels are arbitrary. Membership in a useful group can predict behavior even if an individual parcel and gate have never appeared together.
3. **Relationship discovery.** For each sensor, compare input sets of size zero to three drawn from group memberships and controls. With four categories that is 697 explanations per sensor. Use hard category assignments during training. Accumulate exact Beta(1,1) marginal likelihoods for binary responses and the same size penalty as [the discovery engine](../model_core/causal_discovery.py). A test compares the batched calculation against sequential updates. Take the union of groups in the three leading explanations as the transferable vocabulary. Average predictions over competing explanations within the available vocabulary.
4. **Transfer.** Save category centers, variance and selected role-specific groupings. Refit the control effects in the target environment using only this vocabulary and the controls. The source probabilities are excluded from the saved file. Local target experience is separate, so adapting to one destination leaves the source concepts intact.
5. **Hidden-state inference.** At deployment, combine both objects' probability distributions into a joint belief. For each candidate control, predict all eight response patterns. Choose the control maximizing expected information about the pair, observe the response and update the belief by Bayes' rule. Repeat three times. The probes do not consume the delivery budget. They establish evidence about an unobserved gate, without directly revealing its identity.
6. **Planning.** The [consequence learner](../model_core/consequences.py) records successors for response patterns observed during training using the existing [delivery transitions](../scripts/intervention_world.py). Unseen patterns predict no progress. Compute five-turn success probabilities for each possible object pair and control. Average those values under the updated belief, select one fixed control combination and execute a stochastic delivery. A spill requires another pickup. Each new case starts a fresh belief while retaining the learned representation and rules.

This is an integrated experimental path. The English demo and existing checkpoints are unchanged.

## Simulator and protocol

The four underlying types correspond to two hidden bits. In the source environment pickup succeeds with probability .94 when brace equals the parcel's second bit and .22 otherwise. Crossing succeeds with probability .93 when boost equals the exclusive OR of the first bits of parcel and gate and .14 otherwise. Spill probability is .76 when the exclusive OR of the parcel's first bit, gate's second bit and brace is one, and .045 otherwise. The target reverses each condition. Object groupings remain useful, but the best controls change.

Each seed maps the signed bits and their scaled product to a random orthonormal basis in 16 channels. The same mapping serves both environments. Independent Gaussian noise has standard deviation .65 in the source and .85 in the target. Missingness increases from 50% to 65%. Every other test case also loses the entire gate track. Object tracks, their roles and the intervention interface are provided. The learner does not segment raw images.

Training randomly samples 12 ordered type pairs and four controls. Pairs (0,1), (1,3), (2,0) and (3,2) are reserved for testing. The source has 768 examples. The target budgets are nested prefixes of 24, 48 and 96 examples. All methods for each seed share test pairs, tracks, probe uniforms and deployment draws. An additional independent test samples all 16 pairs uniformly, removing the one-to-one pairing in the withheld set. It includes previously seen compositions and is evaluated separately.

## Initial six seeds, 42–47

Each main cell represents 1,152 deliveries, with 576 fully hidden gates. A relation prediction is correct when the forecast identifies whether enabling boost increases crossing probability with brace off. The informed policy knows the true probabilities and chooses the best fixed setting. Its realized outcomes still include stochastic failures.

| Treatment | Source | Target, 96 examples | Target hidden | Target relation correct |
|---|---:|---:|---:|---:|
| Full learner | 837 | 798 | 389 | 1,128 |
| At most two inputs | 266 | 507 | 258 | 608 |
| Lookup per pair and control | 278 | 438 | 172 | 531 |
| One frame at deployment | 835 | 791 | 386 | 1,122 |
| No probes | 667 | 660 | 251 | 866 |
| Three random probes | 840 | 807 | 398 | 1,140 |
| Informed | 854 | 865 | 433 | 1,152 |
| Frozen source response model | — | 414 | 389 | 560 |
| Source encoder, unrestricted group search | — | 798 | 389 | 1,128 |
| Fit everything from target data | — | 798 | 389 | 1,128 |
| Shuffle target outcome vectors | — | 388 | 192 | 604 |

The full learner identified the direction of the crossing effect in 97.9% of target cases. Its mean absolute error across sensor probability changes from toggling each control was .07711, versus .30422 with the two-input limit. The simulator deliberately contains three-way interactions. Its results favor models able to express them.

On the independent test, deliberate probing completed 414 of 576 hidden deliveries, random probing 415 and no probing 266. Mean posterior probability assigned to the real hidden gate rose from .25 without evidence to .83947 with deliberate probes. This metric uses nearest true sensor prototypes only in evaluation. It is a mean probability, not classification accuracy. Random probing reached .82359. There is no consistent delivery advantage for information-directed probes here.

The frozen source control matched the full learner's 389 hidden deliveries while assigning only .00398 mean probability to the true hidden category. Reversed effects can be explained by a different hidden identity. Success alone would conceal this error. With a visible gate the frozen control completed only 25 of 576.

## Transfer replication

On the first six seeds, transfer versus starting fresh produced 662 versus 523 completions at 24 examples, 819 versus 816 at 48 and 798 versus 798 at 96. We then repeated the budget comparison on 12 new seeds, 48–59. A random control retained the source encoder and drew the same number of partitions per role as the learned vocabulary. Each cell below covers 2,304 deliveries.

| Target examples | Transfer learned groups | Transfer encoder only | Train from scratch | Random groups |
|---:|---:|---:|---:|---:|
| 24 | 1,252 | 972 | 968 | 651 |
| 48 | 1,579 | 1,555 | 1,554 | 794 |
| 96 | 1,628 | 1,633 | 1,635 | 920 |

At 24 examples, transferred concepts won on ten seeds, tied on one and lost on one against learning from scratch. The 284 additional completions equal 12.3 percentage points. At 48 examples the margin fell to 25. At 96 it reversed by seven. These are paired simulator outcomes across repeated layouts, not independent samples of real-world tasks.

## Local verification

Python 3.13.3, NumPy 2.4.5 and the project dependencies ran on the local CPU. No external data or neural checkpoints are required. The final ledger contains 306 series of 192 trials, or 58,752 policy executions including controls. Repeated full runs reproduced the ledger byte for byte. All 72 tests passed, including nine new checks.

```powershell
python scripts/representation_study.py --output train/runs/new_representation_study.jsonl
python scripts/representation_summary.py --input train/runs/new_representation_study.jsonl
python scripts/representation_summary.py
python -m unittest discover -s tests
```

Use a new output filename. Each JSONL record contains seed, bench, method, category count, leading input sets in pickup/cross/spill order and the trial list. Each trial stores pair index, action index, success, regret, contrast error, relation correctness, probability assigned to the actual gate and probe history. Pair index is four times parcel type plus gate type. Action index is twice boost plus brace. Regret is the loss of true completion probability against the informed setting. Each probe logs the action and three response bits. Even zero-based trial indices have hidden gates.

## Limits

The same sensor basis, object roles and underlying groupings carry across environments. The system assumes fixed identities during a case, independent responses conditional on identity and control, a maximum of six categories and at most three inputs per explanation. Group search grows exponentially. The mechanism of an unobserved gate is identifiable only under assumptions about the training distribution and the available interventions. Future evaluations should vary the sensor basis between domains and charge probes against the action budget.
