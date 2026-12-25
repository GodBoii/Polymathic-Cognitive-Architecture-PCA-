# Autonomous delivery planning under changing conditions

December 25, 2026 · [Previous transition model](learned_dynamics.md) · [Progress log](../progress.md)

## What the planner does

Give PCA starting facts, delivery goals and an action budget. It chooses the delivery order, decides whether several targets can travel together, picks a cargo object, finds a route and tries the actions in a simulator. A failed action consumes time. The agent observes what happened and can change its plan. It can also persist experience between invocations.

The earlier planner chose among pickups supplied by the caller. This experiment generates the choices internally. It is autonomous within a small, explicitly defined delivery domain. It cannot invent new action types, design its own objectives, execute physical actions or plan from unrestricted text.

**Main outcome.** Across 288 matched missions, fresh planning completed 224. Retaining reliability counts and successful option signatures while reducing the weight of older observations completed 242. That is a gain of 18 missions, or 6.25 percentage points. The strongest benefit came from planning for failures and repairing plans during an episode. Remembered strategies by themselves made little difference to completion.

## Try the demo

On the original machine run these commands from the repository root. The [reproduction section](#reproduction) explains how to build the local weights on another machine.

```powershell
python scripts/autonomous_delivery.py
python scripts/autonomous_delivery.py --regime certain --jam door/0-1/loaded
```

The default story places a coin and key inside a pouch inside a case. Both need to go to the garden. A book in a crate in the garden needs to go to the office. The courier can hold only one thing. The agent is given no pickup or route options.

In the verified blocked-door run the agent:

1. Picked up the pouch with both the coin and key inside.
2. Tried the hall and encountered a blocked crossing.
3. Changed direction, walked through the office and reached the garden.
4. Dropped the pouch to satisfy two goals.
5. Picked up the book, walked to the office and dropped it.

The run used eight turns, including the failed crossing. In the ordinary default draw a different crossing failed and the agent retried it successfully. Retrying can be cheaper than detouring.

### Supply a mission

```powershell
python scripts/autonomous_delivery.py --story "Sam enters kitchen. Key is inside box. Box is in kitchen." --goals '{"key":"garden"}' --jam door/0-1/loaded --regime certain
```

Use explicit lowercase JSON keys for object names and one of kitchen, hall, garden or office for each goal. Use short placement facts and one starting location for the courier. Specify a custom courier with `--actor`. This entry point accepts static initial conditions. The [temporal interface](dynamic_world.md) supports richer event histories and pronoun resolution separately.

| Argument | Meaning |
|---|---|
| `--goals` | One to three distinct object destinations. An object counts as delivered only when it is in its room and no longer carried. |
| `--budget` | Maximum primitive attempts, including failures. Default 11, allowed 1–24. |
| `--grips` | Optional JSON mapping of cargo names to plain, cloth or metal. The default example defines materials. Custom inputs default to plain. |
| `--regime` | Normal, reversed or certain action reliability, written in lowercase. Hidden from the planner. |
| `--jam` | Always fail a specific grip or undirected crossing. Rooms 0–3 are kitchen, hall, garden and office. Use ascending door numbers and either loaded or empty. |
| `--draw` | Integer for reproducible stochastic attempts. Change it to sample another outcome sequence. |
| `--seed` | Selects the existing learned event and transition checkpoints, 42, 43 or 44. |
| `--memory` | Path to an experience JSON file. Omit for a fresh session. Use a separate path per environment or experiment. |
| `--reuse` | Try a verified remembered sequence before full search. Off by default. |

The response reports completion, termination reason, steps, repairs, immediate switches, strategy recognition and reuse. The per-goal report distinguishes location from completed delivery. The trace includes selected subgoal, cargo, primitive, estimated probability and observed outcome. A zero-step incomplete plan can mean an open location path, insufficient budget, disconnected map or no sufficiently valuable subplan. It does not prove no solution exists.

### Persist a successful strategy

```powershell
$memory = "train/runs/example_$(Get-Date -Format yyyyMMddHHmmss).json"
foreach ($n in 1..3) {
    python scripts/autonomous_delivery.py --memory $memory --regime certain --reuse
}
```

Verified locally in three separate Python processes. Each mission completed in seven actions. The third invocation reused two subplans. The memory file contains the completed episode count, discounted success and failure counts, and strategy frequencies from successful missions. File replacement is atomic. Use one writer per memory file. A failed mission still teaches action reliability but adds no successful strategy.

## Architecture

[Planner](../model_core/hierarchical_planner.py) · [Independent simulator](../scripts/delivery_world.py) · [Language entry point](../scripts/autonomous_delivery.py)

| Level | Decision | Implementation |
|---|---|---|
| Mission | Which unfinished destination should be served next? | Search over unfinished goal objects and their destinations. |
| Cargo | Can one container carry multiple goals? | Enumerate the object and its enclosing containers. Protect already completed deliveries. |
| Route | How can the courier reach cargo and transport it? | Enumerate simple paths around a four-room ring. When carrying cargo, omit pickup and approach. |
| Primitive | Attempt a walk, pickup or release. | Frozen transition model predicts the successful change. The simulator independently checks legality and samples failure. |
| Recovery | Retry, switch plans or stop? | Observe the resulting graph, charge one turn, update reliability estimates and search again with the remaining budget. |

A previous neural network predicts the graph update conditional on a successful action. The hierarchy, route enumeration, goal test, one-item capacity and search objective are supplied algorithms. This stage does not train new neural weights. Runtime learning occurs through outcome counts and successful strategy records. The simulator knows the actual probabilities. The planner receives only observations.

The map is a ring with edges 0–1, 1–2, 2–3 and 0–3. A pickup can select any co-located object or accessible enclosing container. There are no locks or explicit unpacking costs. Objects can be taken directly from open containers. Missing room information prevents pickup. Only a release counts as finishing a carried delivery. The planner cannot temporarily disturb an already satisfied goal to improve a later route. Each option commits to a full delivery unless a primitive fails or the observed graph disagrees with the model.

### Simulating multiple uncertainties

The search evaluates success and failure at every attempted action, including retries. Let an option contain actions indexed from 1 to m, with estimated success probabilities pᵢ. Let Rᵢ be the probability that the first i actions all succeed, with R₀ = 1. For each action i the planner charges 0.002 × Rᵢ₋₁ and adds the value of replanning from the pre-action state weighted by Rᵢ₋₁ × (1 − pᵢ). That failure branch has i fewer turns. The all-success branch contributes Rₘ times the value of planning from the resulting state with m fewer turns.

Completed missions have value 1. Stopping early earns 0.04 times the fraction of goals completed. An unfinished option longer than the remaining budget is excluded. Memoization shares results for the same graph and remaining time within one decision. The search models failures as consuming a turn without moving anything. Future belief updates are not simulated during a search. The real execution loop updates beliefs after each observation. Different goals can therefore interact through both the graph and the shared turn budget.

A unit test checks the analytic value of a plan with two uncertain steps and a guaranteed release. With both probabilities at 0.75, success within three turns is 0.5625. A fourth turn permits one failure and raises success to 0.84375 before action costs. This is a check of the branching arithmetic, independent of the neural model.

### Experience and strategy reuse

The estimator starts with three pseudo-successes and one pseudo-failure. Estimated success after s successes and f failures is (s + 3) / (s + f + 4). Context is the grip material for pickup, or the undirected door and loaded status for movement. Drop always succeeds. Each recent consecutive failure in that context also halves the estimated rate until a success or a new episode. This is an explicit heuristic for abrupt jams.

The discounted policy multiplies previous outcome counts by 0.85 at each episode boundary. It does not decay the prior. Successful strategy records use the starting room, carried status, unfinished object locations, goals and nesting depths. Choices are identified by material, covered goals and relative depths, destination and route. These signatures generalize across address permutations. In the main test they break ties only.

The optional shortcut regenerates legal options and checks that a remembered sequence fits the budget, advances the goals and has at least 0.8 estimated success for each action. If verification fails it returns to normal search. A failed action disables shortcuts for the rest of that episode. Only the first verified option is executed before checking again. The shortcut need not be optimal.

## Evaluation design

All runs were local CPU experiments with one PyTorch thread. Seeds 42, 43 and 44 select different frozen transition checkpoints and stochastic draws. Every policy gets the same sequence of layouts and addresses. Random outcomes are keyed by episode, context and attempt number, so two agents making the same numbered attempt in the same context see the same draw. The simulator checks actions and the benchmark verifies final locations independently. No successful simulated action disagreed with the neural transition predictor in the logged runs.

### Eight policy comparison

[Benchmark](../scripts/benchmark_hierarchy.py) · [Final per-episode data](hierarchy_final.jsonl) · [Original pilot](hierarchy_results.jsonl)

Each seed encounters 96 missions of three types, cycling among mixed destinations, one enclosing bundle and three separate destinations. Budgets are 11, 8 and 14 attempts respectively. Mixed and bundled goals deliberately reward consolidation. At episode 49, material and loaded-door reliability reverse without notification.

| Context | First 48 | Last 48 |
|---|---:|---:|
| Plain grip | 0.90 | 0.90 |
| Cloth grip | 0.96 | 0.35 |
| Metal grip | 0.35 | 0.96 |
| Loaded doors 0–1 and 1–2 | 0.48 | 0.94 |
| Other loaded doors | 0.94 | 0.48 |
| Empty crossing | 0.96 | 0.96 |

Each policy faces 288 missions, for 2,304 total policy runs. Results are descriptive. The 288 missions reuse a small set of layouts and three seeds. They are not independent samples of general planning ability.

| Policy | Completed | Rate | Completions by seed |
|---|---:|---:|---|
| Individual cargo only | 58 | 20.1% | 21 / 20 / 17 |
| Assume no failures during search | 184 | 63.9% | 66 / 62 / 56 |
| Stop at first failure | 68 | 23.6% | 21 / 24 / 23 |
| Fresh risk-aware planner | 224 | 77.8% | 79 / 74 / 71 |
| Retain successful strategy tie-breaks only | 225 | 78.1% | 79 / 75 / 71 |
| Retain counts only | 228 | 79.2% | 74 / 82 / 72 |
| Retain counts and strategy tie-breaks | 228 | 79.2% | 74 / 82 / 72 |
| Discount counts and retain strategy tie-breaks | 242 | 84.0% | 77 / 84 / 81 |

The discounted policy beat the fresh policy on 26 missions and lost on eight. It did worse on seed 42. Its four successive 24-episode blocks across seeds scored 60, 59, 61 and 62 completions out of 72. Ordinary persistent memory scored 58, 61, 53 and 56. The sharpest advantage appeared after the reliability change. There is no claim of monotonic learning.

The fresh planner recovered from at least one failure in 156 successful missions. Stopping on failure is intentionally weak. The risk-blind planner still replans after observing failures. Its comparison with fresh planning better isolates the value of anticipating failure. Individual pickup only completed no mixed or bundled missions under the selected budgets. That contrast measures the utility of carrying containers in these layouts, not the general superiority of hierarchical planning over a compute-matched flat search.

### Saved strategy check

[Paired evaluation](../scripts/check_strategy_reuse.py) · [Final measurements](strategy_reuse.jsonl) · [Pilot measurements](strategy_reuse_pilot.jsonl)

For 48 new mixed missions per seed, two planners start each mission from the same saved experience. Only the full-search run updates the shared history for the following pair. This prevents different choices from silently changing the next comparison. There are 144 pairs.

| Measure | Full search | Verified reuse |
|---|---:|---:|
| Completed | 130 / 144 | 130 / 144 |
| Expanded state and remaining-budget combinations | 92,133 | 80,917 |
| Batched neural predictions | 20,064 | 17,599 |
| Recorded total execution seconds | 13.97 | 11.99 |

The shortcut reused 46 options across 28 missions and reduced search expansions by 12.2%. Every paired success or failure agreed. Verification work is outside the expansion count. The CPU timings were collected in fixed order, with other experiments running, and are indicative only.

A regression test exposed a collision in an earlier strategy signature. When a box and its contents had identical grip material and route, lookup could select a single object instead of the complete bundle. The final signature includes goal coverage and nesting depth. Both comparisons were rerun after this fix. The pilot logs are retained for provenance.

### Forced recovery and language checks

For 12 extra missions per seed, a successful nominal run identified the first door crossed while carrying cargo. The simulator then blocked that crossing in both directions while keeping all other actions reliable. Stopping after failure completed zero of 36. Repair completed 36 of 36, switching the immediate action once per mission. These experiments guarantee a detour on a ring. They do not cover arbitrary obstructions.

The [English integration test](../scripts/check_delivery_language.py) shuffled five starting facts, renamed entities and rotated the start room. Each of 24 stories was used with all three checkpoints. The planner satisfied both goals in all 72 unobstructed trials and all 72 paired blocked trials. This checks the connection between the reader and generated plans within a narrow grammar. [Inspect stories and results](delivery_language.jsonl).

## Reproduction

On a fresh clone, install the repository requirements. Recreate the existing [event reader](dynamic_world.md#reproduce-the-work) and [averaged transition model](learned_dynamics.md#reproduction). Only the latter is required for the numeric benchmarks. The original machine already has both. Models and user experience files stay local.

```powershell
python -m unittest discover -s tests -v
python scripts/summarize_hierarchy.py
$run = "train/runs/hierarchy_$(Get-Date -Format yyyyMMddHHmmss)"
New-Item -ItemType Directory -Path $run
python scripts/benchmark_hierarchy.py --output "$run/missions.jsonl"
python scripts/check_strategy_reuse.py --output "$run/reuse.jsonl"
python scripts/check_delivery_language.py --output "$run/english.jsonl"
python scripts/summarize_hierarchy.py --missions "$run/missions.jsonl" --reuse "$run/reuse.jsonl"
```

The [summarizer](../scripts/summarize_hierarchy.py) requires only Python and reads published data by default. It rejects duplicate and unpaired mission records. [Planner regression tests](../tests/test_hierarchy.py) cover analytic retry values, illegal graphs, goal splitting, unknown locations, impossible budgets, persistent experience, map changes, release of unrelated cargo and blocked routes. All 37 repository tests passed locally.

## Remaining limitations

The planner assumes perfect feedback after actions, simple routes through four rooms, a single courier and one gripper. It has no perception of unreported changes. Search can grow rapidly with more objects and goals. Templates define the hierarchy and allowed actions. The learned transition model, empirical risk estimates and retrieved strategy signatures are separate mechanisms. A useful next comparison would remove the supplied option templates and evaluate a flat search under the same expansion budget, then test partially observable failures.
