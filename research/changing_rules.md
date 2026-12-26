# Continual learning when rules change

PCA learned separate estimates for recurring grip and loaded-door conditions. Across the three regular switching schedules it completed **700 of 1,080 missions**, compared with 690 for discounting earlier outcomes. Its strongest result was more accurate forecasting after a familiar condition returned. The first mission after a change exposed a cost of that memory.

[Rule memory](../model_core/rule_memory.py) · [Simulator](../scripts/delivery_world.py) · [Experiment](../scripts/changing_rules.py) · [Trial records](changing_rules.jsonl) · [Analysis](../scripts/rule_summary.py) · [Tests](../tests/test_rule_memory.py)

## What changes

Every mission uses the same four-room ring, primitive actions and release-based goals as [self-practice](self_practice.md). The simulator changes probabilities between missions. Only the informed comparison receives the true probabilities. No learner receives the phase, switch time, schedule, or correct context assignment.

| Action | Normal | Reversed |
|---|---:|---:|
| Pick cloth | .96 | .35 |
| Pick metal | .35 | .96 |
| Loaded crossing on 0–1 or 1–2 | .48 | .94 |
| Other loaded crossing | .94 | .48 |

Plain pickups stay at .90, empty crossings at .96 and releases at 1. The grips-only and doors-only regimes reverse just the named family.

## Learning procedure

Each family has two possible contexts with separate success and failure counts per action key. A context begins with a Beta(3,1) prior for each key. The first observed mission for each family is assigned to its first context. For each later observation, multiply both context probabilities by the likelihood of the outcome under their current rates and normalize. The planning features use the probability-weighted rate. An unexpected cloth pickup can therefore change the estimate for metal before another metal pickup occurs. It cannot directly change the door belief.

At mission end, add the family's outcomes to its most probable context. Preserve the other context's counts. For a previously observed family with posterior probability p of context two, the next prior is 0.04 + 0.92p. This assumes a 4% switch chance per boundary. The learner never receives the actual schedule. Empty crossings use pooled counts. The planner still commits to an option and retries failed actions until success or timeout, so a changed belief affects the next option choice.

All six treatments start from the same local replay-trained ProgressModel and skills for a given seed. Each stream starts fresh and continues across every boundary.

- **Reset** starts a new count table each mission.
- **Pooled** accumulates all counts equally.
- **Decay** multiplies prior observed counts by .85 each mission, as in the earlier [hierarchy experiment](hierarchical_planning.md).
- **Contexts** uses the two-context method above with frozen network weights.
- **Online** adds two AdamW steps after each mission with records, learning rate .0005. Each batch has 64 option examples, half sampled from a uniform reservoir of 256 earlier examples when available. The target remains four times net released goal gain per turn. It starts with an empty reservoir and never updates from future missions.
- **Informed** supplies exact success probabilities to the frozen network. The network can still choose a poor plan, so this comparison gives no optimality bound.

## Experiments

Each cell reports completions out of 360, from 120 consecutive missions on each of three seeds (42, 43, 44). The first four schedules use five 24-mission blocks. N means normal, R reversed, G grips only, and D doors only.

| Method | Stable N | Joint NRNRN | Reverse RNRNR | Partial NGRDN | Uneven RGNRNGR |
|---|---:|---:|---:|---:|---:|
| Reset | 199 | 219 | 209 | 208 | 202 |
| Pooled | 227 | 214 | 219 | 213 | 204 |
| Decay | 230 | 230 | 235 | 225 | 233 |
| Contexts | 229 | 235 | 237 | 228 | 236 |
| Online | 226 | 236 | 238 | 226 | 237 |
| Informed | 229 | 239 | 246 | 230 | 243 |

The uneven schedule was added after the initial experiment. It used 17, 9, 29, 12, 21, 8 and 24 missions on a second sequence of generator indices. Contexts won seven paired missions against decay and lost four. On the three regular changing schedules it won 15 and lost five. Online and contexts tied at 700 there. This gives little reason to pay for ongoing neural updates on this task. Stable conditions favored decay by one delivery over contexts. Pooled counts gave the best stable probability estimates among uninformed learners (mean squared error .00526 versus .00812 for contexts).

## Adaptation and retention

Before each mission, log the forecast for cloth, metal and all four loaded doors, regardless of which actions the policy later chooses. Score squared distance to the true simulator probability, averaged across probe keys and trials. This measures probability estimation error, distinct from error against binary samples. Lower is better.

| Regular changing schedules | Decay | Contexts | Online |
|---|---:|---:|---:|
| All six keys throughout | .04005 | .02314 | .02318 |
| Changed keys on first mission after switch | .17239 | .22165 | .22128 |
| Changed keys on missions 2–5 | .10799 | .06126 | .06119 |
| Changed keys on last three missions of block | .01750 | .00843 | .00842 |
| Unchanged keys during partial switches | .01394 | .00625 | .00622 |

The new memory held a stronger belief in the previous rules on the first mission. After observing outcomes its estimates recovered faster. Looking only at the two joint reversal schedules, error on missions 2–5 was .07061 for the first unfamiliar reversal and .05166 when an earlier regime returned. Decay scored .10892 and .10264 respectively. This is consistent with reuse. Later blocks also have more accumulated evidence, so the comparison cannot isolate recall from extra practice.

## Reproduction and data

Local runs used Python 3.13.3, PyTorch 2.12.1 CPU and one PyTorch thread. Install project dependencies. For a fresh clone first run `python scripts/self_practice.py` to create the ignored replay checkpoints. Skip that step if they already exist. Use a fresh output filename each time.

```powershell
python scripts/changing_rules.py --output train/runs/rules_new.jsonl
python scripts/rule_summary.py --input train/runs/rules_new.jsonl
python scripts/rule_summary.py
python -m unittest discover -s tests
```

The default summary reads the published file. Its wins and losses compare each method with decay on the same seed, schedule and mission. Each of 90 lines stores one stream. The 120 ordered trial arrays contain success bit, turn count, then six probabilities rounded to six decimals in order of cloth, metal, loaded 0–1, 1–2, 2–3 and 0–3. Full reruns reproduced the file byte for byte.

Regular schedules share indices 0–119 and uneven uses 120–239. Tasks come from make_task(500000 + index). Odd indices retain the standard 14 turns. Even indices have 12 turns, no plain grips and opposite materials on the two nested containers. The simulator uses seed × 1,000,000 + index with common draws per action key and attempt. Layouts can recur. The 10,800 policy executions share tasks and randomness and are correlated within streams. Three seeds do not establish a general advantage.

## Persistent English demo

The [English CLI](../scripts/learned_delivery.py) also needs the [event reader](dynamic_world.md#reproduce-the-work) and [dynamics](learned_dynamics.md#reproduction) checkpoints. Reuse one file across calls, with a different draw per mission.

```powershell
$memory = "train/runs/demo_rules.json"
$draw = 7
foreach ($rule in "normal", "grips_only", "reversed", "normal") {
    python scripts/learned_delivery.py --mode replay --rule-memory $memory --regime $rule --draw $draw --hide crate --budget 20
    $draw++
}
```

The demo saves context counts, beliefs and episode count atomically after each mission, including failures. Use one writer per file. The next_rates field samples the forecasts for the following mission. Choose a new file to start fresh. This option supports recent, replay and novelty checkpoints. The CLI keeps neural weights frozen. The online neural treatment runs only in the experiment. Four separate demo processes with a fresh file completed the example and advanced its episode count from one to four.

## Limits

The family grouping, two-context capacity, switch prior, graph, actions and goal features are supplied. The experiment changes action reliability only. It does not learn new action semantics or infer arbitrary physical laws. The next test should change one door independently and introduce a third reliability pattern to measure when grouping evidence causes harmful interference.
