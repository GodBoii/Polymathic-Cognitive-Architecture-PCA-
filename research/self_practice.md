# Learning from delivery attempts

Can PCA learn which container to move without seeing an expert plan? In the four-room simulator, yes. A simple rule using the same features still won by one mission in the best comparison.

## What PCA learned

[Training driver](../scripts/self_practice.py) · [Scorer and replay](../model_core/self_practice.py) · [Measurements](self_practice.jsonl)

Each seed began with 256 random walks through legal actions on ring maps with reliable execution. At each release the miner kept segments that displaced an object. It compressed repeated walks and counted suffixes with at least five occurrences. All three seeds found four patterns, including a standalone release and a walk, pickup, walk and release sequence. The environment supplies legal actions. We supply the release boundary, pattern interpreter, shortest routes and goal representation. No expert trajectories or pretrained weights enter this training.

The agent then attempted 256 ring, 256 line and 256 star missions in that order under normal stochastic failures. Budgets were 14, 17 and 17 actions. A neural scorer with two hidden layers (48 and 32 units) observes the existing 18 proposal features, including how many targets share a destination. It commits to one option and retries failed primitives until success or timeout. The regression target is four times the net increase in released goals divided by actual turns consumed. Four scales typical one-goal returns near one. This is immediate progress, so a temporary setback that enables a better long plan can score poorly.

Every eight missions the network trains for 12 AdamW updates of 64 examples at learning rate 0.004. The exploration probability resets each phase and falls from 60% to 10% by mission index 160. The three treatments are

- **Recent** draws only from the last eight missions.
- **Replay** draws half the batch from a uniform reservoir of up to 1,024 earlier attempts when available. It updates the reservoir after training.
- **Novelty** adds a preference for the least sampled contexts on exploratory decisions. Counts track cargo goal membership, destination matches, already satisfied members, direct target status and planned length. They count exploratory choices only.

The untrained control uses the same initial weights as the trained policies. The rule selects the largest expected net goal gain per estimated turn using feature columns 1, 2 and 16 (zero-based). Reliability counts reset each mission. The rule and network both have access to the same strong goal features.

## Transfer and retention

Each column covers the same 576 trials across all three maps, including maps the agent has yet to practice. No test decisions update the weights or reservoir.

| Policy | After ring | After line | After star |
|---|---:|---:|---:|
| Recent | 366 | 442 | 428 |
| Replay | 439 | 442 | 442 |
| Novelty | 445 | 441 | 448 |

The untrained network solved 2 and the rule solved 449. In the final paired comparison novelty solved 20 missions the rule missed and missed 21 the rule solved. On ring alone, recent went from 114 to 133 to 126 out of 192. Replay went from 131 to 131 to 136. The first-phase replay advantage was concentrated in seed 43 (147 versus 90 of 192). Three seeds and one curriculum order give limited evidence about forgetting. The maps share action semantics and line and star use the same underlying training configurations. A stronger test would counterbalance phase order and change which actions are reliable.

## Recovering a policy offline

[Reconstruction driver](../scripts/rebuild_policy.py) · [Second evaluation](offline_replay.jsonl)

For each seed, a newly initialized network trained for 384 minibatches on the replay treatment's final 1,024 saved feature and reward pairs. The shuffled control used identical initialization and sampling with rewards randomly reassigned. Neither learner interacted with the simulator during reconstruction. Both reused the discovered programs.

| Policy | Ring | Line | Star | Total / 576 |
|---|---:|---:|---:|---:|
| Rule | 127 | 135 | 167 | 429 |
| Original replay network | 129 | 132 | 161 | 422 |
| Rebuilt from memory | 124 | 127 | 156 | 407 |
| Shuffled feedback | 0 | 0 | 1 | 1 |

Aligned feedback was useful even without the original weights. Reconstruction lost 15 completions relative to the online network. Memory stores individual option outcomes, with no full episodic timelines or learned task generator.

## Reproduction

Run from the repository root with the project dependencies installed. The local run used Python 3.13.3 and PyTorch 2.12.1 CPU with one thread. The training commands create new outputs and refuse to overwrite them.

```powershell
python scripts/self_practice.py --output train/runs/practice_new
python scripts/rebuild_policy.py --root train/runs/practice_new
python -m unittest discover -s tests
```

Use the default training directory `train/runs/self_practice` by omitting both path flags on a new machine. The [English demo](../scripts/learned_delivery.py) additionally needs the [reader](dynamic_world.md#reproduce-the-work) and [dynamics](learned_dynamics.md#reproduction) checkpoints to parse the story. The practice modes bypass the imitation policy.

```powershell
python scripts/learned_delivery.py --mode replay
python scripts/learned_delivery.py --mode novelty --hide crate --regime certain --budget 20
```

The files results.jsonl and offline.jsonl correspond to the two linked measurements. Each trial is [generator index, success bit, action count, decision count]. Training indices start at 200000. Test candidates start at 300000 and 400000. Each suite selects 64 distinct layouts per map, excluding the practice set and, for reconstruction, the first suite. Canonical signatures preserve numbered rooms, courier, containment and destinations while ignoring names, sibling order and materials. This exclusion applies within this study. Each of seeds 42, 43 and 44 repeats the layouts with different failure draws paired across methods by context and attempt. The 576 trials per comparison represent 192 layouts.
