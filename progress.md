# PCA progress log

## December 26, 2026 · Representation learning and abstraction discovery

[Methods and reproduction](research/representations.md) · [58,752 trial records](research/representations.jsonl) · [Demo](scripts/representation_demo.py)

Combined masked object perception, transferable category groupings, three-input causal explanations, intervention-based hidden-state inference and five-turn planning. Source perception selected four categories in 17 of 18 runs and five in one. The 12-seed follow-up found a 284-delivery transfer gain in 2,304 trials with 24 examples. The advantage disappeared at 96 examples. On independent hidden gates, deliberate probes completed 414 of 576 versus 266 without probing and 415 with random probes. Saved concepts reproduced the same decisions in another process. The full ledger reproduced byte for byte and 72 tests passed.

## December 26, 2026 · Autonomous rule discovery

[Experiment and limitations](research/discovery.md) · [2,100 review records](research/discovery.jsonl) · [Live demo](scripts/discovery_demo.py)

Added experimental design, input-set inference, an archive of recurring mechanisms, learned sensor consequences and five-turn delivery planning. The first pilot supplied the state transitions. The final benchmark learned them from instrumented trials. The offset pilot exposed errors when a batch contained two different rules. Comparing an intact batch with seven candidate switch points improved delivery outcomes on offset and irregular schedules from 1,205 to 1,300 of 1,920. A matched random control reached 1,273. The active split method found 55 of 66 internal switches and raised three false alarms. Exact input recovery fell from 353 of 360 on between-batch changes to 250 of 360 on mixed batches. The next challenge is learning under incomplete sensor observations and mechanisms outside the supplied two-input model family.

## December 26, 2026 · Continual learning under changing rules

[Design and reproduction](research/changing_rules.md) · [10,800 mission executions](research/changing_rules.jsonl) · [Summary](scripts/rule_summary.py)

Added independent switches for grip and loaded-door reliability, learned recurring contexts, optional neural updates and persistent English demo memory. Across regular changes, contexts completed 700 of 1,080 missions versus 690 for discounted counts. Neural updates tied at 700. Contexts were worse on the first mission after switches but reduced mean squared error on changed keys from .10799 to .06126 over missions 2–5. On an uneven schedule they completed 236 of 360 versus 233 for discounting. Stable conditions favored discounting by one mission. The full log reproduced byte for byte. All 55 tests passed.

## December 26, 2026 · Learning from practice

[Experiment and setup](research/self_practice.md) · [Practice records](research/self_practice.jsonl) · [Offline controls](research/offline_replay.jsonl)

Random exploration recovered four delivery programs. On excluded layouts the final recent-only network completed 428 of 576 trials, replay completed 442 and novelty with replay completed 448. The hand-written rule completed 449. A fresh network trained from the saved replay samples completed 407 of 576 on a second suite, compared with one using shuffled rewards. The English demo now supports all three practice modes. Future tests should vary curriculum order and change action reliability to separate retention from transfer.

## December 25, 2026 · Learning to plan

[Run the learned planner](research/learning_to_plan.md). A neural policy ranks cargo and destination proposals. A learned return score and a frozen transition model support alternative simulations. The previous search planner remains available.

| Stage | Result |
|---|---|
| Demonstrations | Primitive breadth-first search solved 400 training tasks. Mining at release boundaries and interrupted skill suffixes yielded four reusable programs. The first pilot lacked a standalone release. A regression test now covers this failure. |
| Policy and value training | Three CPU seeds produced 4,800 demonstration executions, including 1,969 failures. The policy trained on 43,678 decision records. |
| Visible evaluation | Imitation completed 839 of 1,080 trials, value ranking 880, and full lookahead 902. Skill commitment used 54.65% fewer decisions than reconsidering every primitive and completed two fewer missions. |
| Transfer audit | The primary ring test shared 63 of 120 layouts with training when grip materials were ignored. On 48 distinct excluded layouts across three seeds, learned simulation completed 99 of 144 versus 104 for earlier search. |
| Simulation budget | The first learned gate beat randomized routing by one mission. A second gate used 59.24% fewer simulated alternatives than full lookahead but lost 20 completions across 1,440 trials. |
| Missing observations | A correct location prior helped, while an inverted prior hurt. Updating counts from inspected locations completed 443 of 600, ahead of 418 with a fixed prior. |
| Verification | All 45 tests passed locally. Learned planning, value ranking, compute allocation and hidden-source demos ran using local checkpoints. |

[Raw visible and hidden trials](research/learned_missions.jsonl) · [Disjoint layout audit](research/layout_transfer.jsonl) · [Compute allocation](research/planning_budget.jsonl) · [Observation learning](research/observation_learning.jsonl) · [Full report](research/learning_to_plan.md)

The new policy learns from a supplied simulator and shortest demonstrations. The primitive vocabulary, candidate grounding, segmentation boundaries and room sensor remain explicit. The open question is whether a learned gate can outperform simple allocation rules at equal compute on novel layouts.

## December 25, 2026 · Autonomous hierarchical planning

**Earlier milestone** — [Run the new delivery agent](research/hierarchical_planning.md). Provide goals and initial facts. The agent generates its own options, simulates success and failure branches, executes actions in a toy environment and revises its plan after feedback.

| Stage | Local result |
|---|---|
| Generate subgoals | Three delivery goals can share enclosing containers or require separate destinations. The planner searches ordering, cargo and routes. |
| Compare risks and repair plans | Fresh risk-aware planning completed 224 of 288 trials. Risk-blind search completed 184. Stopping at the first failure completed 68. |
| Learn from repeated missions | Retaining counts and discounting earlier outcomes completed 242. It gained 26 paired wins and lost eight relative to fresh planning. Strategy tie-breaks in isolation improved the total by only one. |
| Reuse successful subplans | A same-material cargo collision surfaced in testing. Adding goal coverage and nesting depth fixed it. Reruns showed 12.2% fewer search expansions with identical outcomes in 144 paired missions. |
| Stress recovery | All 36 forced jams were overcome. All 72 shuffled English inputs passed both nominal and obstructed delivery. |
| Verify | All 37 tests passed. Three CLI runs with the same saved experience completed in seven turns each. The third reused two options. |

[Eight-policy comparison](research/hierarchy_final.jsonl) · [Strategy reuse and recovery](research/strategy_reuse.jsonl) · [Language checks](research/delivery_language.jsonl) · [Reproduction guide](research/hierarchical_planning.md#reproduction)

The existing neural weights stayed frozen. Experience updates context-specific action reliability and successful option counts. Results apply to the supplied four-room simulator. Open questions include whether learned subgoal proposals can match the supplied hierarchy and whether the approach remains useful under partial observations.

## December 25, 2026 · Learned transitions and planning

**Earlier milestone** — Run `python scripts/plan_world.py` on the original machine to compare possible deliveries. The [full report](research/learned_dynamics.md) explains the assumptions, results and reproduction steps.

| Experiment | Outcome |
|---|---|
| Transition learning | Three CPU seeds each trained on 16,384 observed transitions in six-entity worlds. The 4,502-parameter network learns parent choice and hidden status using supplied graph features. |
| Rollout | All 256 shared test histories per seed remained exact through 64 events in worlds of 20 entities. Tests exclude stochastic failures here. |
| Viewpoints | Four different observation histories per world reproduced the last observed room. Visibility masks were provided. |
| Pilot | The final training update underestimated 70% pickup success at 54–62%. Averaging later weights raised the range to 70–78%. |
| Planning | On four price levels, branching improved from 66.67% to 91.67% optimal decisions after averaging. The most likely trajectory scored 50%. |
| Calibration | With new continuous prices, the learned estimate achieved 90.07%. Counting observable training successes and retaining the learned planner reached 98.31%. |
| Integration | All 128 paired English stories per seed passed the price-switch, missed-event and availability checks. The repository suite passed 29 tests. |

[Initial pilot](research/dynamics_pilot.jsonl) · [Averaged runs](research/dynamics_averaged.jsonl) · [Cost comparison](research/planning_tradeoffs.jsonl) · [Calibration](research/calibration_audit.jsonl) · [English checks](research/planning_stories.jsonl)

The new path predicts changes without calling the training simulator at inference. Graph representation, address candidates, terminal lookup and proposed plans are still supplied. The next research question is how to handle multiple interacting risks when outcomes depend on context.

## December 24, 2026 · Dynamic world understanding

**Earlier milestone** — [Run the temporal demo](research/dynamic_world.md). The example now separates the ball from its old container and answers questions about both its previous and current rooms. Use `python scripts/query_dynamic.py --trace` on the original machine.

| Stage | Result |
|---|---|
| Read actions | Trained three 13,030-parameter CPU event readers on single clauses. Predictions cover ten actions and actor, object and destination roles. |
| Track changes | Added independent snapshots, transfers, drops, removals, hidden objects, loss and recovery, source validation and cycle checks. |
| Resolve references | Added object focus, compatible personal pronouns, coordinated actions, explicit name aliases, color modifiers and limited passive forms. |
| Answer time questions | Added first known and previous distinct rooms, numbered snapshots, named anchor events and relative time. Incomplete location paths return unknown. |
| Test temporal memory | Generated 2,112 stories and 8,640 questions per seed. Across seeds, 25,920 of 25,920 matched. In randomized 52-event histories, using only the latest state scored 35.22% on historical queries against 100% with snapshots. |
| Investigate errors | Development probes progressed from 66/81 to 96/99 to 99/99 as wording support expanded. Separate hand-written stories reached 8/12 per seed. Four unsupported phrasings were rejected. |
| Verify | All 22 regression tests passed locally. Retraining reproduced all three event-reader weight sets exactly. The upstream language renderer and addressed retrieval weights stayed frozen. |

[Full experiment and limitations](research/dynamic_world.md) · [Generated results](research/dynamic_results.jsonl) · [Initial probes](research/dynamic_probes_initial.jsonl) · [Intermediate probes](research/dynamic_probes_intermediate.jsonl) · [Final probes](research/dynamic_probes.jsonl) · [Separate phrasing audit](research/dynamic_holdout.jsonl)

The benchmark demonstrates working temporal updates under supplied rules. It does not show that the model learned those rules independently. The open problem is reliable interpretation outside the training grammar. A fair next experiment would compare the learned reader to a rule-only parser on unseen human-written stories.

## December 24, 2026 · Language interface

**Earlier milestone** — A user can enter shuffled location facts and a question as short sentences. The model extracts relations, follows them in a frozen workspace and produces a sentence. See the [full protocol](research/language_workspace.md) and [raw language results](research/language_results.jsonl).

| Stage | Implemented and checked |
|---|---|
| Reader | Bidirectional GRU identifies child, parent and query names. Binding handles inverted wording such as “Box holds key” and repeated names across sentences. |
| Memory | Reused the aligned checkpoints trained on depths 1–3. No language-phase updates to these weights. |
| Renderer | Separate GRU generates a six-symbol response with a copy slot for the question's entity. |
| Failure analysis | Seed 43 tagged “currently” as a second query name. The raw novel-suite score fell to 82.73% across seeds. Masking grammar words restored 100% on this development set. |
| Transfer | All seeds got every paired answer right on fresh worlds and six new fact forms with three new question forms. The unmasked model also passed this set. On 20 links a single read scored 24.80%, adaptive reading scored 100%. |
| Verification | Fifteen regression tests passed. Repeated CPU training reproduced the three reader checkpoints exactly. Manual cases covered changed rooms, interleaved questions, unresolved facts, contradictions and cycles. |

The measured task assumes one outgoing relation per object and four known terminal rooms. The original general text model still has no demonstrated benefit from extra refinement. The dynamic stage above extends this prototype with updates, aliases and explicit unknown responses.

## December 24, 2026 · Local revival

[Research report](research/revival.md) · [Raw measurements](research/revival_results.json) · [Revival snapshot](https://github.com/GodBoii/Polymathic-Cognitive-Architecture-PCA-/tree/3d0e633)

1. Recovered historical runs and uncovered tied-weight overconfidence, overlapping evaluation data, costly matrix products and nonselective workspace writes.
2. Corrected initialization, causal writes, batch normalization boundaries, optimizer routing, chunk scheduling and checkpoint replay. Rebuilt train-only tokenization and document-level splits. The 28.2M-parameter CUDA profile peaked at 477.8 MiB allocated for one update.
3. Ran clean text controls. Validation losses were 7.24920, 7.25025 and 7.24715 at zero, one and four refinements. The short run did not establish an advantage. The text checkpoint still repeats tokens.
4. Tested balanced location worlds. The standard PCA scored 25% at every tested depth. A structured addressed model with a self-supervised matching loss solved the paired branching tests up to 20 links. Replay gave no extra gain at ceiling.
5. Checked image dependence with a synthetic color task and ran all eight existing smoke scripts. Audio and video generation remain unvalidated.

## Historical record · March–May 2026

The material below is retained as originally written. It includes proposals from before the three-phase implementation and obsolete v5 reproduction commands. Use the [current README](README.md) for setup and the December reports for conclusions.

## Earlier three-phase PCA research

## Goal
Build and validate a **three-phase language model architecture** that separates:
1. **Comprehension (Encoder)**
2. **Imagination / latent workspace refinement**
3. **Rendering (Decoder)**

instead of relying on a single fused autoregressive path where generation and reasoning are entangled.

---

## What We Are Trying To Achieve
- Prove the architecture is executable on local hardware (RTX 3050 4GB).
- Improve latent workspace behavior from unstable/drifting to contractive and controlled.
- Evaluate honestly using disjoint train/eval manifests (avoid train-eval leakage).
- Find a practical stability-vs-capability balance via reproducible ablations.

---

## Major Work Completed

### 1) Environment and Runtime Bring-up
- Resolved CPU-only PyTorch issue and confirmed CUDA-enabled torch in local env.
- Added safer launcher/training fallback logic for device/precision mismatch.

### 2) Data Pipeline Reliability
- Fixed manifest path portability issues in dataset loader.
- Added `data_pipeline/create_manifest_split.py` to create disjoint train/eval splits from existing packed manifests.
- Added crop-based short-window sampling in `data_pipeline/dataset_loader.py`:
  - Train: random crop
  - Eval: deterministic center crop
  - Enables local training from long packed shards (e.g., seq_len 8192 manifests) at short context (e.g., 128).

### 3) Model Architecture Evolution
- Kept legacy autoregressive PCA path intact.
- Added a new model family: `three_phase`:
  - Encoder blocks
  - Latent imagination workspace with iterative updates
  - Decoder with causal self-attn + cross-attn to latent workspace
- Added model factory (`build_model`) and architecture switch through configs/presets.

### 4) Latent Workspace Stabilization
- Added latent auxiliary losses:
  - stability loss
  - consistency loss
  - norm loss
  - contraction loss
- Added learned update gates:
  - `self_attn_gate`
  - `ffn_gate`
- Added step-dependent damping:
  - `imagination_step_decay`
- Added full telemetry:
  - step delta norms
  - convergence ratio
  - monotonic decrease flag
  - gate values
  - generalized train/eval gap metrics

### 5) Launcher and Resume Robustness
- Fixed launcher edge case when child run emits only final summary payload.
- Added `--fresh-start` mode to bypass accidental auto-resume from `last.pt`.

### 6) Preset and Experiment Infrastructure
- Added multiple local presets for RTX 3050 experimentation.
- Added real-data local split preset:
  - `train/presets/local_rtx3050_4gb_three_phase_v5_split.json`
- Added ablation presets:
  - `ablation_three_phase_v5_base.json`
  - `ablation_three_phase_v5_low_aux.json`
  - `ablation_three_phase_v5_low_norm.json`
  - `ablation_three_phase_v5_higher_update.json`
- Added ablation runner:
  - `scripts/run_three_phase_ablation.py`

---

## What We Observed So Far

1. On tiny smoke data, model can memorize and produce misleadingly good metrics.
2. After introducing real disjoint splits, metrics became honest:
   - train/eval gaps exposed
   - latent stability issues became visible
3. Stabilization changes significantly reduced latent norm explosion.
4. Stronger contraction controls improved latent smoothness but can hurt language performance if too restrictive.
5. Current bottleneck: balancing regularization strength vs model capability.

---

## Current Hypothesis
- We are no longer blocked by infra.
- The main research question now is:
  **How much latent stabilization is enough to keep the workspace well-conditioned without suppressing useful representational power?**

---

## Recommended Next Steps

1. Run the four-preset ablation grid with fresh starts.
2. Compare using the same seed and split:
   - `eval_loss`
   - `generalization_gap` / `generalization_gap_ratio`
   - `final_latent_norm`
   - `convergence_ratio`
   - `delta_monotonic_decrease`
3. Pick best-balanced setting and train longer on the same split.
4. Only after balance is found, consider deeper model complexity changes.

---

## How To Reproduce Quickly

### A) Build train/eval split from phase1_v5
```powershell
python .\data_pipeline\create_manifest_split.py `
  --source-manifest .\data_pipeline\artifacts\phase1_v5\manifest.json `
  --train-output-dir .\data_pipeline\artifacts\phase1_v5_local_train `
  --eval-output-dir .\data_pipeline\artifacts\phase1_v5_local_eval `
  --eval-ratio 0.1 `
  --seed 42 `
  --train-shard-sequences 256 `
  --eval-shard-sequences 64
```

### B) Run the main real-data local preset
```powershell
python .\scripts\launch_pretrain.py --config .\train\presets\local_rtx3050_4gb_three_phase_v5_split.json --fresh-start
```

### C) Run full ablation grid
```powershell
python .\scripts\run_three_phase_ablation.py --fresh-start
```

---

## Important Context For A New LLM Chat
- This project is not at idea stage anymore.
- There is a working three-phase model and working local GPU training path.
- Key challenge is **objective balancing**, not basic implementation.
- Avoid redoing environment/bootstrap fixes unless something regresses.
- Prefer controlled ablations over one-off manual hyperparameter changes.

---

## Latest Update (2026-04-11)

### New Experimental Signal
- `ablation_three_phase_v5_base` completed with:
  - high train/eval loss (`main_loss ~18.67`, `eval_loss ~20.83`)
  - very high perplexity cap in logs
  - healthy contraction trend (`step_delta_norms` strictly decreasing)
  - latent norm still elevated (`final_latent_norm ~74`)
- Interpretation: latent dynamics are now controlled better than before, but language modeling quality remains poor; we are likely over-regularizing relative to model capacity/data regime.

### New Runtime/Training Fix
- Fixed AMP scheduler-order warning in `train/train_step.py`:
  - root cause: in fp16, `GradScaler` can skip `optimizer.step()` on overflow, while scheduler was still stepping every iteration.
  - fix: step schedulers only when optimizer step actually happened (scale did not decrease after `scaler.update()`).
  - this prevents LR schedule drift and removes misleading warning noise.
- Added explicit eval telemetry for perplexity clipping:
  - `eval_perplexity_capped` is now logged when `eval_loss > 20` (because perplexity uses `exp(min(eval_loss, 20))`).
  - this avoids misreading repeated `4.851e8` values as a stable metric.

### Immediate Next Optimization Sequence
1. Re-run ablations after scheduler-step fix (fresh starts) to avoid stale comparisons.
2. Select best preset by combined criteria:
   - lower `eval_loss`
   - smaller `generalization_gap_ratio`
   - bounded `final_latent_norm`
   - monotonic or near-monotonic `step_delta_norms`
3. Train the best preset longer (same split/seed), then adjust one knob at a time:
   - first `imagination_aux_alpha`
   - then `imagination_norm_alpha`
   - then `imagination_update_scale`
4. Keep architecture fixed during this phase; focus on objective balancing.


**Analysis**

1. Your strongest idea is real, but it is narrower than it first appears. The “meaning index” and “relation index” are not the breakthrough: those are already approximated by embeddings and attention, exactly as your notes eventually conclude in [my_thoughts.md](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/my_thoughts.md):35 and [my_thoughts.md](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/my_thoughts.md):85. The genuinely novel part is the claim that comprehension, reasoning, and rendering should be separate substrates, with a latent workspace that refines before any token is emitted.

2. That claim is meaningful. Current LLMs mostly make “generation be the reasoning.” Your diagrams capture that well: the left side is one fused pipeline, the right side is a three-phase system with a non-token latent loop. Conceptually, this is the best part of the whole proposal. It points toward a world-model or latent-deliberation architecture rather than “just a better transformer.”

3. The current repo does not implement that architecture yet. It implements a standard autoregressive model with hybrid attention plus an appended recursive MoE block. The backbone is still token-space transformer layers, followed by final norm, then a cognitive block, then the LM head in [model.py](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/model_core/model.py):19, [model.py](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/model_core/model.py):20, [model.py](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/model_core/model.py):48, and [model.py](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/model_core/model.py):74. So architecturally it is still “LLM first, cognitive refinement second,” not “encoder -> latent imagination -> decoder.”

4. The recursive cognitive block is the closest thing here to your imagination idea, but it is still not a true imagination substrate. It repeatedly routes normalized token states through experts and adds the result back, as seen in [recursive_cognitive_block.py](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/cognitive_router/recursive_cognitive_block.py):209 and [recursive_cognitive_block.py](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/cognitive_router/recursive_cognitive_block.py):219. That means:
- it still operates on per-token hidden states, not on a separate global latent scene/model,
- it has no explicit halt criterion or convergence test,
- it has no decoder conditioned on a settled latent state,
- it mostly behaves like routed residual computation, not simulation/search.

5. That distinction matters. A real “imagination loop” needs a state that can be modified, tested, and stabilized independently of output tokens. Your current loop cannot really branch, simulate alternatives, verify hypotheses, or maintain an abstract answer-state. It can only transform the existing token representation harder.

6. The repo’s hybrid attention is interesting, but orthogonal to the core thesis. Layer-wise switching between GQA, Lightning, and MLA is configured in [config.py](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/model_core/config.py):39 and [config.py](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/model_core/config.py):49, and realized in the stack. That may help efficiency or specialization, but it does not solve the “separate reasoning substrate” problem. Also, the Lightning module explicitly calls itself a skeleton and uses a Python time-step loop in [lightning_attention.py](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/attention_modules/lightning/lightning_attention.py):10 and [lightning_attention.py](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/attention_modules/lightning/lightning_attention.py):94, so this codebase is still a research scaffold, not a validated systems result.

7. Training also confirms this. The model is optimized with ordinary next-token cross-entropy plus MoE auxiliary losses in [train_step.py](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/train/train_step.py):538 and [train_step.py](c:/Users/prajw/Downloads/Polymathic-Cognitive-Architecture-PCA-/train/train_step.py):540. That means the “cognitive” stage has no direct supervision for planning, simulation, latent consistency, or convergence. So the safest interpretation is: today it is a deeper, more specialized autoregressive model, not yet a model that thinks in a separate latent space.

8. The biggest conceptual risk in the original idea is hand-built meaning structure. If you explicitly encode “boy = human, male, young...” as a fixed semantic index, you reintroduce old symbolic-AI bottlenecks: ontology design, context dependence, ambiguity, maintenance, and grounding. Distributed learned representations beat hand-authored semantic tables precisely because meaning is contextual. So if you pursue Phase 1, it should be learned graph/slot construction, not manually curated attribute dictionaries.

9. The most promising next step is not “improve the current cognitive block a little.” It is to make the architecture genuinely three-part:
- Encoder: map prompt into a compact latent array or graph.
- Reasoner: recurrent latent update with cross-slot interaction, anchor to `z0`, and optional halt head.
- Decoder: autoregressive rendering conditioned on final latent state.
This would make your hypothesis falsifiable.

10. My bottom-line judgment: your notes are directionally right about the missing piece, and the repo is directionally pointed toward it, but the implementation has not crossed the conceptual boundary yet. Right now PCA is a hybrid-attention autoregressive transformer with a recursive routed post-processor. It is a good prototype for “deliberation on top of an LLM,” but not yet the architecture your diagrams argue for.

**Best research move**
Build the smallest possible true latent-workspace model next, then compare it against this repo at equal parameter/FLOP budget. If that model cannot beat the current baseline on tasks requiring hidden search, planning, or multi-step reasoning, then the imagination thesis is probably aesthetically compelling but not practically stronger. If it does win, that becomes the real foundation.
