# PCA — Polymathic Cognitive Architecture

## Composing facts and recognizing missing information

[The transfer study](research/transfer.md) compares two generations of the
operation classifier with the integrated parent. On 60 fresh combinations
and phrasings the revision answered 48 correctly and declined 12.

## Integrated factual memory

The [123.48M model and matched evaluations](research/integrated_facts.md)
cover shared recurrent recall, six supported relations and the limits of
generalization. Use `scripts.focused_answer --accepted` for offline inference.

## Research and offline fact recall

[Catalog discovery, offline answers and checkpoint comparisons](research/topic_research.md)
cover exoplanet discovery years, authorship and publication dates. Use
`scripts.focused_answer --topic` for the small independent head, or
`--accepted` for the unified model. Both can be run without verification.

## Online discovery and regression checks

The [source verification and trial report](research/web_learning.md) covers
automatic dataset discovery, factual checks, rejection analysis and the first
promotion. Use `scripts.focused_answer --accepted --verify` for supported
element and capital questions. Raw answers can still be incorrect.

## Autonomous learning

The [controller guide](research/autonomous_learning.md) explains lesson selection,
source checks, regression tests and checkpoint recovery. Run
`python -m scripts.learning_status` in the project environment to inspect
the last comparison. Use `--accepted` with `scripts.focused_answer` to select
the accepted weights. The original foundation files remain available.

## Independent answer generation

[Decoder diagnostics and direct training](research/direct_answers.md) cover
answer coverage, memory controls, question-only training and checkpoint
comparisons. The first 240 direct updates did not improve factual accuracy.

## Paired reasoning training

The [latest curriculum and comparison](research/reasoning_pairs.md) add
17,294 training questions across everyday reasoning, science and qualitative
comparisons. The first 240 updates improved candidate selection on two
of three small samples. Independent generation remains weak.

## Additional training data

[New data sources, checkpoint comparisons and resume commands](research/supplement.md)
cover factual questions, yes/no comprehension, unanswerable questions and
human image captions. The first 240 additional updates improved yes/no
responses, though they still trail the majority baseline.

## Focused generation training

[Training schedule, samples protocol and checkpoint results](research/focused.md)
cover answer generation, passage grounding, instruction following and image
training. The 38,400-step checkpoint solved 36 of 48 ordering prompts and
4 of 256 independent English questions. Image quality remains limited.

## Full-model continued pretraining

The [training data, checkpoint comparison and run controls](research/foundation.md)
cover all 121,020,883 parameters. At step 7,200, mean next-token loss on seven
small text samples fell from 4.36 to 3.40. Reading and video scores declined.
The previous checkpoints remain available.

## Grammar in the unified workspace

The [121M model and continuous training guide](research/language_integration.md)
cover the integrated reader, checkpoint comparisons and stop/resume commands.
At step 750, the model accepted 2 of 256 mismatched passages, down from 40
for the expanded parent. Correct accepted answers fell from 444 to 436 on
1,024 reading questions. The previous models remain available.

## Expanded unified and grammar models

The [component counts, training results and commands](research/expanded.md)
cover the 116,003,329-parameter unified model and separate 5,000,000-parameter
grammar reader. Both are opt-in. The expanded unified model accepted 11 more
correct answers and 39 more incorrect answers on 1,024 reading questions.

## Grammar and event reasoning

The [expanded event reader](research/grammar.md) has 1,821,908 parameters.
It solved 146 of 152 distinct generated grammar pairs and 13 of 24
handwritten pairs. Accuracy declined on SciTail, so the model is available
only in explicit grammar mode. After local training, try

```powershell
.\lrm-matrix\Scripts\python.exe -m scripts.meaning_qa --events grammar --claim "Is the sentence grammatical?" --evidence "one pilot beside two bakers is waiting."
```

## Native semantic inference and reasoning controls

[Training, frozen results and reproduction](research/semantic_loop.md)

The experimental reviewer matched 1,489 of 2,126 SciTail labels and kept
11 exact answers on 128 reserved WebQuestions prompts while declining one
additional nonmatch. Equal-work state resets matched 1,491 SciTail labels.
The separate event mode is for short controlled claims, with limited
transfer to natural paraphrases. The previous default remains available.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
& $py -m scripts.meaning_qa --question "What is the currency of Denmark?"
& $py -m scripts.meaning_qa --events varied --claim "Eli helped Lara." --evidence "Lara helped Eli."
```

## Evidence verification on unfamiliar questions

[Native training, source checks and transfer results](research/proof_workspace.md)

The optional verifier reviews passage candidates and compiled reasoning
steps in PCA's recurrent workspace. Across 320 new WebQuestions prompts
it matched 14 answers in 72 attempts, compared with 13 in 51 for the
previous route. Precision declined. The existing default is unchanged.
After local setup, use this command to inspect corroborating passages.

```powershell
.\lrm-matrix\Scripts\python.exe -m scripts.verify_answers --strict --question "Who wrote the Hairy Maclary series of books?"
```

## Evidence recovery and program construction

[Local training, comparisons and limitations](research/discovery_search.md)

The optional discovery route retries missing evidence and compiles nested
questions into up to four source-linked operations. It uses no external
pretrained models. Retries improved exact matches from 19 to 21 on 340
reused MKQA questions, with eight additional nonmatches and no exact gain
on either transfer set. After preparing the local data and weights, run

```powershell
.\lrm-matrix\Scripts\python.exe -m scripts.discover_answer 'What is the capital city of the country of the birthplace of the director of 3 Needles?'
```

## Native offline question answering

[Training, acquisition, evaluation and local setup](research/native_qa.md)

This experimental route uses PCA's local recurrent reader, a retriever
trained from scratch, full Wikipedia articles and source-linked reasoning
paths. It runs without external pretrained models. On the reused 340-question
MKQA set the conservative setting matched 8 of 13 attempts. Wider mode
matched 19 of 65. Transfer to new articles remains weak.

```powershell
$py = '.\lrm-matrix\Scripts\python.exe'
& $py -m scripts.native_qa "What year was the director of 10,000 BC (film) born?"
& $py -m scripts.native_qa --wider "when did abba win the eurovision song contest"
```

## Experimental paired reader

[Failure audit, training, controls and setup](research/plateau.md)

On the reused 340-question English MKQA set, the natural route answered
13 exactly. An optional second reader and a recurrent comparison network
reached 18 exact matches in a replay after a question-echo fix. The
additional 64-question transfer check showed no gain. The default route
is unchanged. After preparing the local dependencies and checkpoints, run

```powershell
$env:PYTHONPATH = 'train/runs/.reader_deps'
.\lrm-matrix\Scripts\python.exe -m scripts.review_reader "Who wrote the Hairy Maclary series of books?"
```

## Free-text relation programs

[Training, evaluation and limits](research/natural.md)

The local natural checkpoint ranks one- and two-edge graph paths and
learns whether to stop, expand article titles or search article bodies.
It remains experimental. Only one of 29 eligible two-step questions
received a matching accepted program on the filtered LC-QuAD test.

```powershell
python -m scripts.ask "Who did the editing on Citizen Kane?" --library --search-policy learned
```

## Staged reasoning and learned search decisions

[Training, controls and limitations](research/staged_reasoning.md)

The private staged checkpoint learns when to search for more evidence.
Use `--search-policy cautious` to select it with conservative early exits.
Use `budget` for fewer searches or `full` to run every search stage.
Structured questions use goal identification, relation binding and
verification. Add `--adaptive` to allow early exits on these questions.
Explicit `--loop-mode` overrides use the earlier relation adapters.

```powershell
python -m scripts.ask "Who was born earlier, the director of Inception or the composer of Inception?" --library --search-policy cautious --adaptive
```

## Looped reasoning

[Training and depth comparisons](research/middle_loop.md)

The local loop checkpoint repeats encoder blocks 2 and 3 on supported
relation questions, then checks each predicted step against historical
records. The packaged mode uses three residual passes. Compare it with
the single-pass, direct or gated variants using the same local indexes.
Use `--adaptive` to allow early stopping or `--loop-depth` for 1–6 passes.

```powershell
python -m scripts.ask "What is the birth name of the director of Inception?" --library --loop-mode residual
python -m scripts.ask "What is the death date of the director of Citizen Kane?" --library --loop-mode gated --adaptive
```

## Choosing whether to change an answer

The [selector experiment](research/arbitration.md) kept the review model's
nine exact matches on 340 open questions. It answered 12 more questions
and matched four of them. Missing-evidence controls still show excess
guessing. Use the experimental checkpoint explicitly with the local indexes.

```powershell
python -m scripts.ask "When was the director of Inception born?" --library --bundle train/runs/private/verified_choice.pt
```

## Answer review and correction

[Paired results and training commands](research/answer_review.md)

The optional review checkpoint checks explicit statements and searches
additional offline documents. On 340 open questions it matched 9 of 41
attempts. Three newly correct answers were offset by three lost matches.

```powershell
python -m scripts.ask "Who directed Titanic?" --library --bundle train/runs/private/review.pt
python -m scripts.ask "Who directed the 1997 film Titanic?" --library --bundle train/runs/private/review.pt
python -m scripts.ask "Who was born earlier, Ari or Pat?" --context "Ari was born in 1983. Pat was born in 1964." --bundle train/runs/private/review.pt
```

## Cross-document evidence and abstention

[Linking experiment and reproduction steps](research/linked_evidence.md) · [Prior role experiments](research/competing_roles.md)

The local linked checkpoint searches alternate titles and historical
abstracts, checks conflicting dates and can decline all proposed spans.
It matched 9 of 48 attempts on 340 English questions, compared with 13
of 100 attempts for the previous relations checkpoint. Both remain opt-in.

```powershell
python -m scripts.ask "When was the director of Inception born?" --library --bundle train/runs/private/linked.pt
```

## Private multitask experiment

[Training, evaluation and commands](research/multitask.md) · [Shared network](model_core/multitask.py)

Use `--unified` with the local question command to select the private
multitask checkpoint. Its shared recurrent cell learns from passage QA,
retrieval, dates, tool sequences and media. It remains opt-in because
reading precision fell. Only source code and public benchmark diagnostics
are published.

## Independent retrieval and tool planning

[Failure analysis and local commands](research/library.md) · [Measurements](research/library_results.jsonl)

The optional `--library` mode reads a separate offline encyclopedia.
On 340 English questions it emitted five answers and matched one.
Use `--strict` for structured lookups without experimental article guesses.
The optional `--workspace` mode uses a separate local planner for
read-only project checks. Neither mode uploads local training data.

## Candidate context and competing entities

[Experiment and commands](research/contrast.md) · [Measurements](research/contrast_results.jsonl)

The CLI prefers `train/runs/contrast/selected.pt` when available. On
1,024 new passage questions it returned 432 exact answers from 868
responses. The previous model returned 418 from 903. On the earlier
2,048 questions it lost three exact answers. Independent recall remains weak.

## Joint answer training

[Failure analysis and commands](research/joint.md) · [Measurements](research/joint_results.jsonl) · [Joint model](model_core/joint.py)

Without the contrast bundle, the question and integrated commands prefer the local
`train/runs/joint/selected.pt` checkpoint. On 1,413 passage questions it
returned 513 exact answers among 1,268 responses. With `--strict` it
returned 259 exact answers among 370 responses. Factual QA without
a supplied passage is still unreliable.

## Integrated workspace

[Architecture and usage](research/integrated.md) · [Measurements](research/integrated_results.jsonl) · [Session API](model_core/inference.py)

The previous question model uses the local 32.57M parameter bundle at
`train/runs/integrated/pca.pt`. The workspace selects and checks evidence
before rendering. It can decline unsupported requests. Strict mode returned
228 exact answers among 325 responses on 1,413 passage questions.
Independent factual recall remains unreliable. Use `--legacy` to compare
the previous reader.

## Evidence reading and workspace experiments

[Failure analysis and commands](research/recovery.md) · [Measurements](research/recovery_results.jsonl) · [Ask a question](scripts/ask.py)

The continual run stopped at update 53,919. A separate reader trained with
span rewards matched 510 of 1,413 held-out answers with a supplied passage.
Without passages the experimental decoder matched 37 of 8,802 multilingual
answers. Retrieval has separate provenance and scoring.

## Continual training with multilingual questions and primitive 3D scenes

[Data, limitations and runbook](research/continual.md) · [Model](model_core/continual.py) · [Trainer](train/continual.py)

The 29.7M parameter experiment adds 187,070 training questions, prompt
memory, a timed curriculum and a reward for 3D occupancy overlap. The
145-update pipeline trial matched 2 of 216 development answers exactly
with or without prompt memory. This was an early diagnostic.
Logs and weights stay local in
`train/runs/continual`.

## Adaptive training with synchronized speech and video

[Experiment, samples and runbook](research/adaptive.md) · [Measurements](research/adaptive_results.jsonl) · [Model](model_core/adaptive.py) · [Trainer](train/adaptive.py)

The prior trainer writes to `train/runs/adaptive`. It extends Omni with
region refinement, shared image and video flow, instruction tuning and
aligned audiovisual speech. At the first selected checkpoint it located
449 of 3,709 objects. Combined inputs classified 238 of 320 words correctly.
Audio alone performed better on this test. Generation remains experimental.

## Object, language, speech and video training

[Timed experiment and runbook](research/omni.md) · [Results and samples](research/omni_results.jsonl) · [Model](model_core/omni.py) · [Trainer](train/omni.py)

Omni warm-starts from Studio update 4,418. It uses 128-pixel scenes,
four object queries, a frozen MobileNetV3 visual backbone, subword language
training, spoken digits and four-frame action clips. At one hour it identified
442 of 500 held-out recordings and localized 341 of 3,709 annotated objects.
Generated images remain blurry and the predicted clips have little motion.
The prior Omni and Studio runs are paused. Their checkpoints are retained.

## Visual grounding experiment

[Paired comparison and runbook](research/grounding.md) · [Per-domain measurements and raw text](research/grounding_results.jsonl)

The live trainer learns short captions and longer descriptions from image
records with source context and measured appearance. It also compares the
correct image with a competing image in the same category. Results are mixed.
At update 2,600 this improved paired preferences by 13 out of 519 over a
parallel control, while both selected the exact caption just 22 times.

## Continuous training on the RTX 3050

[Studio training guide, stop and resume commands, and results](research/rtx3050.md)
· [Model](model_core/studio.py) · [Trainer](train/studio.py) · [Audit](scripts/studio_audit.py)

The 20.9M-parameter experiment now trains on art, stock photos, illustrated
astronomy, scanned patents and literary prose. See the [mixed corpus,
checkpoint comparisons and generation commands](research/mixed.md).
It uses contrastive feature learning, a 512-entry
memory and a learned image codec with conditional flow generation. Early
outputs remain low quality. The digit and simulator studies below use separate
checkpoints.

## Unified multimodal training

One small shared model now reads and generates UTF-8 text, RGB images,
short waveforms and animated frames. The first experiments use handwritten
digits, artificial pulses and moving digit clips. Across three seeds the
image reader averaged 88.15% exact digit captions. Unseen color and digit
combinations exposed a failure that required task-specific preprocessing.

[Architecture and training guide](research/unified.md) · [Component audit](research/unified_audit.md) · [Measurements](research/unified_results.jsonl)

```powershell
python -m pip install -r requirements.txt
python -m train.unified --run train/runs/my_digits --steps 1000
python -m scripts.unified_generate train/runs/my_digits/latest.pt --text 7 --out train/runs/my_sample
python -m train.unified --run train/runs/my_digits --resume --steps 100
```

Use `--resume --forever` for continuous training on the same corpus.
The research experiments below remain separate from this model.

## Learning reusable object concepts

PCA can infer recurring categories from noisy, partially hidden object tracks and learn how parcel and gate properties interact with controls. In a 12-seed replication with 24 target examples, transferring learned concepts raised delivery completions from 968 to 1,252 of 2,304. With 96 examples, training from scratch led by seven.

[Methods, controls and reproduction](research/representations.md) · [Trial records](research/representations.jsonl) · [Progress](progress.md)

Run a hidden-gate delivery or summarize the local experiments. No pretrained checkpoint is needed.

```powershell
python scripts/representation_demo.py --seed 42 --case 0
python scripts/representation_summary.py
```

## Discovering rules through experiments

PCA can choose controlled trials, compare possible causes of pickup failures and spills, and use observed state changes to plan a delivery. When rules switched inside an experiment batch, checking for a change raised completions from 1,205 to 1,300 of 1,920. Random experiments with the same check completed 1,273.

[Methods, findings and limits](research/discovery.md) · [Experiment records](research/discovery.jsonl) · [Progress](progress.md)

Run the live experiment or summarize the published results. This simulator uses no trained checkpoints.

```powershell
python scripts/discovery_demo.py --schedule irregular --mode split --seed 42 --cargo 7
python scripts/discovery_summary.py
```

## Continual learning under changing rules

PCA can keep separate memories of recurring grip and door conditions across deliveries. On three switching schedules it completed 700 of 1,080 missions versus 690 with discounted counts. Its forecasts were worse immediately after a switch and recovered faster once it saw new outcomes.

[Results and reproduction](research/changing_rules.md) · [Trial records](research/changing_rules.jsonl) · [Progress](progress.md)

Run the summary or use the local English checkpoints to carry experience between missions.

```powershell
python scripts/rule_summary.py
python scripts/learned_delivery.py --mode replay --rule-memory train/runs/demo_rules.json --regime normal --draw 7
python scripts/learned_delivery.py --mode replay --rule-memory train/runs/demo_rules.json --regime reversed --draw 8
```

## Learning from practice

PCA can learn which deliveries to attempt from simulator feedback without expert plans. With replay and novelty-based exploration it completed 448 of 576 trials. A hand-written rule completed 449. On fresh layouts a new network trained on saved experience completed 407 of 576, compared with one when rewards were shuffled.

[Experiment and reproduction](research/self_practice.md) · [Practice results](research/self_practice.jsonl) · [Offline results](research/offline_replay.jsonl)

Try the local checkpoints with the English demo.

```powershell
python scripts/learned_delivery.py --mode replay
python scripts/learned_delivery.py --mode novelty --hide crate --regime certain --budget 20
```

## Learning to plan

PCA can now rank subgoals learned from primitive demonstrations, predict mission success, reuse mined action patterns and simulate the most promising alternatives. The new experiment also tests inspection of missing locations and transfer from ring maps to line and star maps.

[Training, results and reproduction](research/learning_to_plan.md) · [Layout audit](research/layout_transfer.jsonl) · [Progress log](progress.md)

On the original machine run these commands. For a fresh clone follow the [checkpoint setup](research/learning_to_plan.md#reproduction) first.

```powershell
python scripts/learned_delivery.py
python scripts/learned_delivery.py --mode value
python scripts/learned_delivery.py --hide crate --prior '{"garden":0.8,"hall":0.2}' --regime certain --budget 20
python scripts/planning_summary.py
```

Full learned lookahead completed 902 of 1,080 visible missions compared with 839 for imitation alone. On the stricter set of held-out layout structures it completed 99 of 144, while the earlier search planner completed 104. The learned compute gate showed little advantage over a random allocation. These results apply to a simulator with a supplied action vocabulary, map and goal representation.

## Autonomous hierarchical planning

Give the simulator delivery goals and a turn budget. PCA chooses which targets to group, what to carry, which route to take and how to recover from unsuccessful actions. The hierarchy and map are supplied. The planner uses learned state transitions and can retain experience across missions.

[Design, local setup and evaluation](research/hierarchical_planning.md) · [Progress](progress.md) · [Per-mission measurements](research/hierarchy_final.jsonl)

On the original machine, run a normal delivery and then force a detour. A fresh clone needs the [local checkpoints](research/hierarchical_planning.md#reproduction).

```powershell
python scripts/autonomous_delivery.py
python scripts/autonomous_delivery.py --regime certain --jam door/0-1/loaded
python scripts/summarize_hierarchy.py
```

The fresh planner completed 224 of 288 simulated missions. Retaining experience and discounting older observations raised that total to 242. Verified strategy reuse reduced search expansions by 12.2% in a separate experiment. These results concern a four-room domain with explicit goals and observable failures.

## Predict and compare possible actions

PCA now has a separate learned transition model. It predicts changes to a structured location graph and compares candidate deliveries before acting. The local demo follows a key inside two containers. One observer misses a move. Changing the price of the safe pickup changes which plan the model recommends.

[Experiment, setup and limitations](research/learned_dynamics.md) · [Decision measurements](research/planning_tradeoffs.jsonl) · [Risk calibration](research/calibration_audit.jsonl)

On the original machine, try both prices. For a fresh clone, follow the [training instructions](research/learned_dynamics.md#reproduction) first.

```powershell
python scripts/plan_world.py
python scripts/plan_world.py --option case,safe,0.45 --option pouch,risky,0
```

On a continuous-price test the learned forecasts selected the best option 90.07% of the time. A hybrid using observed pickup frequencies reached 98.31%. These are simulated two-outcome decisions with explicitly supplied candidates and a fixed risk distribution.

## Track a changing world

PCA can now keep a timeline of moves, handoffs and hidden objects. Ask about an earlier event or the current room. The learned event reader and addressed memory work with explicit state transitions. A missing location can produce an unknown answer.

[Demo, setup, supported grammar and evidence](research/dynamic_world.md) · [Generated benchmark](research/dynamic_results.jsonl) · [Hand-written stories](research/dynamic_holdout.jsonl) · [Progress](progress.md)

On the original machine, run the demo directly. On a fresh clone, [train the local checkpoints first](research/dynamic_world.md#reproduce-the-work).

```powershell
python scripts/query_dynamic.py --trace
```

The demo follows a ball removed from a box. The ball ends in the garden, its previous room was the kitchen, and the box ends in the office.

Three model seeds passed all paired generated scenarios. Each seed answered eight of twelve separately written stories and rejected four. These results apply to controlled location statements, with up to 20 entities, four rooms and 100 events. The event rules, aliases, pronoun resolution and snapshot selection are implemented explicitly.

## Earlier static language interface

A supervised reader now converts controlled English location statements into memory entries. The trained workspace follows references and a small decoder writes a sentence. The demo accepts up to 20 objects and four rooms. It has been evaluated on synthetic grammar, with single-word names and one location per object.

[Setup, input rules, example output and detailed findings](research/language_workspace.md) · [Per-seed results](research/language_results.jsonl) · [Progress](progress.md)

On the original machine, run the last command directly. On a fresh clone, run the setup once from the repository root.

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force train/runs/structured
python scripts/replay_experiment.py --align --output train/runs/structured/aligned.jsonl
python scripts/language_experiment.py
python scripts/language_experiment.py --ask "The box holds the pouch. The cart is in the kitchen. The ball is inside the pouch. The crate contains the box. The cart holds the crate. Where is the ball?"
```

The demo returned “ball is in the kitchen.” after five reads. Across the fresh transfer set, all three seeds produced the correct sentence at every tested depth. A separate unfamiliar question form caused 1,326 rejections before a vocabulary constraint was applied. The report includes those failures and distinguishes learned behavior from the supplied rules.

## Earlier structured and text experiments

[Read the controlled experiments and reproduction guide](research/revival.md) · [Inspect per-run measurements](research/revival_results.json)

The standard latent workspace showed no improvement over simpler text controls in the short local run. A separate structured workspace learned to follow explicit object references using an address-matching objective. It generalized from one to three training links to held-out chains up to 20 links. That experiment supplied structured facts directly. The language demo above adds a separate reader and renderer.

Try the local checkpoint from the project root. On a fresh clone, follow the research guide to train it first.

```powershell
python scripts/query_world.py train/runs/structured/aligned.42.0.pt
```

Start text experiments with `data_pipeline/build_clean_splits.py` and `train/presets/clean_local.json`. The older v5 presets and examples below are historical. Their tokenizer and evaluation splits are unsuitable for reproducing the new runs.

## Original architecture notes

A research-oriented transformer language model implementation featuring multiple attention mechanisms, hierarchical mixture-of-experts routing, and a recursive cognitive processing block.

## Architecture Overview

PCA implements a hybrid transformer architecture with the following key components:

### Multi-Attention Strategy
The model uses different attention mechanisms across layers:
- **GQA (Grouped Query Attention) with RoPE**: Standard attention with rotary position embeddings for early layers
- **Lightning Attention**: Linear attention variant using causal prefix sums for middle layers
- **MLA (Multi-Latent Attention)**: Compressed KV cache attention with shared latent projections for later layers

### Recursive Cognitive Block
A novel post-transformer processing stage that applies hierarchical mixture-of-experts routing through multiple cognitive loops:
- Hierarchical two-level routing (macro groups → micro experts)
- Configurable number of recursive processing loops
- Load balancing and entropy regularization
- Expert usage tracking and co-activation analysis

### Feed-Forward Networks
- Standard MLP with configurable activation
- SwiGLU activation (default)
- Optional MoE layers for reasoning-focused layers

## Project Structure

```
├── attention_modules/          # Multiple attention mechanism implementations
│   ├── gqa_rope/              # Grouped Query Attention with RoPE
│   ├── lightning/             # Linear attention variant
│   ├── mla/                   # Multi-Latent Attention
│   └── registry.py            # Attention layer selection logic
├── cognitive_router/          # Recursive cognitive processing with MoE
│   └── recursive_cognitive_block.py
├── model_core/                # Core transformer components
│   ├── model.py              # Main PCAModel class
│   ├── config.py             # ModelConfig dataclass
│   ├── block.py              # TransformerBlock implementation
│   ├── ffn.py                # Feed-forward network variants
│   └── norms.py              # RMSNorm implementation
├── data_pipeline/            # Dataset preparation and loading
│   ├── build_phase1_dataset.py  # Tokenize and pack sequences
│   ├── dataset_loader.py        # PyTorch dataset for packed sequences
│   ├── filters.py               # Content filtering utilities
│   └── artifacts/               # Generated dataset shards
├── train/                    # Training infrastructure
│   ├── train_step.py         # Main training loop
│   ├── muon.py              # Muon optimizer implementation
│   └── pretrain_phase1_52l_v5.jsonl  # Training configuration
├── tokenizer/               # SentencePiece tokenizer training
│   ├── train_sentencepiece.py
│   ├── validate_tokenizer.py
│   └── README.md
├── scripts/                 # Utility scripts
│   ├── launch_pretrain.py   # Training launcher with checkpointing
│   ├── sample_generate.py   # Text generation
│   └── smoke_test_*.py      # Component tests
└── raw_data_corpus/         # Training corpus
    ├── code_and_systems/    # Programming and technical docs
    └── language_structure/  # Natural language examples
```

## Key Features

### 1. Hybrid Attention Mechanisms
Different attention types are selected based on layer index:
- Layers 0-3: GQA with RoPE (standard attention)
- Layers 4-15: Lightning Attention (linear complexity)
- Layers 16+: MLA (compressed KV cache)

### 2. Hierarchical MoE Routing
The cognitive block uses two-level routing:
- **Macro router**: Selects top-k expert groups
- **Micro routers**: Select top-k experts within each group
- Supports both softmax and sigmoid gating
- Includes load balancing and entropy regularization losses

### 3. Packed Sequence Training
Efficient training on variable-length documents:
- Documents tokenized and packed into fixed-length sequences
- No padding waste
- Sharded storage for large datasets
- Manifest-based indexing

### 4. Flexible Configuration
Extensive configuration options via `ModelConfig`:
- Model dimensions and layer counts
- Attention mechanism boundaries
- MoE parameters (experts, groups, top-k)
- Cognitive loop iterations
- FFN dimensions and activation types

## Installation

```bash
pip install -r requirements.txt
```

Requirements:
- PyTorch >= 2.1.0
- NumPy >= 1.24.0
- SentencePiece >= 0.1.99

## Quick Start

### 1. Train Tokenizer

```bash
python tokenizer/train_sentencepiece.py \
  --input-dir ./raw_data_corpus \
  --output-dir ./tokenizer/artifacts \
  --model-prefix pca_tokenizer \
  --vocab-size 32000 \
  --min-english-ratio 0.85 \
  --ascii-only
```

### 2. Build Training Dataset

```bash
python data_pipeline/build_phase1_dataset.py \
  --input-dir ./raw_data_corpus \
  --tokenizer-model ./tokenizer/artifacts/pca_tokenizer.model \
  --output-dir ./data_pipeline/artifacts/phase1 \
  --seq-len 8192 \
  --shard-sequences 1024 \
  --workers 8
```

### 3. Launch Training

```bash
python scripts/launch_pretrain.py \
  --config train/pretrain_phase1_52l_v5.jsonl \
  --checkpoint-dir ./checkpoints \
  --keep-last 3
```

## Model Configuration

Example configuration for a 52-layer model:

```python
from model_core.config import ModelConfig

cfg = ModelConfig(
    vocab_size=32000,
    d_model=2048,
    n_layers=52,
    n_heads=16,
    n_kv_heads=4,
    max_seq_len=8192,
    ffn_kind="swiglu",
    
    # Attention boundaries
    gqa_layers=4,
    lightning_end_layer=16,
    mla_latent_dim=512,
    
    # Cognitive block
    cognitive_loops=5,
    cognitive_num_experts=8,
    cognitive_num_groups=2,
    cognitive_top_k=2,
    cognitive_groups_top_k=1,
    cognitive_gate_type="sigmoid",
    cognitive_aux_alpha=0.01,
    cognitive_entropy_alpha=0.001,
)
```

## Training Details

### Optimizer
- Muon optimizer for all trainable parameters
- Orthogonalization via Newton-Schulz iteration

### Loss Components
- Cross-entropy language modeling loss
- MoE load balancing loss (cognitive block)
- Entropy regularization (cognitive block)

### Data Pipeline
- Packed sequences (no padding)
- Fixed sequence length (8192 tokens)
- Sharded storage with manifest indexing
- Optional factual content filtering

## Inference

```python
import torch
from model_core.model import PCAModel
from model_core.config import ModelConfig

# Load model
cfg = ModelConfig()
model = PCAModel(cfg)
model.load_state_dict(torch.load("checkpoint.pt"))
model.eval()

# Generate
input_ids = torch.tensor([[1, 2, 3, 4]])  # Your token IDs
with torch.no_grad():
    output = model(input_ids)
    logits = output["logits"]
```

## Testing

Run component tests:

```bash
python scripts/smoke_test_task3.py  # Tokenizer
python scripts/smoke_test_task4.py  # Attention modules
python scripts/smoke_test_task5.py  # Model forward pass
python scripts/smoke_test_task7.py  # Cognitive router
python scripts/smoke_test_task8.py  # Training step
python scripts/smoke_test_task9.py  # Data pipeline
```

## Architecture Details

### Attention Layer Selection
```python
def get_attention_kind(cfg, layer_idx):
    if layer_idx < cfg.gqa_layers:
        return "gqa"
    elif layer_idx < cfg.lightning_end_layer:
        return "lightning"
    else:
        return "mla"
```

### Cognitive Block Flow
1. Input normalization (RMSNorm)
2. Hierarchical routing (macro → micro)
3. Expert application with weighted mixing
4. Residual connection
5. Repeat for N cognitive loops

### MoE Routing
- **Load Balance Loss**: Encourages uniform expert usage
- **Entropy Regularization**: Prevents routing collapse
- **Co-activation Tracking**: Monitors expert interaction patterns

## Performance Considerations

- **Memory**: MLA reduces KV cache size via latent compression
- **Speed**: Lightning attention provides linear complexity for middle layers
- **Efficiency**: Packed sequences eliminate padding overhead
- **Scalability**: Hierarchical MoE routing scales to many experts

## Research Features

- Multiple attention mechanisms in a single model
- Recursive cognitive processing with MoE
- Hierarchical expert routing
- Comprehensive routing statistics and telemetry
- Flexible layer-wise configuration

## License

This is a research project. Check with the repository owner for licensing details.

## Citation

If you use this code in your research, please cite appropriately.

## Contributing

This is a research codebase. Contributions should maintain the experimental nature while ensuring reproducibility.
