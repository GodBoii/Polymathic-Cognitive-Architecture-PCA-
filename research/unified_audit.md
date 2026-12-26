# Which parts of PCA have earned a place?

Baseline revision 9c947c8. I reran all 72 pre-existing unit tests, all eight
smoke programs, tokenizer validation and five summary programs (planning,
hierarchy, rules, discovery and representation). All exited successfully.
The final suite includes six new tests. Historical numbers below come from
the linked studies and stored records. I did not retrain every historical
policy or reproduce the original GPU memory profile. New unified runs used
PyTorch 2.12.1 CPU and two threads. The current interpreter has no CUDA support.

## Component decisions

| Component | Audit finding | Decision |
|---|---|---|
| Tokenization | Local SentencePiece has 4,096 pieces and round-trips a basic English prompt. No evidence of optimal compression. The legacy trainer has independent vocabulary settings. | Keep for previous checkpoints. Byte IDs remove that dependency for short captions. |
| Data | Original loader checks caption leakage for named caption tasks, but falls back to source text for some missing targets. Media resizing, truncation and copying inputs to targets can change the question being measured. | Keep legacy results separate. New paired files require explicit captions and train/val split, a media root and duplicate checks after decoding. |
| Transformer and attention | Mixed GQA, lightning and MLA layout runs. Causal smoke changed the suffix with zero prefix change. This tests execution and isolation, not speed or accuracy against dense attention. | Reuse dense attention in the small encoder and decoder. No evidence to pay for multiple attention implementations here. |
| Cognitive router | Expert smoke produced finite logits and auxiliary values. No matched expert versus dense multimodal result. | Leave out. Nonzero load balance does not establish helpful routing. |
| Three phases | The [revival](revival.md) text validation losses at zero and four refinements were 7.24920 and 7.24715. The small decoder reached 7.24711. | Keep distinct source and output streams for conditioning and leakage prevention. Language superiority remains unproven. |
| Workspace | Structured address matching solved supplied pointer tasks. Ordinary PCA was at chance on balanced chains. The new digit ablation changes sign across seeds. | Keep the bypass and compare future tasks against it. Explicit pointers are a separate inductive bias. |
| Optimization and restart | Original tests cover initialization, Muon shapes, masks and CPU restart. New test compares four uninterrupted updates with two plus two, including AdamW moments and RNG. | Use plain AdamW as the control. No GPU reproducibility claim. |
| Native media | Old heads had no direct supervised media loss. New position queries train on actual patches, sample blocks and frames. Gradient tests cover input projections, workspace, output queries and heads. | Usable for small paired experiments. The regression decoder cannot recover ambiguous detail or diverse samples. |
| Language and history | [Language reader](language_workspace.md) has constrained vocabulary. [Dynamic world](dynamic_world.md) passed 25,920 generated questions but rejected four of twelve hand-written stories. Rules update history. | Useful tests of reference resolution. No general language or learned belief-tracking claim. |
| Prediction and planning | [Dynamics](learned_dynamics.md) benefited from explicit risk counts. [Hierarchical search](hierarchical_planning.md) won the stronger layout comparison in [learned planning](learning_to_plan.md). | Retain search and counts as baselines. No evidence supporting an always-on learned compute gate. |
| Practice | [Replay](self_practice.md) scored 407/576 versus one with shuffled rewards. In a separate comparison the practiced policy scored 448 versus 449 for the heuristic. | Feedback is informative. Keep heuristic comparison. |
| Changing rules | [Context memory](changing_rules.md) scored 700/1080 versus 690 for discounted counts. Stable environment scores were 229 versus 230. | Niche advantage on recurring rules, worse initial forecasts. Continuous SGD is different from this experiment. |
| Discovery | [Change detection](discovery.md) scored 1300/1920 against 1273 for random experiments with the same detection. | Keep matched controls. The benefit of active selection is smaller than a comparison without detection suggests. |
| Concepts | [Transfer](representations.md) gained 284/2304 at 24 examples and lost seven at 96. The sensor basis and family of rules are supplied. | Test low-data transfer on new sensors before integrating. |
| General intelligence | Fixed vocabularies, narrow media, explicit graph rules and limited interventions. | No general-purpose intelligence demonstrated. |

## Research triage

* [Moonshot Kimi K2.5](https://arxiv.org/html/2602.02276v1) motivates joint
  text and vision optimization. Each update trains both directions here.
* [DeepSeek Janus](https://arxiv.org/abs/2410.13848) separates visual
  representations for understanding and generation. PCA uses independent input
  projections and generation queries with a shared workspace. It does not
  implement Janus's discrete image tokenizer.
* [OpenAI GPT-4o](https://openai.com/index/hello-gpt-4o/) illustrates shared
  end-to-end multimodal training. The public description supplies no recipe
  for reproducing the model. Our decoder directly predicts continuous signals.
* [Thinking Machines Inkling](https://thinkingmachines.ai/model-card/inkling/)
  documents multiple input types and text output. We score each input separately
  before claiming fusion. No dependence on its weights.
* [Anthropic tracing](https://www.anthropic.com/research/tracing-thoughts-language-model)
  motivates testing model behavior when computation changes. Our checks use
  a whole-block bypass and mismatched pairs, with no attribution graph claims.
* The [arithmetic tensor geometry manuscripts](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/README.md)
  concern mathematical proofs. Their existence does not supply a training
  algorithm. [Anthropic's formalization audit](https://www.anthropic.com/research/tools-for-a-golden-library)
  highlights why checking a statement's meaning matters alongside formal checks.
  I did not independently validate the supplied list of conjecture claims.
  An asymptotic multiplication bound alone gives no measured speedup at width
  64. Keep PyTorch kernels until a concrete replacement wins runtime and
  numerical accuracy tests on the target machine.

## Checks that could change these decisions

Use held-out writers, backgrounds, vocabulary and camera changes. Compare
against a matching nonrecurrent model at equal wall time. For video, make
time reversal change the correct answer and score shuffled frames. For audio,
hold out speakers and use real licensed recordings. For long-running training,
move beyond the in-memory corpus, version the stream cursor and measure
retention on earlier tasks before and after every change of data.
