# Continual PCA experiment

This 29,718,597 parameter model continues [AdaptiveOmni](adaptive.md).
It preserves the previous checkpoint directory and starts fresh AdamW
moments. The first quarter of the time budget emphasizes next-token
training. Later batches emphasize answer-masked tuning. Both phases
retain all 11 tasks. Each scheduling block visits every task once, then
samples 17 additional visits using development losses. Higher-error
answers receive extra weight during training only.

## Data and evaluation

* The [SQuAD 1.1 training file](https://rajpurkar.github.io/SQuAD-explorer/)
  supplies 4,273,814 article tokens for continuation and 31,152 training,
  1,903 development and 1,413 test question/context pairs. Article titles
  determine the partition. Only training articles enter continuation.
* [Apple MKQA](https://github.com/apple/ml-mkqa) supplies 155,918 training,
  8,230 development and 8,802 test pairs across 26 language and locale
  codes. English source queries determine partitions for all translations.
  This repurposes an evaluation set. Do not report the original benchmark
  as unseen. Strings shared across languages are deduplicated, so coverage
  varies. Complete answers must fit the 256-token context with their prompt.
  Corpus files stay local. See each source for attribution and terms.
* Three latent refinement passes process prompt tokens only. Teacher-forced
  decoding can access earlier answers causally. The memory ablation retains
  the prompt in the decoder and replaces its workspace with the latent seed.
  For each code, divide full or seed loss sums by tokens, and exact counts
  by n. Exact scoring requires every reference token including EOS. It gives
  no credit for alternate valid answers.
* A procedural environment pairs text with 16 cubed occupancy grids.
  Separate splits contain 1,658, 200 and 200 shape, size and location
  combinations. A policy samples five attributes and receives intersection
  over union minus the greedy baseline. This one-step policy gradient
  supplements supervised prediction. A 3D convolution reads grids for
  captioning. Generated OBJ files are occupied points for one sphere,
  cylinder or cube. The experiment does not cover arbitrary meshes.
* Image and four-frame video flow compare matched and batch-shifted
  conditions under identical noise. Duplicate captions can tie. The
  digit recognizer scores synthesized spectra during training. This
  feedback can reward classifier artifacts. Listening tests and independent
  prompt-fidelity tests remain necessary.

## Local run

Use the previous prepared data and the project Python environment.
The trainer prevents Windows idle sleep while its process lives. Shutdown,
manual sleep and lid policies can still interrupt it. The budget includes
validation and checkpoint time. The first checkpoint follows 28 updates,
then every 500 updates. The best score averages six relative development
costs, including one minus spatial IoU. It does not measure all 11 tasks.
The latest checkpoint also saves at normal exit. A STOP file in the run
folder requests a clean stop. Remove that file before resuming.

```powershell
$py = 'lrm-matrix/Scripts/python.exe'
& $py -m data_pipeline.knowledge
& $py -m train.continual --init train/runs/adaptive/best.pt --hours 10
# After interruption only
& $py -m train.continual --resume
# Compare initial.pt and best.pt on development data before final testing
& $py -m scripts.knowledge_eval train/runs/continual/best.pt
& $py -m scripts.adaptive_eval train/runs/continual/best.pt --out train/runs/continual --device cuda
& $py -m scripts.adaptive_predict 'small sphere at x2 y1 z3' --checkpoint train/runs/continual/best.pt --out train/runs/continual/example
```
