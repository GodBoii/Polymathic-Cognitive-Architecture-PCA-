# Unified PCA lab notebook

## Baseline at 9c947c8

The goal is bidirectional learning between text and media through one workspace.
The old multimodal forward computes shifted text cross entropy. Its image, audio
and video heads emit one vector per latent regardless of resolution. No media
target reaches those heads in the original trainer. The smoke test adds only
workspace regularization to text loss. Passing that test cannot show generation.
The existing 72 tests passed before changes. The local SentencePiece artifact
has 4,096 entries and round-trips the validation script's default English prompt.
The previous CLI defaults to 32,000 output classes, so match it to the tokenizer.

## Implementation plan and acceptance criteria

Keep legacy checkpoints usable through their original entry point. Reuse the
modality encoders, masked Transformer, gated recurrent workspace and causal
text decoder. Query the workspace with output positions independent of latent
count. Optimize both directions separately so a decoder never receives the
answer through the source. Check gradients, masking, geometry, held-out
conditioning against shuffled inputs, and interrupted versus uninterrupted
training. Start on real handwritten digit images. Keep simulator results
separate from neural model evaluations.

## Implementation and use

The new entry point is `python -m train.unified` from the repository root.
The old multimodal trainer remains a separate caption-only experiment.

```mermaid
flowchart LR
    A[UTF-8 bytes] --> E
    B[RGB tiles] --> E
    C[Waveform blocks] --> E
    D[Frame tiles + time] --> E
    E[Masked Transformer] --> W[8 latent slots]
    W --> R[Gated attention and feedforward]
    R --> W
    W --> T[Causal byte decoder]
    W --> Q[Learned output position queries]
    Q --> I[RGB tiles to PNG]
    Q --> S[PCM samples to WAV]
    Q --> V[Frames to animated GIF]
```

[UnifiedPCA](../model_core/unified.py) extends the original multimodal model.
The CPU preset has 231,802 parameters, width 64, four attention heads,
one encoder and one text decoder block, and one recurrent update by default.
It uses direct regression because a deterministic prototype makes output
geometry and conditioning easy to test. Squared error tends to average valid
answers. There is no sampling of diverse images, perceptual codec or speech synthesis.
The network emits raw tensors. Pillow and wave package them for playback.

[Training](../train/unified.py) uses AdamW, gradient norm limit 1, learning
rate .002 and 32 pairs sampled with replacement. Each update uses two passes
with shared weights. Text predicts each supplied media tensor. One medium
predicts the caption, rotating by step when several are available. The loss
is shifted byte cross entropy plus four times the sum of mean squared errors
for present outputs. The weight is a pilot choice. The original latent penalties
and expert router are off. Simultaneous input fusion is supported and tested
for masking, but ordinary training here uses separate sources. No performance
claim for arbitrary fused inputs or direct audio-to-video follows.

### Reproduce and continue

```powershell
python -m pip install -r requirements.txt
python -m train.unified --run train/runs/unified42 --steps 1000
python -m scripts.unified_audit train/runs/unified42/latest.pt
python -m scripts.unified_generate train/runs/unified42/latest.pt --text 7 --out train/runs/demo
python -m scripts.unified_generate train/runs/unified42/latest.pt --image train/runs/demo/image.png --out train/runs/readback
python -m train.unified --av --init train/runs/unified42/latest.pt --run train/runs/unifiedAV --steps 900 --every 150
python -m scripts.unified_generate train/runs/unifiedAV/latest.pt --text 7 --out train/runs/seven
python -m scripts.unified_audit train/runs/unifiedAV/latest.pt
python -m unittest discover -s tests
```

Use fresh output directories on a fresh clone. On the original machine the
checkpoints already exist. To keep training the text/image model after the
benchmark, use the following command. Stop with Ctrl+C and repeat to resume.

```powershell
python -m train.unified --run train/runs/unified42 --resume --forever --every 100
```

Use one writer per run. A finite --steps N adds N updates. Every interval and
at a finite run's end, latest.tmp replaces latest.pt atomically before validation.
An interruption can discard updates since the last save. metrics.jsonl is
append-only and can lack an entry if validation was interrupted. Resume restores
optimizer, model, sampling RNG and step and checks content digest, architecture,
runtime settings and modality order. The CPU restart test compares all optimizer
tensors, weights and RNG exactly. CUDA is optional and unverified. Changing
data requires --init with a new directory, which starts fresh optimizer and
step state. The loop resamples a fixed in-memory snapshot. It does not watch
folders, download data, start on login or perform continual memory consolidation.
Keep local weights and media in ignored train/runs.

### Real file interface

Pass --manifest path/to/pairs.jsonl. Each line has the following form.

```json
{"split":"train","text":"red five","image":"a.png"}
{"split":"val","text":"blue two","image":"b.png"}
```

Supply at least two rows per split. All rows need the same media keys. Add
optional audio (mono or downmixed PCM WAV, 1,024 samples at 8 kHz) and video
(four-frame animated image). Paths stay within the manifest directory. Images
are RGB resized to --side, default 8, even and at most 16 with this preset.
The loader checks exact processed media overlap, not semantic near duplicates.
The UTF-8 byte vocabulary has 256 values and four reserved IDs, avoiding unknown
characters or training a vocabulary on evaluation data. Captions allow 126 bytes.
It trades length efficiency for portability. Use small, licensed paired corpora.
All files are decoded into memory. The preset is unsuitable for long clips,
high resolution or large streaming datasets.

### Text and image evidence

The bundled scikit-learn digits split uses the first 1,437 for training and
last 360 for validation. Each target caption is a single digit. Same settings
and data order for zero and one refinement at seeds 42, 43, 44. Use --seed
and --refine 0 or 1 with separate runs. Equal updates do not equal compute.
Exact means decoded caption match. Shifted controls rotate held-out targets
by 180, preserving their distribution. MSE uses values in [-1,1].

| Recurrent steps | Seed 42 | Seed 43 | Seed 44 | Mean exact | Mean image MSE |
|---|---:|---:|---:|---:|---:|
| 0 | 88.06% | 85.56% | 88.89% | 87.50% | .19293 |
| 1 | 91.11% | 87.50% | 85.83% | 88.15% | .19308 |

One update gained seven matches in 1,080 paired evaluations, lost on seed 44
and slightly increased pixel error. Keep the bypass. Logistic regression on
the same images reached 91.11%. At seed 42 the recurrent model scored 7.78%
shifted and .19074 image MSE versus .40923 shifted, .29496 for a global mean
and .18490 for the training mean per digit. A classifier trained on real digits
read all ten generated prototypes correctly. Bypassing recurrence at inference
gave 91.39% with .19347 MSE. This is evidence for conditioning, with no clear
advantage over simple supervised methods.

### Four-channel follow-up

Warm-started from seed 42. Synthetic audio has a pulse at a class-dependent
position. Video rolls each digit right one pixel per frame. Same pulse codes
recur in validation, so audio measures lookup. The model can read a digit
from any single frame. Temporal reasoning is untested.

| Input to caption | Exact | Shifted | Text to medium MSE | Shifted |
|---|---:|---:|---:|---:|
| Image | 87.22% | 9.44% | .19192 | .39813 |
| Pulse | 100% | 8.33% | .00040 | .02048 |
| Moving digit | 84.17% | 8.89% | .19455 | .39932 |

Each independently reloaded output file for 7 decoded to 7. Image recognition
fell 3.89 points during this second stage. The experiment changes both data
and update count, so the source of this regression remains unresolved.

### Multiword caption transfer

[Recorded curves and controls](unified_results.jsonl) · [System audit](unified_audit.md)

```powershell
python -m scripts.unified_pairs train/runs/colors
python -m train.unified --manifest train/runs/colors/pairs.jsonl --run train/runs/composition --steps 1200 --every 300
python -m train.unified --manifest train/runs/colors/pairs.jsonl --run train/runs/fields --fields --steps 1200 --every 300
python -m train.unified --manifest train/runs/colors/pairs.jsonl --run train/runs/views --color-shape --steps 1200 --every 300
python -m scripts.audit_composition train/runs/colors/pairs.jsonl train/runs/composition/latest.pt train/runs/fields/latest.pt train/runs/views/latest.pt
```

Each digit appeared in two of three colors in training and its remaining color
in validation. No complete caption crossed splits. Each row below uses the same
360 validation images. All methods recognized every color.

| Method | Exact captions | Digit words correct | Text to image MSE |
|---|---:|---:|---:|
| Whole caption | 0 | 0 | .10844 |
| Two prompts, same image | 0 | 0 | .13284 |
| Two prompts, distinct visual inputs | 323 | 323 | .11215 |
| Strongest channel and logistic regression on grayscale | 328 | 328 | unavailable |

The first model returned blue six for blue two. The second returned blue three.
The third returned blue two. Two prompts explicitly specify field position,
doubling caption examples per step. The third also replaces the color input
with each channel's spatial maximum and the shape input with the per-pixel
maximum across channels. The model still has to learn the words. This prior
fits a single colored digit on black and need not transfer to real images.
It repaired captioning but did not improve generation MSE. The two follow-ups
were designed after seeing the same validation failures. An untouched test set
and additional seeds are needed before drawing a broader conclusion.
