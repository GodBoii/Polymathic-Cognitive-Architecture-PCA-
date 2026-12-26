# One-hour object and multimodal experiment

## Before training

The original Studio run continued to update 4,418 and stopped cleanly.
Its frozen local checkpoint is train/runs/studio/latest.pt. The new run
starts in train/runs/omni and includes every previous model tensor and
the 512-entry memory. A new AdamW optimizer uses 0.000025 on inherited
weights and 0.00045 on new trainable weights. The old optimizer cannot
directly represent the new parameter groups. The initial checkpoint
captures this state before any new-task updates. The new model has
27,285,709 parameters, including 26,358,701 trainable.

The RTX 3050 Laptop GPU began the timed run at 07:58:41 UTC on December 26,
2026 (13:28:41 local). Training time measures synchronized wall time inside
updates, including batch loading, forward pass, loss, gradients, clipping and
optimizer work. Each update contributes at most five seconds to avoid
crediting long stalls. Initialization, evaluation, checkpoint writes and
pauses do not count. The run saves an independent timed.pt at 3,600 seconds
and continues writing latest.pt. This is elapsed training-loop time,
not a hardware measurement of GPU kernel occupancy.

## Four bottlenecks and design choices

* Resolution. The existing images stay at 64 pixels. New photographs are
  decoded from their source pixels at 128×128. Resizing stretches both axes
  to a square while retaining normalized coordinates. An ImageNet-pretrained
  [MobileNetV3 Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)
  is frozen. Combine 8×8 local and 4×4 semantic feature maps, with a residual
  2× upsampler for generation. This is transfer learning. No claim that all
  perception arose from PCA or that upsampling fixes OCR on legacy inputs.
* Diversity. Eight verified [COCO parquet shards](https://huggingface.co/datasets/detection-datasets/coco)
  supply 23,456 photographs, 22,279 training and 1,177 held out by image ID
  modulo 20. This is a custom split of training shards, not official COCO
  validation. No duplicate IDs cross the split. Exact content and near
  duplicates across datasets have not been ruled out. The original 4,125
  training examples still participate in replay. They have a separate 519
  example validation split.
* Semantics. Up to four largest annotated objects per image supervise a
  decoder with four learned, interacting queries. Each predicts a class or
  empty slot and a normalized center, width and height. Exact minimum-cost
  matching over 24 permutations avoids assigning meaning to slot order.
  The loss combines class cross entropy, L1 box distance and a separate
  multi-label presence loss. Spatial captions are derived from annotations
  and express size, position and the relative centers of the two largest
  boxes. These are constructed labels, not human-authored scene narratives.
  The model receives only pixels at detection time. Object tokens enter
  the shared encoder alongside ordinary image patches. Captions and visual
  contrast train the shared workspace. Boxes are not tracked identities.
* Language. A 4,096-piece SentencePiece BPE vocabulary with byte fallback
  fits training passages only. Pretraining predicts the next piece in
  128-token causal windows using the existing decoder, independent latent
  seeds and a new tied embedding. No passage suffix enters the encoder.
  The inherited byte captioner remains available for controlled comparisons.
  This is a separate subword path, not a wholesale migration of all tasks.

## Sources, limits and attribution

* [COCO](https://cocodataset.org/) annotations and individual photographs
  retain their respective source terms. Shard URLs and LFS checksums are
  resolved in data_pipeline/omni_fetch.py. Only the four largest annotations
  are used. File-backed RGB batches avoid allocating the full image corpus
  in RAM.
* [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset)
  by Jakobovski and contributors, CC BY-SA 4.0. 2,500 training recordings,
  500 from the held-out speaker yweweler. PCM16 at 8 kHz is peak-normalized
  and cropped or padded to 6,144 samples. A 256-point STFT with 128-sample
  hop feeds a temporal encoder. Classification, byte transcription and
  text-conditioned log-magnitude regression share PCA. Phase reconstruction
  at inference is approximate. This is isolated digit speech, not conversation.
* [Weizmann Actions research mirror](https://huggingface.co/datasets/dronefreak/Weizmann-Actions).
  Gorelick, Blank, Shechtman, Irani and Basri, Actions as Space-Time Shapes
  (2007). The mirror describes unofficial redistribution with no specific
  original license. Clips are kept locally for this research evaluation.
  83 training clips, ten clips from the held-out actor Daria. Decode 32
  evenly spaced frames, then sample four with a variable stride. Temporal
  convolutions on frame differences supplement ordinary frame tokens.
  Action and order classification, caption prediction, frame and motion
  losses are trained. Some actions are reversible and static backgrounds
  can be shortcuts. No synchronized speech-video examples are present.
* [Project Gutenberg](https://www.gutenberg.org/) texts use the IDs in
  data_pipeline/omni_media.py and data_pipeline/expand.py. Fifteen works
  contribute 20,480 distinct passages after length filtering and exact
  validation overlap removal. The Time Machine is held out (229 passages).
  This gives 2,646,395 train and 45,730 held-out subword IDs. The text is
  mainly historical fiction and essays. Sampling windows can cross passage
  boundaries with EOS/BOS markers.

## Schedule

Each eight-update cycle has three object batches of eight, two subword
batches of sixteen, one speech batch of sixteen, one video batch of eight
and one Studio replay batch of four. Each uses BF16 autocast and a separate
optimizer update with norm clipping at 1. Startup and interval checks use
fixed smoke batches, not the final held-out evaluation. The input manifests
are frozen and checked by digest on restart. This timed experiment does not
automatically incorporate newly downloaded shards. The prior trainer's
inbox functionality remains available separately.

## Frozen evaluation protocol

The initialization carries all previous weights from Studio step 4,418.
New heads are initially untrained and the visual backbone uses its published
ImageNet weights. Fresh-head baselines measure learning since expansion.
Legacy caption, prose and matching scores compare directly across models.
Unrelated loss scales, especially bytes versus subwords, are not comparable.

* Object recognition uses the highest-scoring class from the presence head
  and accepts any of the retained annotations. Always answering person hits
  612 of 1,177 images. The image-shift control rotates predictions one row
  within each group of twelve. The coarse control downsamples 128 to 64 then
  interpolates back to 128 at evaluation time. It is not a retrained model.
* Detection uses the highest logit per slot, ignores empty predictions,
  sorts by confidence and greedily matches remaining ground truth of the
  same class at intersection over union of at least 0.50. One box can earn
  at most one match. Precision divides by nonempty predictions, recall by
  3,709 annotations. These scores are not official COCO average precision.
* Compare caption cost and RGB MSE against a one-position rotation in the
  same batch. Teacher forcing supplies preceding caption characters. Low
  cost does not guarantee successful free generation.
* Speech evaluates all 500 examples from one unseen speaker. Classification
  accuracy differs from free transcription. Compare predicted log spectra
  with the true spoken digit and a different digit prompt. The samples use
  32 iterations of Griffin-Lim and normalize each waveform to half peak.
* Video uses four frames at positions 8, 13, 18, 23 of each held-out
  32-frame sequence. Repeated first frames and reversed sequences test
  motion dependence. The order task scores ten forward plus ten reversed
  sequences. Compare generated motion magnitude against the actual videos.
  Static scenery can dominate absolute pixel errors.
* Language scores 45,696 next-piece predictions from The Time Machine using
  non-overlapping target blocks of 128 pieces. Lower natural-log loss is
  better. No deterministic decoding can directly be inferred from this loss.
* The legacy full-pool retrieval and caption comparison reuse the original
  519 examples and domain-specific candidate pools. Main comparisons use
  raw scores, with the same duplicate-caption allowance and memory checks
  as the [grounding study](grounding.md).

## Local setup and commands

The original laptop uses Python 3.13 with torch 2.10.0+cu128 and
torchvision 0.25.0+cu128. Use compatible matched wheels for your device.
Keep roughly 8 GB free for a fresh import plus the earlier corpus. Inputs
and checkpoints stay under the ignored train/runs path. The following
commands illustrate a fresh run from the original Studio checkpoint.
Do not launch on top of the current writer. The earlier book sources are
cached under train/runs/sources. Original art inbox shards must match the Studio
checkpoint's recorded history.

```powershell
$py = ".\lrm-matrix\Scripts\python.exe"
$data = "train/runs/omni-data"
$run = "train/runs/omni"
& $py -m pip install -r requirements-data.txt
& $py -m data_pipeline.omni_fetch $data audio
& $py -m data_pipeline.omni_fetch $data video
& $py -m data_pipeline.objects $data --count 8
& $py -m data_pipeline.omni_media $data speech video language
& $py -m train.omni --run $run --data $data --init train/runs/studio/latest.pt --seconds 3600 --forever
```

To inspect, request a clean stop or resume, use these separately. Wait for
the stopped event and process exit before removing the marker. Reboot does
not restart training. The writer saves every 500 updates, at the first full
cycle and on a clean stop. A forced exit can lose up to 500 updates. A
1 GiB free-space check precedes each checkpoint. The timer resumes from
the saved cumulative seconds. The recorded run keeps training after one hour.
If running indefinitely, monitor available power, heat and disk space.

```powershell
Get-Content train/runs/omni/progress.jsonl -Tail 3
Get-Content train/runs/omni.err -Tail 5
New-Item -ItemType File -Path train/runs/omni/STOP
# After the stopped event, when ready to continue
Remove-Item -LiteralPath train/runs/omni/STOP
& $py -m train.omni --run $run --data $data --resume --seconds 3600 --forever
```

To score and sample from a fixed checkpoint use the following commands.
CPU evaluation avoids reserving a second CUDA context. The sample script
writes predicted boxes and ground truth side by side, generates scenes
from the annotation text, exports ten clips, spoken digit predictions,
action captions, text completions, and predictions on the legacy prompts.
The multi-action GIF places bend, run and one-handed wave left to right.

```powershell
& $py -m scripts.omni_eval "$run/timed.pt"
& $py -m scripts.omni_samples "$run/timed.pt"
& $py -m unittest discover -s tests
```
