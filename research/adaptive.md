# Adaptive multimodal training

## Migration and data decisions

The earlier 27.3M-parameter Omni trainer remained active while preparing
the new data. The new run inherits the model, including its memory. AdamW
starts fresh with two parameter groups because the architecture adds new
heads. All previous keys must load. Pretrained MobileNetV3 remains frozen.
The prior run and its one-hour and two-hour snapshots remain separate.

* [COCO](https://huggingface.co/datasets/detection-datasets/coco) shards
  eight and nine add 5,864 source photographs and 18,561 retained boxes.
  The original eight-shard test partition stays fixed. The additional
  held-out image IDs alternate between development and new test sets.
  Two temporary parquet downloads were removed after checksum verification
  and conversion. The local prepared shards remain available.
* [Databricks Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
  is licensed CC BY-SA 3.0. This local adaptation normalizes whitespace,
  removes duplicate questions and retains complete prompts and answers
  fitting 256 subword IDs. A stable hash of the case-folded instruction
  assigns 8,771 training, 467 development and 490 final examples. Context
  and question tokens are visible but excluded from the training loss.
  The answer and end marker are scored. This targets short instruction
  following and context use. Long-document reasoning remains untested.
* [GRID Audio-Visual Lombard Speech Corpus](https://zenodo.org/records/3736465)
  by Najwa Alghamdi, Steve Maddock, Ricard Marxer, Jon Barker and Guy J.
  Brown, CC BY 4.0. The audio, frontal video and alignment archives were
  checked against the source sizes and published digests. We resample
  audio to 8 kHz and use the first two phoneme-delimited words of each
  selected utterance. The first is a command, the second a color. The
  labels come from recording codes. Each word supplies its audio, four
  interior video frames, the third frame as an image, and a transcript.
  The mismatched clip is the other word by the same speaker in the same
  recording. This tests word correspondence, not millisecond lip sync.
  Speakers 2–6 are reserved for the final test, 7–11 for development.
  The sample is constrained English speech, not a general audiovisual corpus.

## Implemented changes

1. A shared 3D convolutional velocity network learns conditional flow from
   Gaussian noise to compressed image or video codes. The inherited codec
   trains with absolute reconstruction and image-gradient errors. Still
   images use a 16×16 latent plane. Four video frames use 8×8 planes with
   temporally correlated initial noise and an extra motion objective.
   Sampling uses 24 Euler steps. Direct decoders remain available as controls.
2. A patch-attention map refines each of four query boxes. A zero-initialized
   final residual initially preserves all inherited boxes. Training combines
   coordinate error, generalized intersection over union and a spatial target
   around the matched center. Category predictions are still evaluated at
   IoU 0.5 using the earlier one-to-one detection protocol.
3. Instruction batches reuse the existing causal 4,096-piece language
   decoder. Historical prose, direct captions and previous speech and
   video tasks continue through replay.
4. Audio, motion and still-image states receive separate modality offsets.
   A shared Transformer mixes all three before transcript decoding and
   word classification. A separate visual-only pass and a match discriminator
   let us test whether audio dominates. The transcript is never supplied to
   the classifier. It conditions the spectrum and frame synthesis branches.
5. Every round includes each of seven tasks at least once and 17 weighted
   draws. Every 250 updates, plus an early 24-update check, the trainer scores
   fixed subsets of 48 development examples per new task. The three adaptive
   weights increase for loss plateaus or regressions, bounded between half
   and twice base weight. The other four retain their base weights before
   normalization. The best checkpoint minimizes the mean of instruction
   token cost, audiovisual classification loss and detection loss, each
   relative to its own starting value. This score does not optimize subjective
   generation quality. Final test examples never drive this choice.

## Actual run and reproducible commands

The previous continuous trainer stopped cleanly at Omni step 68,543.
A copy of its learned parameters is present in adaptive/initial.pt, which
also has the new modules before training. The region residual is initially
zero. The new word and sync heads and the new flow architecture begin
untrained. Compare direct decoders and inherited recognition metrics with
the previous checkpoint. The new heads measure learning since migration.
A single trajectory cannot isolate which training change caused a gain.

All three GRID archives passed published size and MD5 checks. The importer
skipped unreadable clips and continued until 32 usable utterances per speaker
were selected. There are 3,456 word pairs, with 2,816 for training, 320 for
development and 320 held out. Images total 27,834 training scenes, 155 new
development scenes, 154 new test scenes and the unchanged original 1,177.
The earlier corpus, tokenizer, spoken digits, action videos and file-backed
COCO scenes are required. See [Omni setup](omni.md). Use the same matching
CUDA PyTorch/Torchvision environment and install scipy for waveform resampling.
The imported media and model checkpoints remain local. There is no automatic
download loop during optimization.

```powershell
$py = ".\lrm-matrix\Scripts\python.exe"
$run = "train/runs/adaptive"
$data = "train/runs/next-data"
& $py -m data_pipeline.next_fetch $data
& $py -m data_pipeline.objects train/runs/omni-data --count 10
& $py -m data_pipeline.grid_words $data
& $py -m data_pipeline.instruction_pairs $data
# Fresh run only, requires a separate unused run folder
& $py -m train.adaptive --init train/runs/omni/latest.pt --run train/runs/new-adaptive
```

The live run uses train/runs/adaptive. It writes latest.pt every 250 updates
and best.pt on a development improvement. The checkpoint includes optimizer,
sampler, pending task queue, adaptive weights and RNG. A writer lock excludes
overlapping training processes. Do not start another writer in this folder.
The prior train/runs/omni/STOP remains in place to keep that run quiescent.
The live process does not restart after reboot. It runs until stopped, even
on battery. Use a positive --pause on resume to reduce sustained load.

```powershell
Get-Content train/runs/adaptive/progress.jsonl -Tail 3
Get-Content train/runs/adaptive.err -Tail 5
# Request a clean stop, then wait for the stopped event and exit
New-Item -ItemType File -Path train/runs/adaptive/STOP
# To resume later
Remove-Item -LiteralPath train/runs/adaptive/STOP
& $py -m train.adaptive --resume
```

For an individual prompt, run on CPU while training continues. Output files
include a prompt continuation, an instruction answer, a generated image,
a four-frame GIF and a synthesized waveform. Speech supervision covers
digits and eight words only. Longer prompts do not establish open-vocabulary
speech synthesis. Use a new output folder for every sample you wish to keep.

```powershell
& $py -m scripts.adaptive_predict "Where is the ball?" --context "The ball is in a blue box." --out train/runs/answer
& $py -m scripts.adaptive_predict "red" --out train/runs/red
& $py -m scripts.adaptive_eval "$run/initial.pt"
& $py -m scripts.adaptive_samples "$run/initial.pt"
& $py -m unittest discover -s tests
```

## Evaluation boundaries

The held-out audiovisual examples are grouped by speaker. For an ablation,
the same classifier receives just sound, just visual states, all three streams,
or sound with the other word's frames from the same recording. Missing-stream
accuracy is descriptive because not all subsets are trained separately.
Each pair contains one command and one color, so a model can detect mismatch
using word class or duration rather than lip dynamics. The sync discriminator
has a separate binary score and paired preference score. Never interpret
them as evidence of arbitrary video understanding.

The new instruction score is teacher-forced cross entropy on 34,648 answer
and end tokens across 490 examples. It is not instruction accuracy. The
earlier corpus uses the same 45,696 held-out pieces as before. The scene
test retains the earlier four-box cap and IoU 0.50 definition. A lower
pixel error can reward bland outputs. For visual inspection, compare the
same four scenes, three actions and random seed 42 across checkpoints.

## First frozen comparison

[Results and raw predictions](adaptive_results.jsonl). The initial snapshot
contains inherited Omni step 68,543 with newly initialized extension modules.
We froze the best development checkpoint through update 1,500 under the name
selected.pt. The active job continues to update best.pt and latest.pt.
This records one selected comparison. The development score went from
1.000 to 1.055 at step 24, .887 at 250, .753 at 1,000 and .724 at 1,500.
At 1,750 it rose to .773. The trainer kept 1,500 as best and increased
the audiovisual weighted-draw probability from .103 to .248.

| Held-out task | Previous or initial | Adaptive step 1,500 |
|---|---:|---:|
| Located objects, old 3,709 labels | 410 | 449 |
| Box precision | 11.94% | 13.46% |
| Box recall | 11.05% | 12.11% |
| Top class present / 1,177 | 869 | 867 |
| Located objects, 495 new labels | 61 | 65 |
| Instruction loss per answer token | 5.587 | 4.824 |
| Historical prose loss per token | 4.278 | 4.244 |
| Spoken digit classification / 500 | 441 | 443 |
| Action recognition / 10 | 7 | 8 |
| Legacy exact caption retrieval / 519 | 31 | 39 |
| Legacy paired preference / 519 | 385 | 374 |
| Legacy image retrieval / 519 | 37 | 37 |
| Direct scene MSE | .2766 | .2737 |
| Direct video MAE | .0613 | .0678 |

The 26,055-update one-hour checkpoint had 341 detections and the 54,000
checkpoint had 382. The new detector still misses about 88% of objects.
The sample train is labeled airplane in both box overlays. The caption
decoder calls it a train, illustrating disagreement between the two heads.

The eight-way GRID head had no counterpart in the older architecture.
On 320 examples it moved from 15 correct at random initialization to
238 fused (74.4%), 250 sound only (78.1%), 77 visual (24.1%), 40 still
only (12.5%) and 228 with mismatched frames (71.3%). The paired synchrony
score rose from 173 to 236. Binary match accuracy was 418/640. Sound
dominates the current representation. Fusion has yet to beat sound alone.
For the first test recording of each word the generated transcript got
seven of eight, replacing bin with lay. This small preview is illustrative.

The new flow decoder's image MSE on a fixed 64-scene subset fell from
.7934 at initialization to .4782 with correct inputs and .4891 with
shifted prompts at 1,500. The original direct decoder uses a different
evaluation pool. Visual inspection shows diffuse colors and texture.
For video, flow MAE fell from .6578 to .2851. Wrong prompts gave .2850.
Flow movement magnitude was .2077 against .0287 for target frames, while
the direct path gave .0058. The extra movement looks like flicker. Neither
decoder reliably depicts the action. A text completion for the blue-box
question was factually wrong despite lower instruction loss. Speech WAVs
use the inherited magnitude predictor and Griffin-Lim reconstruction.
No claim about synthesis intelligibility follows from recognition scores.

The same seeds and scenes are used for both galleries. The direct and flow
image columns receive text derived from annotations only. The generated
video grid uses bend, run and wave. Local words.wav prompts are bin, lay,
place, set, blue, green, red, white. Regenerate the recorded comparison
on the original machine with these commands.

```powershell
& $py -m scripts.adaptive_eval "$run/selected.pt" --device cuda
& $py -m scripts.adaptive_samples "$run/selected.pt"
& $py -m scripts.adaptive_compare 1500
```

The complete suite passed 100 tests. Checks include decoder causality,
initial box preservation, single assignment, gradients, answer masks,
paired negatives and bounded scheduling. Exact restart of the new CUDA
optimizer and long-term generalization remain unverified.
