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
