# Does the image change the answer?

[Per-domain scores and raw model text](grounding_results.jsonl) · [Original dataset and split](mixed.md)

## Experiment

The live mixed-data model at update 2,511 was saved before changing training.
A control continued the original objective for 89 more updates. The main
writer loaded the same weights, optimizer, sampler, memory and RNG states,
then enabled grounding. Both saw the same 4,125 training records and the
same 519 held-out records. They sampled different batches because the
grounded sampler builds groups of competing examples. Equal update counts
do not equal compute. The grounded trainer peaked near 1,392 MiB of PyTorch
allocation versus 817 MiB for the control. This is a single comparison with
multiple changes. No significance or separate component benefit is established.

## What changed

1. [Image records](../data_pipeline/grounding.py) retain the subject, original
   source link, context, measurable appearance and supporting measurements
   for every retained image. The loader regenerates them in memory for new
   shards. Training uses only its split. The exported JSONL separates all
   4,644 records by split. Longer original fields remain available even when
   the training view is clipped to 224 UTF-8 bytes. Ordinary caption targets
   remain unchanged at up to 94 bytes.
2. For museum art the context is catalogue prose. For books it is the
   corresponding passage. Patent text can include OCR errors and the nearby
   astronomy paragraph may discuss a different figure. Photo tags describe
   indexed subjects. They cannot establish object relations or actions.
   Measured details use the processed 64-pixel inputs after trimming flat
   gray borders. Color balance uses mean channels. Contrast uses brightness
   deviation. Regional differences above 15 on a 255 scale indicate the
   brighter half. These heuristics can miss small objects and mistake gray
   content for padding. The thresholds are author choices. No external
   caption generator or hand-verified semantic annotation was used.
3. [Training](../train/studio.py) samples two groups of four in a typical
   microbatch, so the model cannot win by only recognizing the domain.
   [Grounded losses](../model_core/grounding.py) mask duplicate captions,
   contrast correct pairs in both directions and select a high-scoring wrong
   image from the same domain. The decoder sees identical target tokens with
   both images. It incurs a penalty when the wrong image costs less than
   0.12 nats per token more than the right one. A separate decoder prefix
   requests a long description. The model also aligns long text to image
   features. The added weights are .35 for caption contrast, .20 for long
   contrast, .80 for ranking and .50 for description prediction. The previous
   language, image, flow and reconstruction objectives remain active.
4. [Search](../scripts/studio_search.py) exposes retrieved training references
   with labels and links. It subtracts average image and caption affinity,
   which can downweight generic matches. It does not feed retrieved labels
   into the generator. The laptop query returned unrelated street and nature
   references, a concrete failure of the search tool.

## Comparison

Every retrieval query competes only against its domain. Pool sizes are
155 art, 182 photos, 160 book pages, 16 patent pages and six astronomy
examples. Counts below are out of 519. An identical short caption counts
as a match. Detailed retrieval uses exact row identity and can exploit
supplied pixel attributes. It is not a pure semantic test. A pairing win
means a caption costs less with the correct image than with another image
halfway around the same pool. Caption cost averages per-example token losses.
No held-out identity was present in checkpoint memory.

| Step and objective | Image to caption | Caption to image | Image to detailed record | Pair wins | Caption cost |
|---|---:|---:|---:|---:|---:|
| 2,400 original | 32 | 35 | 19 | 391 | 1.187 |
| 2,511 shared start | 29 | 19 | 22 | 371 | 1.165 |
| 2,600 original | 22 | 17 | 16 | 359 | 1.175 |
| 2,600 grounded | 22 | 16 | 20 | 372 | 1.192 |
| 2,700 grounded | 18 | 16 | 17 | 374 | 1.211 |
| 2,850 grounded | 19 | 16 | 18 | 385 | 1.214 |
| 3,450 grounded | 25 | 30 | 29 | 383 | 1.276 |

At 3,450 the correct image beat the mismatched one in 140/155 museum
examples, 147/182 photos, 84/160 book pages, 7/16 patent scans and 5/6
astronomy figures. Book and patent results are close to chance. Exact
retrieval from 182 photo captions succeeded five times. The longer run
improved detailed matching over step 2,511, while ordinary caption cost
rose and short matching fell. Only update 2,600 has a matched control.
Centering at 3,450 reduced the two retrieval counts to 24 and 22.

At 2,600 the change gained 13 pair wins and four detailed matches, tied
short caption retrieval and lost one reverse match. The mean gap between
wrong and right caption costs shrank from .128 to .115. Positive counts
and gap size need not move together. Step 2,400 won several comparisons.
This does not demonstrate a reliable overall gain.

The optional audit uses seeded groups of six to eight candidates. At 2,700
the embedding selected 161 correct captions and the decoder selected 181
after correcting for average caption likelihood. These are much smaller
pools than the main table. Centering full-pool similarities raised the
2,700 counts from 18 to 23 and 16 to 22 in the reverse direction. It still
selected one photo caption 22 times versus 17 before centering. This
exploratory adjustment was chosen after seeing validation results.

## Outputs and operation

The gallery shows the first held-out image in each domain without cherry
picking. Step 2,700 mislabeled a star chart as a patent and a laptop as a
plant. It attributed a page of The Time Machine to Sherlock Holmes. The
text-to-image comparison uses the same prompts and initial noise as the
previous experiment. No generated images show reliable object structure.

Local paths are under train/runs. The original pre-ground.pt, ground-2600.pt
and ground-later.pt snapshots are frozen. The control is in ground-control.
ground-preview.pt and ground-review.pt contain steps 2,850 and 3,450.
The active writer keeps updating studio/latest.pt every 50 steps. Its
stderr is studio/grounded-errors.log. Resume automatically restores the
grounding flag from a grounded checkpoint. Use the [stop and restart
instructions](rtx3050.md) with --every 50. To migrate an original checkpoint
explicitly add --grounded. Do not run two writers on the same folder.

```powershell
$py = ".\lrm-matrix\Scripts\python.exe"
$run = "train/runs/studio"
$inbox = "train/runs/art-inbox"
& $py -m data_pipeline.grounding "$run/latest.pt" $inbox "$run/descriptions.jsonl"
& $py -m scripts.grounding_audit $inbox train/runs/audit "$run/pre-ground.pt" train/runs/ground-control/latest.pt "$run/ground-2600.pt" "$run/ground-later.pt" --device cuda
& $py -m scripts.studio_gallery "$run/pre-ground.pt" train/runs/gallery
& $py -m scripts.studio_gallery "$run/latest.pt" train/runs/gallery --baseline 2511
& $py -m scripts.grounding_samples "$run/ground-later.pt" train/runs/gallery
& $py -m scripts.grounding_samples "$run/ground-review.pt" train/runs/gallery
& $py -m scripts.studio_gallery "$run/ground-review.pt" train/runs/gallery --baseline 2511
& $py -m scripts.studio_generate "$run/latest.pt" --image train/runs/gallery/step-2700/photos/input.png --describe --out train/runs/example
& $py -m scripts.studio_search "$run/latest.pt" $inbox train/runs/references --domain photos --text "Photo: laptop, keyboard, computer, desk"
& $py -m unittest discover -s tests
```

88 tests passed, including duplicate exclusions, gradient flow, regional
brightness, UTF-8 limits, centered scores and restart tests. Local data,
images, raw metadata and weights are excluded from Git.

At 3,450 the decoder began copying the structure of the detailed records,
including contrast and regional brightness phrases. It still called a star
chart a patent, omitted the laptop, attributed The Time Machine to Stevenson,
and invented numeric measurements. Use the evidence field of the exported
records for actual computed measurements. Generated numbers are unverified.
