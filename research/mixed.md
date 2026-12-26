# Beyond museum art

## Training timeline

The RTX 3050 run started this review at step 700. At step 800 the two
decoders produced mostly low-contrast texture. The weather prompt repeated
word fragments. Only 910 of 1,536 raw art prose fields were distinct.
Different pages can have nearly identical metadata, making low losses
on the most recent museum records an unreliable measure of generalization.

A clean stop at 1,093 saved a local baseline in train/runs/studio/art-1093.pt.
The existing optimizer, weights, persistent memory and random state resumed
from that update. The new loader kept image identities from the checkpoint.
The language sampling rule changed, so the mixed run diverges from a
hypothetical uninterrupted museum-only run. GPU settings remain BF16, batch
eight accumulated twice, one second minimum per update. The current writer
saves and polls every 50 steps. See [stop and resume](rtx3050.md) and use
--every 50. Current stderr is train/runs/studio/mixed-errors.log.
There is no automatic restart after a reboot.

## Data provenance and coverage

* [CC0 stock photographs](https://huggingface.co/datasets/KoalaAI/StockImages-CC0)
  from the first parquet file. Verified its SHA-256 before decoding. Of 2,000
  rows, 1,944 passed tag filtering and one exact processed image was removed.
  Captions are stock tags, unsuitable as language continuation targets.
* [Astronomy for Amateurs](https://www.gutenberg.org/files/25267/25267-h/25267-h.htm)
  by Camille Flammarion provided 84 historical illustrations, including
  orbit diagrams, star maps and other drawings. Figure alt text supplies the
  caption. The next paragraph gives nearby context and can be loosely related.
  These historical descriptions are not a modern scientific reference.
* The [historical patent sample](https://patents.google.com/patent/US100000A/en)
  covers US100000A through US100063A. The collector obtained 63 records
  and skipped 100054. First and last pages give 122 scans including diagrams
  and specifications. Page type follows position and may be wrong. OCR is noisy.
  All pages of each patent stay together. Every eighth patent number is held out.
* The Gutenberg prose sample contains 160 paragraphs each from
  [Stevenson's essays](https://www.gutenberg.org/ebooks/10761),
  [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342),
  [Sherlock Holmes](https://www.gutenberg.org/ebooks/1661),
  [Huckleberry Finn](https://www.gutenberg.org/ebooks/76),
  [Ulysses](https://www.gutenberg.org/ebooks/4300) and
  [The Time Machine](https://www.gutenberg.org/ebooks/35). The last book is
  reserved for validation. The other five supply 800 language examples.
  Book images are newly rendered pages, distinct from original patent scans.
  The literary sample is historical English. It covers neither current
  conversation nor broad factual knowledge.

Sources are tagged CC0 or PD-US in the local corpus. Training uses 64×64
images, limiting fine text and line recognition. The text branch receives
up to 94 bytes on each side of a random cut. Each distinct training passage
has equal sampling probability, independent of the visual example. Exact
image checks cannot exclude similar images or repeated prose across splits.
The importer uses the existing local Python 3.13 environment with PyArrow,
Beautiful Soup and PyMuPDF. A mixed-license scientific chart archive was
inspected but excluded. No weights or source media are committed.

## Reproduction

Run from the project root. For a fresh import use empty output directories.
The importer skips cached sources. Keep immutable shards beside the original
art files. The gallery uses greedy text generation and the same Gaussian
noise seed 42 for each flow prediction. Display uses nearest-neighbor
enlargement without enhancement.

```powershell
python -m pip install -r requirements-data.txt
python -m data_pipeline.patent_pages train/runs/sources/patents
python -m data_pipeline.expand train/runs/sources train/runs/art-inbox books photos science patents
$py = ".\lrm-matrix\Scripts\python.exe"
& $py -m scripts.studio_gallery train/runs/studio/art-1093.pt train/runs/gallery
& $py -m scripts.studio_gallery train/runs/studio/latest.pt train/runs/gallery --baseline 1093
& $py -m unittest discover -s tests
Get-Content train/runs/studio/metrics.jsonl -Tail 3
```

The saved baseline is specific to this machine. A fresh clone can omit
the baseline option and generate directly from its own checkpoint. To
replicate the schedule, preserve an art-only checkpoint first, add books,
photos and science at 1,093 and publish patent shards after the initial
mixed training period. Sources may change upstream.

## Observations through update 1,700

[Logged measurements and exact generated text](mixed_results.jsonl).
The live process added two patent shards after update 1,650. Checkpoint
1,700 contains 74 shards, 4,125 training records and 519 validation records.
The original museum anchor remains unchanged. The per-domain comparison
uses the first 16 held-out examples in each domain or all six science examples.
Loss is cross entropy per non-padding byte token including end markers.
Lower is better. The shifted control rotates the visual inputs by one.

| Domain | Train | Held out | Caption 1,093 | Caption 1,700 | Shifted 1,700 |
|---|---:|---:|---:|---:|---:|
| Museum | 1,380 | 155 | 1.545 | 1.539 | 1.564 |
| Stock photos | 1,761 | 182 | 3.442 | .894 | .909 |
| Astronomy | 78 | 6 | 3.075 | 2.103 | 2.153 |
| Rendered books | 800 | 160 | 3.541 | 1.880 | 1.879 |
| Patent scans | 106 | 16 | unavailable | 1.009 | 1.010 |

Held-out book prose loss fell from 2.109 to 1.790. The museum anchor's
direct image MSE rose from .0976 to .1110. Gains in predicting caption
format are much larger than the difference made by the correct image.
The patent and book controls are essentially tied. There is no evidence
of useful OCR here. On the five fixed prompts, the step 1,700 text decoder
started every response with the same three words. Direct output remains
mostly smooth texture. Flow outputs change color but lack recognizable objects.
Fixed noise can add common spatial structure across prompts. The samples
are illustrative, without prompt selection or enhancement.

All 84 tests passed, including source restrictions, grouping of related
patent pages, whole-book holdout and language deduplication. The broader
corpus still lacks modern conversational text and diverse scientific subjects.
The old aggregate recent-window prose metric can include photo tags.
Use domain metrics where the photo prose score is suppressed.
