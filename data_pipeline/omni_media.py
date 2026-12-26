"""Native media and training-only subword corpus preparation."""
import argparse
import io
import json
from pathlib import Path
import wave
import zipfile

import cv2
import numpy as np
import sentencepiece as spm

from data_pipeline.expand import BOOKS, fetch, paragraphs

ACTIONS = "bend jack jump pjump run side skip walk wave1 wave2".split()
WORDS = ["bend down", "jumping jacks", "jump forward", "jump in place", "run", "sideways",
         "skip", "walk", "wave one hand", "wave both hands"]
DIGITS = "zero one two three four five six seven eight nine".split()


def audio(root):
    waves, digits, held = [], [], []
    with zipfile.ZipFile(root / "speech.zip") as source:
        for name in sorted(source.namelist()):
            if not name.endswith(".wav"):
                continue
            label, speaker, _ = Path(name).stem.split("_")
            with wave.open(io.BytesIO(source.read(name))) as f:
                if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (8000, 1, 2):
                    raise ValueError("Expected mono 8kHz PCM16")
                x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32)
            # Preserve pitch. Pad short utterances and crop longer ones.
            x = x[:6144] / max(np.abs(x).max(), 1)
            waves.append(np.pad(x, (0, 6144-len(x))))
            digits.append(int(label))
            held.append(speaker == "yweweler")
    np.savez(root / "speech.npz", waves=np.stack(waves), labels=digits, held=held)
    print("Speech", len(waves), sum(held), flush=True)


def video(root):
    clips, labels, held = [], [], []
    for line in (root / "video.jsonl").read_text().splitlines():
        row = json.loads(line)
        name = row["file_name"]
        if Path(name).name != name:
            raise ValueError("Invalid clip path")
        reader = cv2.VideoCapture(str(root / name))
        frames = []
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            frames.append(cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        reader.release()
        if len(frames) < 8:
            raise ValueError(name)
        clips.append(np.stack(frames)[np.linspace(0, len(frames)-1, 32, dtype=int)])
        labels.append(ACTIONS.index(row["action"]))
        held.append(row["subject"] == "daria")
    np.savez(root / "actions.npz", clips=np.stack(clips), labels=labels, held=held)
    print("Video", len(clips), sum(held), flush=True)


def language(root):
    # Reserve Wells in full. Skip every paragraph previously reserved from that work.
    train, val = [], []
    for number in [*BOOKS, 11, 84, 1260, 2701, 98, 120, 174, 161, 1400, 2600]:
        url = f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt"
        path = fetch(root.parent / "sources" / f"{number}.txt", url)
        content = paragraphs(path.read_text(encoding="utf-8-sig"))
        (val if number == 35 else train).extend(content)
    val = list(dict.fromkeys(val))
    forbidden = set(val)
    train = list(dict.fromkeys(line for line in train if line not in forbidden))
    prefix = root / "pieces"
    spm.SentencePieceTrainer.train(sentence_iterator=iter(train), model_prefix=str(prefix),
        vocab_size=4096, model_type="bpe", byte_fallback=True, character_coverage=.9995,
        pad_id=3, unk_id=0, bos_id=1, eos_id=2, num_threads=2, minloglevel=2,
        shuffle_input_sentence=False)
    sp = spm.SentencePieceProcessor(model_file=str(prefix)+".model")
    def encode(rows):
        pieces = sp.encode(rows, add_bos=True, add_eos=True, num_threads=2)
        return np.array([x for line in pieces for x in line], dtype=np.int32)
    a, b = encode(train), encode(val)
    np.savez(root / "language.npz", train=a, val=b)
    print("Subwords", len(train), len(val), len(a), len(b), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("modes", nargs="+", choices=["speech", "video", "language"])
    args = p.parse_args()
    for mode in args.modes:
        {"speech": audio, "video": video, "language": language}[mode](args.root)
