"""Prepare aligned commands and colors from Alghamdi et al. Lombard GRID (CC BY 4.0)."""
import io
import json
from pathlib import Path
import re
import tempfile
import zipfile

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


WORDS = ["bin", "lay", "place", "set", "blue", "green", "red", "white"]


def spans(phones):
    result = []
    start = None
    for item in phones:
        phone = item["phone"]
        if phone.startswith("SIL"):
            continue
        if phone.endswith(("_B", "_S")):
            start = item["offset"]
        if phone.endswith(("_E", "_S")) and start is not None:
            result.append((start, item["offset"] + item["duration"]))
            start = None
    return result


def extract(video_bytes, audio_bytes, times, tmp):
    rate, samples = wavfile.read(io.BytesIO(audio_bytes))
    if samples.ndim != 1 or rate != 16000 or not np.isfinite(samples).all():
        raise ValueError("Expected mono GRID waveform at 16kHz")
    samples = resample_poly(samples.astype(np.float32), 1, 2)
    tmp.write_bytes(video_bytes)
    reader = cv2.VideoCapture(str(tmp))
    try:
        fps = reader.get(cv2.CAP_PROP_FPS)
        if not reader.isOpened() or fps <= 0:
            return None
        required = [[round(t*fps) for t in np.linspace(a, b, 6)[1:-1]] for a, b in times]
        needed = set(required[0] + required[1])
        frames = {}
        for i in range(max(needed)+1):
            if not reader.grab():
                return None
            if i in needed:
                ok, frame = reader.retrieve()
                if not ok:
                    return None
                frames[i] = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    finally:
        reader.release()
    result = []
    for (a, b), indices in zip(times, required):
        x = samples[round(a*8000):round(b*8000)]
        if len(x) < 480 or len(x) > 6144 or len(set(indices)) < 2 or np.max(np.abs(x)) < 1e-5:
            return None
        x = x / np.max(np.abs(x))
        offset = (6144 - len(x)) // 2
        result.append((np.pad(x, (offset, 6144-len(x)-offset)), np.stack([frames[j] for j in indices])))
    return result


def prepare(root, per_speaker=32):
    waves, clips, labels, speakers, names = [], [], [], [], []
    with zipfile.ZipFile(root/"lombardgrid_alignment.zip") as align, \
         zipfile.ZipFile(root/"lombardgrid_audio.zip") as audio, \
         zipfile.ZipFile(root/"lombardgrid_front.zip") as video, tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(42)
        vids = {Path(n).stem:n for n in video.namelist() if n.lower().endswith(".mov")}
        sound = {Path(n).stem:n for n in audio.namelist() if n.lower().endswith(".wav")}
        for speaker in range(2, 56):
            choices = [n for n in align.namelist() if re.fullmatch(
                rf"s{speaker}_[lp]_[blps][bgrw][a-z]{{2}}[0-9][a-z]", Path(n).stem)]
            rng.shuffle(choices)
            used = 0
            for n in choices:
                key = Path(n).stem
                if key not in vids or key not in sound:
                    continue
                times = spans(json.loads(align.read(n))[key])
                if len(times) < 2:
                    continue
                result = extract(video.read(vids[key]), audio.read(sound[key]), times[:2], Path(tmp)/"word.mov")
                if result is None:
                    continue
                code = key.split("_")[-1]
                targets = ["blps".index(code[0]), 4+"bgrw".index(code[1])]
                for (wave, clip), target in zip(result, targets):
                    waves.append(wave)
                    clips.append(clip)
                    labels.append(target)
                    speakers.append(speaker)
                    names.append(key)
                used += 1
                if used == per_speaker:
                    break
            print(speaker, used, flush=True)
    if len(set(speakers)) < 40:
        raise ValueError("Insufficient aligned speakers")
    split = np.where(np.array(speakers) <= 6, 2, np.where(np.array(speakers) <= 11, 1, 0))
    print("train, dev, test", np.bincount(split), "words", np.bincount(labels))
    np.savez(root/"paired.npz", waves=np.stack(waves), clips=np.stack(clips),
             labels=labels, speakers=speakers, names=names, split=split)


if __name__ == "__main__":
    import sys
    prepare(Path(sys.argv[1]))
