"""Prepare bounded 128px scene shards. Keep train and validation partitions stable."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from data_pipeline.omni_fetch import coco

NAMES = ("person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign "
         "parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella "
         "handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard "
         "surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange "
         "broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop "
         "mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors "
         "teddy_bear hair_drier toothbrush").replace("_", "-").split()
SLOTS = 4


def objects(row):
    scale = np.array([row["width"], row["height"]] * 2)
    boxes = np.clip(np.array(row["objects"]["bbox"], dtype=np.float32).reshape(-1, 4) / scale, 0, 1)
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    classes = np.array(row["objects"]["category"])
    if len(classes) != len(boxes) or (classes < 0).any() or (classes >= len(NAMES)).any():
        raise ValueError("Invalid category list")
    order = np.argsort(-areas)[:SLOTS]
    result = np.zeros((SLOTS, 5), dtype=np.float32)
    for i, j in enumerate(order):
        a, b, c, d = boxes[j]
        if c <= a or d <= b:
            raise ValueError("Expected xyxy boxes")
        result[i] = classes[j] + 1, (a+c)/2, (b+d)/2, c-a, d-b
    return result


def describe(boxes):
    parts = []
    for k, x, y, w, h in boxes:
        if k:
            where = "left" if x < .38 else "right" if x > .62 else "middle"
            height = "upper" if y < .38 else "lower" if y > .62 else "central"
            size = "large" if w*h > .25 else "small" if w*h < .05 else "medium"
            parts.append(f"{size} {NAMES[int(k)-1]} in the {height} {where}")
    if len(parts) >= 2:
        dx, dy = boxes[0, 1:3] - boxes[1, 1:3]
        relation = ("left of" if dx < 0 else "right of") if abs(dx) > abs(dy) else ("above" if dy < 0 else "below")
        parts.append(f"The first center is {relation} the second")
    return ". ".join(parts) + "."


def prepare(root, index):
    out = root / f"scenes-{index:02d}.npz"
    if out.exists():
        return
    source = coco(root, index)
    rows, labels, ids = [], [], []
    for batch in pq.ParquetFile(source).iter_batches(32):
        for row in batch.to_pylist():
            box = objects(row)
            if box[0, 0] == 0:
                continue
            with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
                if image.size != (row["width"], row["height"]):
                    raise ValueError("Image/annotation dimensions disagree")
                rows.append(np.array(image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)))
            labels.append(box)
            ids.append(row["image_id"])
    if not rows or len(ids) != len(set(ids)):
        raise ValueError("Empty or duplicate scenes")
    temp = out.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f, rgb=np.stack(rows), boxes=np.stack(labels), ids=np.array(ids, dtype=np.int64))
    temp.replace(out)
    print(json.dumps(dict(index=index, scenes=len(rows), objects=int((np.stack(labels)[:, :, 0]>0).sum()))),
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--count", type=int, default=8)
    a = p.parse_args()
    for i in range(a.count):
        prepare(a.root, i)
