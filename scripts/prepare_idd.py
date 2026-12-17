"""IDD Detection (India Driving Dataset, street-level Pascal-VOC boxes) -> YOLO format in VisDrone's 10 classes,
so a model fine-tuned on VisDrone + IDD keeps the same class ids (2 bicycle, 9 motor) as the rest of the pipeline.

  python scripts/prepare_idd.py --root datasets/idd/IDD_Detection --out datasets/idd_yolo
Only images that contain a two-wheeler are kept; images are downscaled to max side 1280 (training runs at 1024).
IDD licence: non-commercial research use; cite Varma et al., "IDD: A Dataset for Exploring Problems of Autonomous
Navigation in Unconstrained Environments", WACV 2019.
"""
import argparse
import random
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

# IDD class -> VisDrone id (0 pedestrian, 1 people, 2 bicycle, 3 car, 4 van, 5 truck, 6 tricycle, 7 awning-tricycle,
# 8 bus, 9 motor). Unmapped IDD classes (signs, lights, animals, "vehicle fallback", trailers) are dropped.
TO_VISDRONE = {"person": 0, "rider": 1, "bicycle": 2, "car": 3, "truck": 5, "autorickshaw": 7, "bus": 8, "motorcycle": 9}
TWO_WHEELERS = {2, 9}


def parse(xml_path):
    root = ET.parse(xml_path).getroot()
    w, h = int(root.find("size/width").text), int(root.find("size/height").text)
    boxes = []
    for o in root.iter("object"):
        c = TO_VISDRONE.get(o.find("name").text.strip())
        b = o.find("bndbox")
        if c is None or b is None:
            continue
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            boxes.append((c, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
    return boxes


def convert(item, root, out, split, max_side):
    stem, boxes = item
    img = cv2.imread(str(root / "JPEGImages" / f"{stem}.jpg"))
    if img is None:
        return 0
    s = max_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    name = stem.replace("/", "__")
    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / "labels" / split / f"{name}.txt").write_text(
        "".join(f"{c} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n" for c, x, y, bw, bh in boxes))
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/idd/IDD_Detection")
    ap.add_argument("--out", default="datasets/idd_yolo")
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--max-side", type=int, default=1280)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    random.seed(0)
    for split, n in (("train", a.n_train), ("val", a.n_val)):
        stems = [l.strip() for l in (root / f"{split}.txt").read_text().splitlines() if l.strip()]
        items = []
        for st in stems:
            x = root / "Annotations" / f"{st}.xml"
            if x.exists():
                boxes = parse(x)
                if any(c in TWO_WHEELERS for c, *_ in boxes):
                    items.append((st, boxes))
        random.shuffle(items)
        items = items[:n]
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(8) as ex:
            done = sum(ex.map(lambda it: convert(it, root, out, split, a.max_side), items))
        tw = sum(sum(c in TWO_WHEELERS for c, *_ in b) for _, b in items)
        print(f"{split}: {len(stems)} listed, {done} images with two-wheelers written ({tw} two-wheeler boxes)")


if __name__ == "__main__":
    main()
