"""Pre-label street frames for detector fine-tuning: sample frames evenly from clips, box the two-wheelers with
the current detectors, and write a CVAT task (images + "YOLO 1.1" pre-labels) to correct by hand.

  python scripts/make_street_prelabels.py data/regions/vietnam/saigon.webm:80 data/regions/sweden/norrkoping_roundabout.webm:50
  -> data/street_labels/images.zip (upload as the CVAT task), data/street_labels/prelabels_yolo.zip (Upload annotations,
     format "YOLO 1.1"). After correcting, export as "YOLO 1.1" and pass that zip to train_detector.py --street-labels.
"""
import argparse
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detector import Detector  # noqa: E402

NAMES = ["bicycle", "motorbike"]
BICYCLE_IDS = {2, 1}   # VisDrone "bicycle", COCO "bicycle"; the two models' bike ids do not overlap (motor: 9, 3)

ap = argparse.ArgumentParser()
ap.add_argument("clips", nargs="+", help="video:number_of_frames")
ap.add_argument("--out", default="data/street_labels")
ap.add_argument("--conf", type=float, default=0.25, help="pre-label threshold: lower = more boxes to delete by hand")
a = ap.parse_args()

det = Detector("weights/yolo11s_visdrone.pt,yolo11s.pt", mode="full1280", max_inside=0.6, conf=a.conf, device="cpu")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out / "images.zip", "w") as zi, zipfile.ZipFile(out / "prelabels_yolo.zip", "w") as zl:
    names = []
    for spec in a.clips:
        path, n = spec.rsplit(":", 1)
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for k in np.linspace(0, total - 1, int(n) + 2)[1:-1].astype(int):   # skip the very first and last frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)   # as run.py
            name = f"{Path(path).stem}_{k:05d}"
            zi.writestr(f"{name}.jpg", cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
            b = det(frame)
            b = b[b[:, 5] >= 0]                      # drop the vehicles (cls -1) street mode appends
            rows = [f"{0 if int(c) in BICYCLE_IDS else 1} {(x1 + x2) / 2560:.6f} {(y1 + y2) / 1440:.6f} "
                    f"{(x2 - x1) / 1280:.6f} {(y2 - y1) / 720:.6f}" for x1, y1, x2, y2, _, c in b]
            zl.writestr(f"obj_train_data/{name}.txt", "\n".join(rows))
            names.append(name)
        print(f"{path}: {sum(1 for x in names if x.startswith(Path(path).stem))} frames")
    zl.writestr("obj.names", "\n".join(NAMES) + "\n")
    zl.writestr("obj.data", f"classes = {len(NAMES)}\nnames = data/obj.names\ntrain = data/train.txt\n")
    zl.writestr("train.txt", "".join(f"data/obj_train_data/{x}.jpg\n" for x in names))
print(f"{len(names)} frames -> {out}/images.zip, {out}/prelabels_yolo.zip")
