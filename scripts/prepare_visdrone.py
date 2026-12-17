"""VisDrone2019-MOT val -> 1280x720 @ 10 FPS videos + MOT-format ground truth for two-wheelers.

VisDrone is ~30 FPS, so every 3rd frame is kept. GT keeps bicycle (3) and motor (10); ignored regions (0)
are written separately so the evaluator can discard detections inside them.

  python scripts/prepare_visdrone.py --root data/VisDrone2019-MOT-val --out data/visdrone
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

TWO_WHEELERS, IGNORED = (3, 10), 0
SIZE, STRIDE, SRC_FPS = (1280, 720), 3, 30


def convert(seq_dir: Path, ann: Path, out: Path):
    imgs = sorted(seq_dir.glob("*.jpg"))
    h, w = cv2.imread(str(imgs[0])).shape[:2]
    sx, sy = SIZE[0] / w, SIZE[1] / h
    vw = cv2.VideoWriter(str(out / f"{seq_dir.name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), SRC_FPS / STRIDE, SIZE)
    for p in imgs[::STRIDE]:
        vw.write(cv2.resize(cv2.imread(str(p)), SIZE, interpolation=cv2.INTER_AREA))
    vw.release()

    a = np.loadtxt(ann, delimiter=",", dtype=float, usecols=range(10)).reshape(-1, 10)
    a = a[(a[:, 0] - 1) % STRIDE == 0]
    a[:, 0] = (a[:, 0] - 1) // STRIDE + 1
    a[:, [2, 4]] *= sx
    a[:, [3, 5]] *= sy
    gt, ign = a[np.isin(a[:, 7], TWO_WHEELERS)], a[a[:, 7] == IGNORED]
    fmt = "%d,%d,%.1f,%.1f,%.1f,%.1f,%d,%d,%d,%d"
    np.savetxt(out / f"{seq_dir.name}_gt.txt", gt, fmt=fmt)
    np.savetxt(out / f"{seq_dir.name}_ignore.txt", ign, fmt=fmt)
    n_frames = len(imgs[::STRIDE])
    small = np.mean(np.maximum(gt[:, 4], gt[:, 5]) < 40) if len(gt) else 0
    print(f"{seq_dir.name}: {n_frames} frames ({n_frames / 10:.1f}s), {len(np.unique(gt[:, 1]))} two-wheeler ids, "
          f"{len(gt) / max(n_frames, 1):.1f}/frame, {small:.0%} under 40px")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/VisDrone2019-MOT-val")
    ap.add_argument("--out", default="data/visdrone")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for seq in sorted((Path(args.root) / "sequences").iterdir()):
        ann = Path(args.root) / "annotations" / f"{seq.name}.txt"
        a = np.loadtxt(ann, delimiter=",", dtype=int, usecols=[7])
        if np.isin(a, TWO_WHEELERS).any():
            convert(seq, ann, out)


if __name__ == "__main__":
    main()
