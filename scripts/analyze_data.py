"""Measure the data the tracker has to survive (VisDrone GT, resampled to 720p @ 10 FPS).

Outputs outputs/data_analysis.png and prints the numbers quoted in the README:
  - size distribution of two-wheelers (how small is "small")
  - frame-to-frame displacement in units of the object's own size (why IoU association fails)
  - IoU between the same object's boxes in consecutive frames
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from the repo root: python scripts/analyze_data.py
from tracker import box_iou  # noqa: E402

sizes, rel_disp, ious = [], [], []
for f in sorted(Path("data/visdrone").glob("*_gt.txt")):
    gt = np.loadtxt(f, delimiter=",", ndmin=2)
    sizes += list(np.maximum(gt[:, 4], gt[:, 5]))
    for gid in np.unique(gt[:, 1]):
        g = gt[gt[:, 1] == gid]
        g = g[np.argsort(g[:, 0])]
        ok = np.diff(g[:, 0]) == 1
        c = g[:, 2:4] + g[:, 4:6] / 2
        d = np.linalg.norm(np.diff(c, axis=0), axis=1)[ok]
        s = np.maximum(g[1:, 4], g[1:, 5])[ok]
        rel_disp += list(d / s)
        b = np.c_[g[:, 2:4], g[:, 2:4] + g[:, 4:6]]
        ious += [box_iou(b[k], b[k + 1])[0, 0] for k in np.flatnonzero(ok)]
sizes, rel_disp, ious = map(np.array, (sizes, rel_disp, ious))

print(f"two-wheeler boxes: {len(sizes)}; max side median {np.median(sizes):.0f}px; "
      f"{np.mean(sizes < 40):.0%} < 40px; {np.mean(sizes < 20):.0%} < 20px")
print(f"displacement / size per 10 FPS frame: median {np.median(rel_disp):.2f}, p90 {np.percentile(rel_disp, 90):.2f}, "
      f"p99 {np.percentile(rel_disp, 99):.2f}")
print(f"consecutive-frame IoU: median {np.median(ious):.2f}; {np.mean(ious < 0.3):.0%} below 0.3; "
      f"{np.mean(ious == 0):.0%} exactly 0")

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].hist(sizes, bins=60, range=(0, 120)); ax[0].axvline(40, c="r", ls="--")
ax[0].set(title="two-wheeler size at 720p", xlabel="max(w, h) px")
ax[1].hist(rel_disp, bins=60, range=(0, 3)); ax[1].axvline(1, c="r", ls="--")
ax[1].set(title="motion per frame at 10 FPS", xlabel="displacement / object size")
ax[2].hist(ious, bins=50, range=(0, 1)); ax[2].axvline(0.3, c="r", ls="--")
ax[2].set(title="IoU of the same object, consecutive frames", xlabel="IoU")
fig.tight_layout()
Path("outputs").mkdir(exist_ok=True)
fig.savefig("outputs/data_analysis.png", dpi=110)
