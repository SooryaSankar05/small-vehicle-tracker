"""Tracker output -> CVAT "MOT 1.1" pre-annotation zip for one 100-frame window, so labelling is correction only.

  python scripts/make_cvat_prelabels.py outputs/bangkok_night_720p10_<tag>.txt --start 100
Pre-labels can bias the ground truth toward the tracker, so the corrector must also add every missed bike.
"""
import argparse
import zipfile

import numpy as np

LABELS = ["bicycle", "motorcycle"]                      # must match the CVAT project, in this order
TO_LABEL = {1: 1, 3: 2, 2: 1, 9: 2}                     # COCO (1 bicycle, 3 motorcycle) and VisDrone (2, 9) ids

ap = argparse.ArgumentParser()
ap.add_argument("mot_txt")
ap.add_argument("--start", type=int, default=100, help="first frame of the clip, 0-based in the full video")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--out", default="data/cvat/bangkok_10s_prelabels_mot.zip")
a = ap.parse_args()

t = np.loadtxt(a.mot_txt, delimiter=",", ndmin=2)
t = t[(t[:, 0] > a.start) & (t[:, 0] <= a.start + a.n)]   # tracker frames are 1-based
lines = [f"{int(f - a.start)},{int(i)},{x:.1f},{y:.1f},{w:.1f},{h:.1f},1,{TO_LABEL[int(c)]},1.0"
         for f, i, x, y, w, h, _, c, *_ in t]
with zipfile.ZipFile(a.out, "w") as z:
    z.writestr("gt/gt.txt", "\n".join(lines) + "\n")
    z.writestr("gt/labels.txt", "\n".join(LABELS) + "\n")
print(f"{a.out}: {len(lines)} boxes, {len(np.unique(t[:, 1]))} tracks")
