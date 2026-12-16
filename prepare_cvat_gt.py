"""Hand-corrected CVAT "MOT 1.1" export -> evaluate.py layout, plus the matching window of each tracker output.

  python prepare_cvat_gt.py "data/task_..._mot 1.1.zip" --start 100 --tags ft_nll ft_iou
  python evaluate.py --data data/bangkok --tag ft_nll
"""
import argparse
import io
import shutil
import zipfile
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("zip")
ap.add_argument("--start", type=int, default=100, help="first frame of the labelled clip, 0-based in the full video")
ap.add_argument("--clip", default="data/cvat/bangkok_10s.mp4")
ap.add_argument("--full", default="bangkok_night_720p10", help="name of the full-video tracker outputs")
ap.add_argument("--tags", nargs="+", default=["ft_nll"])
ap.add_argument("--out", default="data/bangkok")
a = ap.parse_args()

out, name = Path(a.out), Path(a.clip).stem
out.mkdir(parents=True, exist_ok=True)
z = zipfile.ZipFile(a.zip)
labels = z.read("gt/labels.txt").decode().split()
gt = np.loadtxt(io.StringIO(z.read("gt/gt.txt").decode()), delimiter=",", ndmin=2)
n = int(gt[:, 0].max())
# CVAT class ids index its own labels.txt; store VisDrone ids (bicycle 3, motor 10) like prepare_visdrone.py
gt[:, 7] = [{"bicycle": 3, "motorcycle": 10}[labels[int(c) - 1]] for c in gt[:, 7]]
np.savetxt(out / f"{name}_gt.txt", np.c_[gt[:, :8], np.zeros((len(gt), 2))], fmt="%d,%d,%.1f,%.1f,%.1f,%.1f,%d,%d,%d,%d")
(out / f"{name}_ignore.txt").write_text("")
if Path(a.clip).exists():                          # only needed if the moving-ids cache in data/bangkok is absent
    shutil.copy(a.clip, out / f"{name}.mp4")
for tag in a.tags:
    p = np.loadtxt(f"outputs/{a.full}_{tag}.txt", delimiter=",", ndmin=2)
    p = p[(p[:, 0] > a.start) & (p[:, 0] <= a.start + n)]
    p[:, 0] -= a.start
    np.savetxt(f"outputs/{name}_{tag}.txt", p, fmt="%d,%d,%.1f,%.1f,%.1f,%.1f,%.3f,%d,%d,%d")
print(f"{out}/{name}_gt.txt: {len(gt)} boxes, {len(np.unique(gt[:, 1]))} tracks, {n} frames")
