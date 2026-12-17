"""Tracking metrics written from scratch: MOTA, IDF1, ID switches, precision/recall, plus stationary-vehicle leaks.

Only *moving* vehicles count. A GT track is moving if, in camera-compensated coordinates, its net displacement over
the tracker's window ever exceeds the tracker's threshold (same window and threshold, applied to GT). Unlike the
tracker, GT does not also need sustained motion in both halves of the window. Stationary GT is "don't care":
predictions on it are neither TP nor FP, but we count how many stationary GT vehicles received a track (should be 0).
VisDrone "ignored regions" are don't-care as well.

  python evaluate.py --tag mahalanobis           # all VisDrone sequences in data/visdrone
"""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from cmc import CameraMotion
from tracker import Params, box_iou


def load(path):
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    return a if a.size else np.zeros((0, 10))


def xywh_to_xyxy(a):
    return np.c_[a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]]


def camera_to_ref(video, gt):
    """Per-frame 3x3 transforms (frame t coords -> frame 1 coords), estimated with GT boxes masked out."""
    cap, cmc, to_ref, out, f = cv2.VideoCapture(str(video)), CameraMotion(), np.eye(3), {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            return out
        f += 1
        g = gt[gt[:, 0] == f]
        to_ref = to_ref @ np.linalg.inv(cmc(frame, xywh_to_xyxy(g[:, 2:6]) if len(g) else None))
        out[f] = to_ref


def moving_gt_ids(gt, to_ref, p=Params()):
    moving = set()
    for gid in np.unique(gt[:, 1]):
        g = gt[gt[:, 1] == gid]
        g = g[np.argsort(g[:, 0])]
        c = np.c_[g[:, 2] + g[:, 4] / 2, g[:, 3] + g[:, 5] / 2, np.ones(len(g))]
        ref = np.array([to_ref[int(f)] @ v for f, v in zip(g[:, 0], c)])[:, :2]
        size = np.maximum(g[:, 4], g[:, 5])
        for k in range(len(g)):
            j = max(0, k - p.move_window)
            if np.linalg.norm(ref[k] - ref[j]) > max(p.move_frac * size[k], p.move_min_px):
                moving.add(int(gid))
                break
    return moving


def evaluate(gt, pred, ignore, moving, thr):
    stats = defaultdict(int)
    last_match = {}                        # gt id -> pred id (for ID switches)
    pair_frames = defaultdict(int)         # (gt id, pred id) -> frames with IoU >= thr  (for IDF1)
    stationary_hit = defaultdict(int)
    n_gt_dets = n_pred_dets = 0
    for f in np.unique(np.r_[gt[:, 0], pred[:, 0]]).astype(int):
        g, pr, ig = gt[gt[:, 0] == f], pred[pred[:, 0] == f], ignore[ignore[:, 0] == f]
        pb = xywh_to_xyxy(pr[:, 2:6])
        if len(ig) and len(pr):            # drop predictions centred in ignored regions
            c = np.c_[(pb[:, 0] + pb[:, 2]) / 2, (pb[:, 1] + pb[:, 3]) / 2]
            ib = xywh_to_xyxy(ig[:, 2:6])
            inside = ((c[:, None, 0] >= ib[None, :, 0]) & (c[:, None, 0] <= ib[None, :, 2]) &
                      (c[:, None, 1] >= ib[None, :, 1]) & (c[:, None, 1] <= ib[None, :, 3])).any(1)
            pr, pb = pr[~inside], pb[~inside]
        gb = xywh_to_xyxy(g[:, 2:6])
        iou = box_iou(gb, pb) if len(g) and len(pr) else np.zeros((len(g), len(pr)))
        r, c = linear_sum_assignment(-iou) if iou.size else ([], [])
        matched_pred, matched_gt, on_stationary = set(), set(), set()
        for i, j in zip(r, c):
            if iou[i, j] < thr:
                continue
            gid, pid = int(g[i, 1]), int(pr[j, 1])
            matched_pred.add(j)
            if gid not in moving:          # prediction on a parked vehicle: don't-care, but record the leak
                stationary_hit[gid] += 1
                on_stationary.add(j)
                continue
            matched_gt.add(i)
            stats["tp"] += 1
            if gid in last_match and last_match[gid] != pid:
                stats["idsw"] += 1
            last_match[gid] = pid
        is_moving = np.array([int(x) in moving for x in g[:, 1]], bool)
        stats["fn"] += int(sum(1 for i in range(len(g)) if is_moving[i] and i not in matched_gt))
        stats["fp"] += len(pr) - len(matched_pred)
        n_gt_dets += int(is_moving.sum())
        # IDF1 co-occurrence: count frames where a moving GT and a prediction overlap enough
        valid_pred = [j for j in range(len(pr)) if j not in on_stationary]
        n_pred_dets += len(valid_pred)
        for i in np.flatnonzero(is_moving):
            for j in valid_pred:
                if iou[i, j] >= thr:
                    pair_frames[(int(g[i, 1]), int(pr[j, 1]))] += 1
    gids = sorted({k[0] for k in pair_frames})
    pids = sorted({k[1] for k in pair_frames})
    M = np.zeros((len(gids), len(pids)))
    for (a, b), v in pair_frames.items():
        M[gids.index(a), pids.index(b)] = v
    idtp = M[linear_sum_assignment(-M)].sum() if M.size else 0
    return {"tp": stats["tp"], "fp": stats["fp"], "fn": stats["fn"], "idsw": stats["idsw"], "idtp": float(idtp),
            "n_gt": n_gt_dets, "n_pred": n_pred_dets, "GT_moving_ids": len(moving),
            "GT_stationary_ids": len(set(np.unique(gt[:, 1]).astype(int)) - moving),
            "stationary_leaks": sum(1 for v in stationary_hit.values() if v >= 3)}


def metrics(c):
    n = max(c["n_gt"], 1)
    return {"MOTA": 1 - (c["fn"] + c["fp"] + c["idsw"]) / n, "IDF1": 2 * c["idtp"] / max(c["n_gt"] + c["n_pred"], 1),
            "IDSW": c["idsw"], "FP": c["fp"], "FN": c["fn"], "Recall": c["tp"] / n,
            "Precision": c["tp"] / max(c["tp"] + c["fp"], 1), "GT_moving_ids": c["GT_moving_ids"],
            "GT_stationary_ids": c["GT_stationary_ids"], "stationary_leaks": c["stationary_leaks"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/visdrone")
    ap.add_argument("--pred-dir", default="outputs")
    ap.add_argument("--tag", default="iou")
    ap.add_argument("--iou", type=float, default=0.3)
    args = ap.parse_args()
    total, rows = defaultdict(float), []
    for gt_path in sorted(Path(args.data).glob("*_gt.txt")):
        seq = gt_path.name[:-7]
        pred_path = Path(args.pred_dir) / f"{seq}_{args.tag}.txt"
        if not pred_path.exists():
            continue
        gt, pred, ign = load(gt_path), load(pred_path), load(Path(args.data) / f"{seq}_ignore.txt")
        cache = Path(args.data) / f"{seq}_moving_ids.npy"
        if cache.exists():
            moving = set(np.load(cache).tolist())
        else:
            moving = moving_gt_ids(gt, camera_to_ref(Path(args.data) / f"{seq}.mp4", gt))
            np.save(cache, np.array(sorted(moving)))
        counts = evaluate(gt, pred, ign, moving, args.iou)
        rows.append((seq, metrics(counts)))
        for k, v in counts.items():
            total[k] += v
    if not rows:
        raise SystemExit(f"error: no predictions {args.pred_dir}/<sequence>_{args.tag}.txt for the ground truth in "
                         f"{args.data}; run run.py first or check --tag")
    rows.append(("**all**", metrics(total)))
    keys = ["MOTA", "IDF1", "IDSW", "FP", "FN", "Recall", "Precision", "GT_moving_ids", "GT_stationary_ids",
            "stationary_leaks"]
    print(f"tag={args.tag} iou>={args.iou}")
    print("| sequence | " + " | ".join(keys) + " |")
    print("|---" * (len(keys) + 1) + "|")
    for seq, r in rows:
        print(f"| {seq} | " + " | ".join(f"{r[k]:.3f}" if k in ("MOTA", "IDF1", "Recall", "Precision") else str(int(r[k])) for k in keys) + " |")


if __name__ == "__main__":
    main()
