"""End-to-end: video -> detections -> camera motion -> tracks -> annotated video + MOT txt + timing.

  python run.py --video data/bangkok_night_720p10.mp4
  python run.py --video data/visdrone/uav0000182_00000_v.mp4 --association mahalanobis     # ablation
Detections are cached next to the output so tracker-only experiments skip the GPU (--reuse-dets).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from cmc import CameraMotion
from tracker import Params, Tracker

CLASS_NAMES = {1: "bicycle", 3: "motorbike"}


def color(tid):
    rng = np.random.default_rng(tid)
    return tuple(int(c) for c in rng.integers(64, 256, 3))


def draw(frame, tracks, fps_text):
    for tid, (x1, y1, x2, y2), _, cls in tracks:
        c = color(tid)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
        cv2.putText(frame, f"{tid}", (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2, cv2.LINE_AA)
    cv2.putText(frame, fps_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--weights", default="yolo11s.pt")
    ap.add_argument("--classes", default="1,3", help="detector class ids treated as two-wheelers")
    ap.add_argument("--det-mode", default="full1280", choices=["full640", "full1280", "tiled"])
    ap.add_argument("--association", default="iou", choices=["mahalanobis", "iou"])
    ap.add_argument("--no-cmc", action="store_true")
    ap.add_argument("--reuse-dets", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override tracker Params, e.g. report_coast=3")
    args = ap.parse_args()

    name = Path(args.video).stem
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    det_cache = out / f"{name}_{Path(args.weights).stem}_{args.det_mode}_dets.npy"
    cached = np.load(det_cache, allow_pickle=True) if args.reuse_dets and det_cache.exists() else None
    detector = None
    if cached is None:
        from detector import Detector   # imported lazily: tracker-only runs need no GPU
        detector = Detector(args.weights, classes=[int(c) for c in args.classes.split(",")], mode=args.det_mode)

    cap = cv2.VideoCapture(args.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    tag = args.tag or f"{args.association}{'_nocmc' if args.no_cmc else ''}"
    writer = None if args.no_video else cv2.VideoWriter(
        str(out / f"{name}_{tag}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    cmc = CameraMotion()
    params = Params()
    for kv in args.set:
        k, v = kv.split("=")
        setattr(params, k, type(getattr(params, k))(v))   # getattr raises on a misspelt key
    tracker = Tracker(params, (W, H), association=args.association)
    timing = {"read": [], "detect": [], "cmc": [], "track": []}
    all_dets, rows, i, pending = [], [], 0, []   # pending: frames waiting for their (delayed) tracker output

    def emit(f, tracks):
        if f < 1:
            return
        for tid, (x1, y1, x2, y2), score, cls in tracks:
            rows.append([f, tid, x1, y1, x2 - x1, y2 - y1, score, cls, -1, -1])
        if writer is not None:
            total = sum(np.mean(v) for v in timing.values() if v)
            writer.write(draw(pending.pop(0), tracks, f"frame {f}  tracks {len(tracks)}  {1 / total:.1f} FPS"))
    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        t1 = time.perf_counter()
        dets = cached[i] if cached is not None else detector(frame)
        all_dets.append(dets)
        t2 = time.perf_counter()
        M = np.eye(3) if args.no_cmc else cmc(frame, dets)
        t3 = time.perf_counter()
        f_out, tracks = tracker.step(dets, M)
        t4 = time.perf_counter()
        for k, v in zip(timing, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            timing[k].append(v)
        i += 1
        if writer is not None:
            pending.append(frame)
        emit(f_out, tracks)
    for f_out, tracks in tracker.flush():
        emit(f_out, tracks)
    if writer is not None:
        writer.release()
    if cached is None:
        np.save(det_cache, np.array(all_dets, dtype=object), allow_pickle=True)

    np.savetxt(out / f"{name}_{tag}.txt", np.array(rows).reshape(-1, 10), fmt="%d,%d,%.1f,%.1f,%.1f,%.1f,%.3f,%d,%d,%d")
    ms = {k: 1000 * float(np.mean(v[1:])) for k, v in timing.items()}   # skip warm-up frame
    ms["total"] = sum(ms.values())
    ms["fps"] = 1000 / ms["total"]
    ms["frames"] = i
    ms["ids"] = len({r[1] for r in rows})
    (out / f"{name}_{tag}_timing.json").write_text(json.dumps(ms, indent=2))
    print(f"{name} [{tag}]: {i} frames, {ms['ids']} track ids, " +
          ", ".join(f"{k} {v:.1f}ms" for k, v in ms.items() if k in timing) + f" -> {ms['fps']:.1f} FPS"
          + (" (detections from cache)" if cached is not None else ""))


if __name__ == "__main__":
    main()
