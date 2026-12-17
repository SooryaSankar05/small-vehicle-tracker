"""End-to-end: video -> detections -> camera motion -> tracks -> annotated video + MOT txt + timing.

  python run.py --video data/bangkok_night_720p10.mp4
  python run.py --video any_clip.mp4 --all-bikes          # every bike and bicycle, parked ones included
  python run.py --video cctv_clip.mp4 --all-bikes --street # street-level / CCTV camera instead of a high view
  python run.py --video data/visdrone/uav0000182_00000_v.mp4 --association mahalanobis     # ablation
Any input works: frames above 720p are downscaled to 720p and higher frame rates are sampled down to ~10 FPS,
the rate the tracker is tuned for. Detections are cached next to the output (--reuse-dets skips the GPU).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from cmc import CameraMotion
from tracker import Params, Tracker

def color(tid):
    rng = np.random.default_rng(tid)
    return tuple(int(c) for c in rng.integers(64, 256, 3))


def dashed_rect(img, p1, p2, c, dash=6):
    (x1, y1), (x2, y2) = p1, p2
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(int(np.hypot(b[0] - a[0], b[1] - a[1]) // dash), 1)
        for k in range(0, n, 2):
            s, e = k / n, min(k + 1, n) / n
            cv2.line(img, (int(a[0] + (b[0] - a[0]) * s), int(a[1] + (b[1] - a[1]) * s)),
                     (int(a[0] + (b[0] - a[0]) * e), int(a[1] + (b[1] - a[1]) * e)), c, 2)


def draw(frame, tracks, fps_text):
    for tid, (x1, y1, x2, y2), score, cls in tracks:
        c = color(tid)
        if score == 0:   # no detection this frame (gap filled or hidden behind a car): an estimate, drawn dashed
            dashed_rect(frame, (int(x1), int(y1)), (int(x2), int(y2)), c)
        else:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
        cv2.putText(frame, f"{tid}", (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2, cv2.LINE_AA)
    cv2.putText(frame, fps_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def source_frame(k, fps):
    """Index of the source frame used as output frame k at 10 FPS: the last frame at or before time (k+1)/10 s.
    10 FPS keeps every frame, 30 FPS keeps frames 2, 5, 8, ..., 25 FPS 1, 4, 6, 9, ...; slower input keeps all."""
    return int((k + 1) * max(fps, 10) / 10) - 1


def set_param(params, kv):
    """Apply one --set KEY=VALUE to the tracker Params, converting VALUE to the parameter's type."""
    k, _, v = kv.partition("=")
    if not hasattr(params, k):
        raise ValueError(f"--set {kv}: no tracker parameter '{k}'")
    old = getattr(params, k)
    if isinstance(old, bool):                       # bool("False") would be True
        if v.lower() not in ("true", "false", "1", "0"):
            raise ValueError(f"--set {kv}: expected true or false")
        v = v.lower() in ("true", "1")
    try:
        setattr(params, k, type(old)(v))
    except ValueError:
        raise ValueError(f"--set {kv}: expected {type(old).__name__}") from None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--weights", default="weights/yolo11s_visdrone.pt")
    ap.add_argument("--classes", help="detector class ids treated as two-wheelers (default: found by class name)")
    ap.add_argument("--all-bikes", action="store_true", help="also track parked/waiting two-wheelers")
    ap.add_argument("--street", action="store_true",
                    help="street-level/CCTV footage: add the stock COCO detector and drop 'bikes' inside cars")
    ap.add_argument("--early-start", action="store_true",
                    help="weak detections keep a new track alive, so a bike whose confidence flickers as it enters is "
                         "boxed sooner (~0.4 s); more false boxes")
    ap.add_argument("--hidden", action="store_true",
                    help="with --street: keep a bike that disappears behind a detected vehicle boxed (dashed) at its "
                         "predicted position; more recall, but the guess can drift onto the vehicle")
    ap.add_argument("--one-box", action="store_true",
                    help="drop a bike box lying 80%% inside a bigger one: one box per bicycle (precision up, but in crowds "
                         "it drops bikes behind a nearer one)")
    ap.add_argument("--zoom", action="store_true", help="extra 2x-magnified detection pass over the top (far) half")
    ap.add_argument("--det-mode", default="full1280", choices=["full640", "full1280", "tiled"])
    ap.add_argument("--association", default="iou", choices=["mahalanobis", "iou"])
    ap.add_argument("--no-cmc", action="store_true")
    ap.add_argument("--reuse-dets", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override tracker Params, e.g. max_coast=10")
    args = ap.parse_args()
    if not Path(args.video).is_file():
        ap.error(f"video not found: {args.video} (see 'How to run' in README.md for where to get it)")
    for w in args.weights.split(","):            # a bare name like yolo11s.pt is downloaded by ultralytics
        if Path(w).parent != Path(".") and not Path(w).is_file():
            ap.error(f"weights not found: {w} (the default weights/yolo11s_visdrone.pt comes with the repository)")
    if args.street and len(args.weights.split(",")) == 1:   # add a street-view (COCO) detector unless one is given
        args.weights += ",yolo11s.pt"

    name = Path(args.video).stem
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    det_cache = out / f"{name}_{'+'.join(Path(w).stem for w in args.weights.split(','))}_{args.det_mode}{'_street' if args.street else ''}{'_zoom' if args.zoom else ''}{'_onebox' if args.one_box else ''}_dets.npy"
    cached = np.load(det_cache, allow_pickle=True) if args.reuse_dets and det_cache.exists() else None
    detector = None
    if cached is None:
        from detector import Detector   # imported lazily: tracker-only runs need no GPU
        classes = [int(c) for c in args.classes.split(",")] if args.classes else None
        detector = Detector(args.weights, classes=classes, mode=args.det_mode, max_inside=0.6 if args.street else None,
                            zoom=args.zoom, one_box=args.one_box)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        ap.error(f"cannot read video {args.video}")
    W, H = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10               # sampled to 10 FPS by timestamp (source_frame)
    if H > 720:                                         # tracker pixel thresholds are tuned for 720p
        W, H = round(W * 720 / H / 2) * 2, 720
    tag = args.tag or f"{args.association}{'_nocmc' if args.no_cmc else ''}{'_all' if args.all_bikes else ''}{'_street' if args.street else ''}{'_hidden' if args.hidden else ''}"
    writer = None if args.no_video else cv2.VideoWriter(
        str(out / f"{name}_{tag}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    cmc = CameraMotion()
    # street footage: start tracks from weaker detections (India clip: recall 48 -> 53 %, MOTA 0.44 -> 0.46)
    params = Params(all_tracks=args.all_bikes, weak_tentative=args.early_start, high_conf=0.2 if args.street else Params.high_conf)
    for kv in args.set:
        try:
            set_param(params, kv)
        except ValueError as e:
            ap.error(str(e))
    tracker = Tracker(params, (W, H), association=args.association)
    timing = {"read": [], "detect": [], "cmc": [], "track": []}
    all_dets, rows, i, pending = [], [], 0, []   # pending: frames waiting for their (delayed) tracker output
    src = 0      # index of the next source frame the capture will return
    shown = {}   # tracker id -> 1, 2, 3, ... in order of first output (candidate tracks that never show use no number)

    def emit(f, tracks):
        if f < 1:
            return
        tracks = [(shown.setdefault(tid, len(shown) + 1), *rest) for tid, *rest in tracks]
        for tid, (x1, y1, x2, y2), score, cls in tracks:
            rows.append([f, tid, x1, y1, x2 - x1, y2 - y1, score, cls, -1, -1])
        if writer is not None:
            total = sum(np.mean(v) for v in timing.values() if v)
            writer.write(draw(pending.pop(0), tracks, f"frame {f}  bikes {len(tracks)}  total {len(shown)}  {1 / total:.1f} FPS"))
    while True:
        t0 = time.perf_counter()
        for _ in range(source_frame(i, fps) - src):
            cap.grab()
        src = source_frame(i, fps) + 1
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[0] != H:
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        t1 = time.perf_counter()
        dets = cached[i] if cached is not None else detector(frame)
        all_dets.append(dets)
        t2 = time.perf_counter()
        M = np.eye(3) if args.no_cmc else cmc(frame, dets)
        t3 = time.perf_counter()
        # cls -1 rows are vehicles (--street): masked out of CMC above; with --hidden also occluders for the tracker
        f_out, tracks = tracker.step(dets[dets[:, 5] >= 0], M, occluders=dets[dets[:, 5] < 0, :4] if args.hidden else None)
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
