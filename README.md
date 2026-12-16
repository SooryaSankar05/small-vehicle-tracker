# Small Vehicle Tracker

Detects and tracks **small, moving two-wheelers** (motorbikes, scooters, bicycles) in 720p video at 10 FPS, and
ignores parked ones. It uses a fine-tuned YOLO11s detector and a **tracker written from scratch in numpy and scipy**:
no ByteTrack, SORT, DeepSORT, Norfair, OpenCV trackers or ultralytics tracking.

**Annotated result:** [`outputs/bangkok_night_720p10_final.mp4`](outputs/bangkok_night_720p10_final.mp4), a 65 s
night scene in Bangkok.

| Measured on | MOTA | IDF1 | ID switches | Speed (RTX 3050 Laptop) |
|---|---|---|---|---|
| Bangkok night clip, 10 s hand-labelled | **0.92** | **0.96** | **0** | **28.9 FPS** (2.9× real time) |
| VisDrone drone footage, 6 sequences | 0.16 | 0.54 | 134 | 24–29 FPS |

## Quick start

```bash
pip install -r requirements.txt
python run.py --video <your_720p_10fps.mp4> --weights weights/yolo11s_visdrone.pt --classes 2,9
pytest tests            # synthetic crossing bikes, parked bike, camera drift, evaluator
```

`run.py` writes an annotated video, MOT-format tracks (`outputs/<clip>_<tag>.txt`) and a per-stage timing file.

**Reproducing the evaluation:**
- **Main clip:** download [Pixabay video 113768](https://pixabay.com/videos/id-113768/) and convert it with
  `ffmpeg -i in.mp4 -vf "scale=1280:720,fps=10" -an data/bangkok_night_720p10.mp4`. Run `run.py` on it, then:
  - `python prepare_cvat_gt.py data/cvat/bangkok_10s_gt_cvat_mot.zip --tags iou`
  - `python evaluate.py --data data/bangkok --tag iou`
- **VisDrone:** download VisDrone2019-MOT val into `data/`. Run `python prepare_visdrone.py`, then `run.py` on each
  `data/visdrone/*.mp4`, then `python evaluate.py --tag iou`.

## Data and assumptions

- **Main clip:** Bangkok at night (Pixabay Content License): headlight glare, tail-light bloom on a wet road,
  a parked cart and scooters on the sidewalk, and far bikes down to 13 px. I hand-labelled 10 s (10.0–19.9 s)
  in CVAT; the labels are in `data/cvat/`.
- **Second test set:** 6 VisDrone2019-MOT val sequences (drone, moving camera, up to 33 two-wheelers per frame),
  resampled to 10 FPS and 720p.
- **"Small"** means the box's longer side is under 40 px. That covers 60 % of VisDrone bikes; Bangkok bikes shrink
  from about 90 to 13 px as they drive away.
- **"Moving"** means a net displacement over 2 s of more than max(0.75 × box size, 12 px), measured after removing
  camera motion. Once a bike counts as moving it stays moving, so a bike waiting at a light keeps its ID. Net
  displacement is used, not path length, so box jitter on a parked bike never adds up to motion.
- **Camera:** it may move. VisDrone drones drift 3–7 px per frame, with jumps of 60–300 px.

## How it works

**Detector:** YOLO11s, called only through `model.predict()`. It was fine-tuned for 20 epochs on VisDrone-DET
(`train_detector.py`, about 2 h on the laptop GPU) and runs full-frame at 1280 px in FP16. Two measurements drove
this:
- **Resolution beats tiling.** Full-frame 1280 px matches 2×2 tiling on 20–40 px bikes (recall 0.47 vs 0.49;
  640 px gives 0.01) at half the cost.
- **Off-the-shelf COCO weights miss bikes seen from above.** Fine-tuning was the largest single gain (VisDrone
  recall 0.25 → 0.64; Bangkok IDF1 0.74 → 0.96).

**Tracker** (`tracker.py`):
1. **Camera-motion compensation:** ORB features plus a RANSAC similarity transform, with detected vehicles masked
   out. Every track is moved into the new frame's coordinates before matching.
2. **Kalman filter:** constant velocity on `[cx, cy, w, h, vx, vy]`, with noise proportional to box size, so 15 px
   and 90 px bikes are treated consistently.
3. **Matching:** Hungarian assignment on 1 − IoU between each detection and the predicted box. Confident detections
   (≥ 0.30) are matched first. Weak ones (0.08–0.30) may only extend existing tracks, so flicker never starts
   a new ID.
4. **Track lifecycle:** confirmed after 3 hits; a confirmed track survives up to 1.5 s without detections, to
   bridge occlusions.

**A design I tested and rejected.** I first matched on Mahalanobis distance, because raw boxes of fast bikes often
don't overlap at 10 FPS. After camera compensation and prediction they do. Its wider gate also let a parked track
grab a passing bike's detection and wrongly become "moving". It stays available as `--association mahalanobis`.

## Results

| Variant | VisDrone IDF1 / ID switches / MOTA | Bangkok IDF1 / ID switches / MOTA |
|---|---|---|
| **IoU matching + camera compensation (final)** | **0.544 / 134 / 0.164** | **0.958 / 0 / 0.916** |
| Mahalanobis matching + camera compensation | 0.538 / 215 / 0.066 | 0.765 / 0 / 0.414 |
| IoU matching, no camera compensation | 0.429 / 219 / 0.050 | 0.958 / 0 / 0.916 (fixed camera) |

**VisDrone scores are lower bounds.** VisDrone leaves many bikes unlabelled. In a check of 48 random "false
positives", about 60 % were real bikes without a label and 8 % were true errors. On the fully labelled Bangkok
clip, precision is 0.96.

**Speed per frame** (RTX 3050 Laptop 4 GB, i7-12700H):

| Stage | Time |
|---|---|
| Decode | 1.8 ms |
| Detection (GPU) | 17–19 ms |
| Camera motion (CPU) | 10–14 ms |
| Tracking | 1–10 ms |
| **Total** | **24–29 FPS** |

## Known failure modes, and what I would fix next

| Failure | Where | Next step |
|---|---|---|
| Far bikes under ~16 px are lost | Bangkok 10.2 s, 19.6 s | Second, 2× magnified pass over only the far-road region |
| Red tail-light bloom on wet road lowers detector confidence for 3 frames | Bangkok 15.3–16.8 s | Show coasted boxes for gaps of ≤ 3 frames; train with glare augmentation |
| ID swaps in dense clusters (~30 bikes at 20 px) | VisDrone seq. 137: 93 of 134 swaps | Fall back to Mahalanobis distance for zero-overlap pairs; then a small appearance model |
| Parked bikes in racks occasionally counted as moving | VisDrone (8 % of checked false positives) | Also require a consistent direction of motion |
| Tricycles and carts detected as motorbikes | VisDrone | Add them as hard negatives in fine-tuning |

**Files:** `run.py` (pipeline), `tracker.py` (tracker), `cmc.py` (camera motion), `detector.py`, `evaluate.py`
(metrics, written from scratch), and helpers to prepare VisDrone and CVAT data and fine-tune the detector.
Data: VisDrone2019 (academic use; not redistributed) and Pixabay video 113768 (Pixabay Content License).
