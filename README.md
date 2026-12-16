# Small Vehicle Tracker

[![tests](https://github.com/SooryaSankar05/small-vehicle-tracker/actions/workflows/tests.yml/badge.svg)](https://github.com/SooryaSankar05/small-vehicle-tracker/actions/workflows/tests.yml)

![demo: tracked two-wheelers at night in Bangkok](docs/demo.gif)

Detects and tracks **small, moving two-wheelers** (motorbikes, scooters, bicycles) in 720p video at 10 FPS, and
ignores parked ones. It uses a fine-tuned YOLO11s detector and a **tracker written from scratch in numpy and scipy**:
no ByteTrack, SORT, DeepSORT, Norfair, OpenCV trackers or ultralytics tracking.

**Full annotated result:** [`outputs/bangkok_night_720p10_final.mp4`](outputs/bangkok_night_720p10_final.mp4), a
65 s night scene in Bangkok. The GIF above is 5 s of it.

| Measured on | MOTA | IDF1 | ID switches | Recall | Speed (RTX 3050 Laptop) |
|---|---|---|---|---|---|
| Bangkok night clip, hand-labelled | **0.96** | **0.98** | **0** | **100 %** | **26–29 FPS** (2.6–2.9× real time) |
| VisDrone drone footage, 6 sequences | 0.21 | 0.56 | 97 | 60 % | 24–29 FPS |

## Quick start

```bash
pip install -r requirements.txt
python run.py --video <any_clip.mp4>                 # moving two-wheelers (the setting scored below)
python run.py --video <any_clip.mp4> --all-bikes     # every two-wheeler, parked and waiting ones included
python run.py --video <cctv_clip.mp4> --street       # street-level / CCTV camera (combine with --all-bikes)
pytest tests            # crossing bikes, parked bike, camera drift, gap filling, car filter, evaluator
```

Any resolution and frame rate works: frames above 720p are downscaled, and higher frame rates are sampled down
to ~10 FPS. There is no limit on the number of bikes. The default detector is tuned for high, drone-like views.
`--street` adapts it to **street-level or CCTV footage**:
- **It adds the stock COCO model as a second detector.** On a 1080p CCTV clip, the bikes found rose from 12 to 39.
- **A bike that disappears behind a detected car stays boxed at its predicted position** for up to 1.5 s, and keeps
  its ID if it reappears. On the CCTV clip this added 10 % more bike boxes.
- **It drops any "bike" that lies ≥ 60 % inside a detected car.** On a dusk motorway clip, this removed all 6
  car-headlight false tracks and kept all 5 real motorbikes.

It runs at ~20 FPS instead of ~30. It is off by default because the car filter costs 1.6 points of recall
in dense top-down VisDrone traffic.

`run.py` writes an annotated video, MOT-format tracks (`outputs/<clip>_<tag>.txt`) and a per-stage timing file.
Any tracker parameter can be changed with `--set`, e.g. `--set max_gap=0 sustain_frac=0`.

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
  camera motion. The motion must also show up in *both halves* of those 2 s, in the same direction. That rules out
  a box hopping once onto a neighbouring parked bike, and one-frame camera-motion glitches. Once a bike counts as
  moving it stays moving, so a bike waiting at a light keeps its ID.
- **Camera:** it may move. VisDrone drones drift 3–7 px per frame, with jumps of 60–300 px.

## How it works

**Detector:** YOLO11s, called only through `model.predict()`. It was fine-tuned for 20 epochs on VisDrone-DET
(`train_detector.py`, about 2 h on the laptop GPU) and runs full-frame at 1280 px in FP16. Two measurements drove
this:
- **Resolution beats tiling.** Full-frame 1280 px matches 2×2 tiling on 20–40 px bikes (recall 0.47 vs 0.49;
  640 px gives 0.01) at half the cost.
- **Off-the-shelf COCO weights miss bikes seen from above.** Fine-tuning was the largest single gain (VisDrone
  recall 0.22 → 0.60; Bangkok IDF1 0.79 → 0.98).

**Tracker** (`tracker.py`):
1. **Camera-motion compensation:** ORB features plus a RANSAC similarity transform, with detected vehicles masked
   out. Every track is moved into the new frame's coordinates before matching.
2. **Kalman filter:** constant velocity on `[cx, cy, w, h, vx, vy]`, with noise proportional to box size, so 15 px
   and 90 px bikes are treated consistently.
3. **Matching:** Hungarian assignment on 1 − IoU between each detection and the predicted box. Confident detections
   (≥ 0.30) are matched first. Weak ones (0.08–0.30) may only extend existing tracks, so flicker never starts
   a new ID. **Recovery:** a confirmed track that lost all overlap (one bad camera-motion estimate on a panning
   camera, a sudden brake) may take a leftover confident detection within one box-length and of similar size,
   instead of that bike restarting under a new ID.
4. **Track lifecycle:** confirmed after 3 hits; a confirmed track survives up to 1.5 s without detections, to
   bridge occlusions.
5. **Gap filling:** output is delayed by 0.3 s (3 frames). When a bike's detection drops out for up to 3 frames
   and then returns, the missing boxes are interpolated between the real detections on both sides. Nothing is
   extrapolated, so a bike that really disappears gets no invented boxes.

**A design I tested and rejected.** I first matched on Mahalanobis distance, because raw boxes of fast bikes often
don't overlap at 10 FPS. After camera compensation and prediction they do. Its wider gate also let a parked track
grab a passing bike's detection and wrongly become "moving". It stays available as `--association mahalanobis`.

## Results

Each row removes one component from the final system, to show what it contributes:

| Variant | VisDrone IDF1 / ID switches / MOTA | Bangkok IDF1 / ID switches / MOTA / recall |
|---|---|---|
| **Final system** | **0.555 / 97 / 0.212** | **0.981 / 0 / 0.961 / 100 %** |
| without recovery matching | 0.555 / 98 / 0.206 | unchanged |
| without gap filling | 0.557 / 106 / 0.237 | 0.958 / 0 / 0.916 / 96 % |
| without the sustained-motion test | 0.545 / 116 / 0.135 | 0.981 / 0 / 0.961 / 100 % |
| without camera compensation | 0.444 / 199 / 0.040 | unchanged (fixed camera) |
| Mahalanobis instead of IoU matching | 0.528 / 186 / 0.053 | 0.858 / 0 / 0.670 / 100 % |
| COCO detector instead of fine-tuned | 0.306 / 27 / 0.173 | 0.793 / 0 / 0.645 / 68 % |

Gap filling costs a little VisDrone MOTA, because it also fills gaps on real bikes that VisDrone left unlabelled
(see below). On the fully labelled Bangkok clip it is a clear gain.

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
| **Total** | **24–29 FPS**, plus a fixed 0.3 s output delay for gap filling |

## Known failure modes, and what I would fix next

| Failure | Where | Next step |
|---|---|---|
| Failure | Where | Status / next step |
|---|---|---|
| Red tail-light bloom on wet road drops detector confidence for 1–3 frames | Bangkok 15.3–16.8 s | **Fixed** by gap filling (recall 96 % → 100 %). Longer dropouts would still break; add glare augmentation to training |
| Parked bikes counted as moving when a box hops to a neighbour | VisDrone bike racks | **Reduced** by the sustained-motion test (ID switches −20 %, parked leaks 4 → 3). Next: a short appearance check before a track may jump |
| Boxes on far bikes under ~16 px are too loose to match | Bangkok 10.1–10.6 s (13 px bike) | Second, 2× magnified detector pass over only the far-road region |
| ID swaps in dense clusters (~30 bikes at 20 px) | VisDrone seq. 137: 70 of 97 swaps | Fall back to Mahalanobis distance for zero-overlap pairs; then a small appearance model |
| Tricycles and carts detected as motorbikes | VisDrone | Add them as hard negatives in fine-tuning |

**Files:** `run.py` (pipeline), `tracker.py` (tracker), `cmc.py` (camera motion), `detector.py`, `evaluate.py`
(metrics, written from scratch), and helpers to prepare VisDrone and CVAT data and fine-tune the detector.
Data: VisDrone2019 (academic use; not redistributed) and Pixabay video 113768 (Pixabay Content License).
