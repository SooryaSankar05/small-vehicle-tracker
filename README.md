# Small Vehicle Tracker

[![tests](https://github.com/SooryaSankar05/small-vehicle-tracker/actions/workflows/tests.yml/badge.svg)](https://github.com/SooryaSankar05/small-vehicle-tracker/actions/workflows/tests.yml)

![demo: tracked two-wheelers at night in Bangkok](docs/demo.gif)

Detects and tracks **small, moving two-wheelers** (motorbikes, scooters, bicycles) in 720p video at 10 FPS, and
ignores parked ones. It uses a fine-tuned YOLO11s detector and a **tracker written from scratch in numpy and scipy**:
no ByteTrack, SORT, DeepSORT, Norfair, OpenCV trackers or ultralytics tracking. Full result:
[`outputs/bangkok_night_720p10_final.mp4`](outputs/bangkok_night_720p10_final.mp4) (65 s; the GIF is 5 s of it).

| Measured on | MOTA | IDF1 | ID switches | Recall | Speed (RTX 3050 Laptop) |
|---|---|---|---|---|---|
| Bangkok night clip, hand-labelled 10 s | **0.96** | **0.98** | **0** | **100 %** | **26–29 FPS** |
| VisDrone drone footage, 6 sequences | 0.22 | 0.56 | 98 | 61 % | 24–29 FPS |
| Indian street clip, hand-labelled 10 s (`--street --all-bikes`) | 0.46 | 0.62 | 6 | 53 % | ~15 FPS |

Per-component ablations, the street-clip analysis and rejected ideas with their scores are in
[`docs/RESULTS.md`](docs/RESULTS.md).

## Quick start

```bash
pip install -r requirements.txt
python run.py --video <clip.mp4>               # moving two-wheelers (the scored setting)
python run.py --video <clip.mp4> --all-bikes   # every two-wheeler, parked ones included
python run.py --video <clip.mp4> --street      # street-level / CCTV camera; options --zoom, --hidden
pytest tests
```

Any resolution and frame rate works (downscaled to 720p, sampled to ~10 FPS). `run.py` writes an annotated video,
MOT-format tracks and a per-stage timing file; any tracker parameter can be changed with `--set key=value`.
`--street` adds the stock COCO model as a second detector (bikes found on a CCTV clip: 12 → 39), drops "bikes"
≥ 60 % inside a detected car (removed all 6 headlight false tracks on a dusk clip). It is off by default because
the car filter costs 1.6 recall points on top-down VisDrone traffic. `--hidden` keeps a bike that goes behind a car
boxed (dashed) at its predicted position: Indian clip MOTA 0.46 → 0.50, but on motorway clips the guess can drift
onto the car, so it is opt-in. `--early-start` lets weak detections keep a new track alive, so a bike whose
confidence flickers as it enters is boxed ~0.4 s sooner (Bangkok MOTA 0.96 → 0.91: more false boxes).
IDs are numbered 1, 2, 3… in order of appearance.

**Reproduce:** Bangkok is [Pixabay video 113768](https://pixabay.com/videos/id-113768/), converted with
`ffmpeg -i in.mp4 -vf "scale=1280:720,fps=10" -an data/bangkok_night_720p10.mp4`; run `run.py`, then
`prepare_cvat_gt.py data/cvat/bangkok_10s_gt_cvat_mot.zip --tags iou` and `evaluate.py --data data/bangkok --tag iou`.
For VisDrone, put VisDrone2019-MOT val in `data/`, run `prepare_visdrone.py`, `run.py` on each `data/visdrone/*.mp4`
and `evaluate.py --tag iou`.

## Data and assumptions

- **Bangkok at night:** headlight glare, tail-light bloom on a wet road, parked scooters, far bikes down to 13 px.
- **VisDrone2019-MOT val:** drone, moving camera (3–7 px/frame drift, jumps of 60–300 px), up to 33 bikes per frame.
- **Indian street clip:** 1080p, dense mixed traffic; used only for testing, never for training.
- **"Small":** longest box side under 40 px (60 % of VisDrone bikes; Bangkok bikes shrink from ~90 to 13 px).
- **"Moving":** net displacement over 2 s above max(0.75 × box size, 12 px) after removing camera motion, seen in
  *both halves* of the 2 s in the same direction (so a box hopping once onto a parked neighbour doesn't count).
  Once moving, always moving, so a bike waiting at a light keeps its ID.

## How it works

**Detector:** YOLO11s, called only through `model.predict()`, fine-tuned 20 epochs on VisDrone-DET (~2 h on the
laptop), full-frame 1280 px FP16. Full-frame 1280 px matched 2×2 tiling on 20–40 px bikes at half the cost, and
fine-tuning was the largest single gain (VisDrone recall 0.22 → 0.60).

**Tracker** (`tracker.py`):
1. **Camera-motion compensation:** ORB + RANSAC similarity transform, vehicles masked out; tracks are warped into
   the new frame before matching (VisDrone IDF1 0.45 → 0.56).
2. **Kalman filter:** constant velocity on `[cx, cy, w, h, vx, vy]`, noise proportional to box size.
3. **Matching:** Hungarian on 1 − IoU against predicted boxes. Detections ≥ 0.30 match first; weaker ones only
   extend tracks, so flicker never starts an ID. A track with no overlap may take a leftover detection within one
   box-length of similar size (recovers from one bad camera-motion estimate).
4. **Lifecycle:** confirmed after 3 hits, survives 1.5 s without detections. A new track that starts near where a
   lost one was heading, within 3 s and at a similar size, takes the old ID.
5. **Gap filling:** output lags 0.3 s; dropouts of up to 3 frames are interpolated between real detections on both
   sides (dashed boxes). Nothing is extrapolated.

I first matched on Mahalanobis distance; after camera compensation IoU works and the wider gate let parked tracks
steal passing bikes (ID switches 98 → 165).

**Speed per frame** (RTX 3050 Laptop 4 GB, i7-12700H): decode 1.8 ms, detection 17–19 ms (GPU), camera motion
10–14 ms (CPU), tracking 1–10 ms; **24–29 FPS** in total, plus the fixed 0.3 s output delay.

## Known failure modes, and what I would fix next

- **Far bikes under ~24 px:** recall 10–12 % on the Indian clip (93 % above 40 px); 73 % of misses have no
  detection at all. `--zoom` re-detects the far half at 2× (recall 53 → 56 %, 7–10 FPS, below real time). Next: fine-tune on street data.
- **Dense clusters** (~30 bikes at 20 px): VisDrone seq. 137 has 70 of the 98 ID swaps. Next: a small appearance model.
- **Glare dropouts longer than 0.3 s** (Bangkok 15.3–16.8 s) break gap filling. Next: glare augmentation in training.
- **Tricycles and carts** are sometimes detected as motorbikes. Next: hard negatives in fine-tuning.
- **VisDrone scores are lower bounds:** about 60 % of 48 sampled "false positives" were unlabelled real bikes.

Data: VisDrone2019 (academic use, not redistributed); Pixabay video 113768 (Pixabay Content License).
