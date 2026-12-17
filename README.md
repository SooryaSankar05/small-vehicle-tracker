# Small Vehicle Tracker

[![tests](https://github.com/SooryaSankar05/small-vehicle-tracker/actions/workflows/tests.yml/badge.svg)](https://github.com/SooryaSankar05/small-vehicle-tracker/actions/workflows/tests.yml)

![demo: tracked two-wheelers at night in Bangkok](docs/demo.gif)

Detects and tracks **small, moving two-wheelers** (motorbikes, scooters, bicycles) in 720p video at 10 FPS, and
ignores parked ones. It uses a fine-tuned YOLO11s detector and a **tracker written from scratch in numpy and scipy**:
no ByteTrack, SORT, DeepSORT, Norfair, OpenCV trackers or ultralytics tracking. Full result:
[`outputs/bangkok_night_720p10_final.mp4`](outputs/bangkok_night_720p10_final.mp4) (65 s; the GIF is 5 s of it).

| Measured on | MOTA | IDF1 | ID switches | Recall | Speed (RTX 3050 Laptop) |
|---|---|---|---|---|---|
| Bangkok night clip, hand-labelled 10 s | **0.96** | **0.98** | **0** | **100 %** | **25–35 FPS** |
| VisDrone drone footage, 6 sequences | 0.22 | 0.56 | 98 | 61 % | 25–35 FPS |
| Indian street clip, hand-labelled 10 s (`--street --all-bikes`) | 0.46 | 0.62 | 6 | 53 % | 17–19 FPS |

Per-component ablations, the street-clip analysis and rejected ideas with their scores are in
[`docs/RESULTS.md`](docs/RESULTS.md).

## How to run

Tested with **Python 3.12.10** on Windows 11, on an RTX 3050 Laptop GPU and on CPU only (i7-12700H). Linux and
macOS were not tested.

**1. Install**, from the repository folder:

```bash
# Windows (PowerShell; if it refuses to run Activate.ps1: Set-ExecutionPolicy -Scope Process Bypass)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate

# NVIDIA GPU (CUDA 12.4 build; for another CUDA version see pytorch.org)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
# or CPU only, Windows or Linux (macOS: skip this line)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
# then, in every case
pip install -r requirements.txt
```

**2. Get the video** (it is not in the repository). Download `bangkok_night_720p10.mp4` from [Google Drive](https://drive.google.com/file/d/1KwIAD2TdsuxaMQnRu1x4SAG7_7bfQIXx/view?usp=sharing) and
save it as `data/bangkok_night_720p10.mp4`. This is the exact clip that was scored. Alternatively, download
[Pixabay video 113768](https://pixabay.com/videos/id-113768/) and convert it with
`ffmpeg -i <downloaded file> -vf "scale=1280:720,fps=10" -an data/bangkok_night_720p10.mp4`; re-encoding is not
bit-exact, and a clip converted this way scored MOTA 0.926 instead of 0.961.

**3. Run:**

```bash
python run.py --video data/bangkok_night_720p10.mp4
```

It writes to `outputs/`: `bangkok_night_720p10_iou.mp4` (annotated video), `bangkok_night_720p10_iou.txt` (tracks,
MOT format), `bangkok_night_720p10_iou_timing.json` (time per stage) and a detection cache (`*_dets.npy`). It
takes about 30 s on the RTX 3050 Laptop GPU and about 3.5 min on CPU (3.7 FPS). The same command works on any clip.

**4. Check the score:**

```bash
python prepare_cvat_gt.py data/cvat/bangkok_10s_gt_cvat_mot.zip --tags iou
python evaluate.py --data data/bangkok --tag iou
```

Expected: MOTA 0.961, IDF1 0.981, 0 ID switches, on GPU and on CPU. (The GPU runs the detector in FP16, so a few
boxes differ slightly from a CPU run; the scores are the same.)

**5. Tests** (about 5 s; no GPU, video or weights download needed): `pytest -q tests`

For VisDrone, put VisDrone2019-MOT val in `data/`, run `prepare_visdrone.py`, `run.py` on each
`data/visdrone/*.mp4` and `evaluate.py --tag iou`.

**Options:** Any resolution and frame rate works (downscaled to 720p, sampled to 10 FPS). `run.py` writes an annotated video,
MOT-format tracks and a per-stage timing file; any tracker parameter can be changed with `--set key=value`.
`--street` adds the stock COCO model as a second detector (bikes found on a CCTV clip: 12 → 39), drops "bikes"
≥ 60 % inside a detected car (removed all 6 headlight false tracks on a dusk clip). It is off by default because
the car filter costs 1.6 recall points on top-down VisDrone traffic. `--hidden` keeps a bike that goes behind a car
boxed (dashed) at its predicted position: Indian clip MOTA 0.46 → 0.50, but on motorway clips the guess can drift
onto the car, so it is opt-in. `--early-start` lets weak detections keep a new track alive, so a bike whose
confidence flickers as it enters is boxed ~0.4 s sooner (Bangkok MOTA 0.96 → 0.91: more false boxes).
`--all-bikes` also tracks parked and waiting bikes. `--one-box` keeps one box per bicycle when the two `--street`
detectors box it differently (nested boxes on a street clip: 74 → 2), but in crowds it also drops bikes behind a
nearer one (Indian clip MOTA 0.50 → 0.48), so it is opt-in. IDs are numbered 1, 2, 3… in order of appearance.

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

**Speed per frame** (RTX 3050 Laptop 4 GB, i7-12700H): decode 1.6–2.6 ms, detection 16–21 ms (GPU), camera
motion 8–16 ms (CPU), tracking 1–8 ms; **25–35 FPS** in total (it varies between runs on this laptop), plus the fixed
0.3 s output delay.

## Known failure modes, and what I would fix next

- **Far bikes under ~24 px:** recall 10–12 % on the Indian clip (93 % above 40 px); 73 % of misses have no
  detection at all. `--zoom` re-detects the far half at 2× (recall 53 → 56 %, 10–11 FPS, below real time). Next: fine-tune on street data.
- **Dense clusters** (~30 bikes at 20 px): VisDrone seq. 137 has 70 of the 98 ID swaps. Next: a small appearance model.
- **Glare dropouts longer than 0.3 s** (Bangkok 15.3–16.8 s) break gap filling. Next: glare augmentation in training.
- **Tricycles and carts** are sometimes detected as motorbikes. Next: hard negatives in fine-tuning.
- **VisDrone scores are lower bounds:** about 60 % of 48 sampled "false positives" were unlabelled real bikes.

Data: VisDrone2019 (academic use, not redistributed); Pixabay video 113768 (Pixabay Content License).
