# Small Vehicle Tracker

[![tests](https://github.com/SooryaSankar05/small-vehicle-tracker/actions/workflows/tests.yml/badge.svg)](https://github.com/SooryaSankar05/small-vehicle-tracker/actions/workflows/tests.yml)

Finds **small, moving two-wheelers** (motorbikes, scooters, bicycles) in traffic video, gives each one an ID,
follows it from frame to frame, and ignores parked ones. A fine-tuned **YOLO11s** finds the bikes; the
**tracker is my own code in numpy and scipy** (no ByteTrack, SORT, DeepSORT, Norfair, OpenCV trackers or
ultralytics tracking).

![Two-wheelers tracked in dense daytime traffic, then at night](docs/street_demo.gif)

*Dense daytime traffic seen from an overpass (footage the model never saw), then the scored night clip: 720p,
10 FPS, bikes down to 13 px. Full 65 s result: [`outputs/bangkok_night_720p10_final.mp4`](outputs/bangkok_night_720p10_final.mp4).*

## At a glance

| | |
|---|---|
| **Task** | Track moving two-wheelers smaller than 40×40 px in 720p video at 10 FPS |
| **Detector** | YOLO11s (COCO), fine-tuned on 6,471 drone images of traffic (VisDrone2019-DET) |
| **Tracker** | Own code: camera-motion removal, Kalman filter, Hungarian matching, ID recovery |
| **Accuracy** | MOTA 0.96, IDF1 0.98, 0 ID switches on the hand-labelled night clip (small: 4 moving bikes in 10 s); MOTA 0.50 on a dense 41-bike street clip |
| **Speed** | 25–35 FPS on a laptop RTX 3050 (4 GB), so faster than real time |

## Data

| Dataset | Used for | Size |
|---|---|---|
| [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) train | Training the detector | 6,471 images |
| VisDrone2019-DET val | Checking the detector | 548 images, 38,759 objects |
| VisDrone2019-MOT val | Testing the tracker on drone video (moving camera) | 6 sequences |
| Night street clip ([Pixabay 113768](https://pixabay.com/videos/id-113768/)) | Main test: night, glare, parked scooters, 13–90 px bikes | 65 s; 10 s hand-labelled in CVAT |
| Street-level clip (source unknown, so not shared) | Test only, never trained on: dense mixed traffic | 10 s hand-labelled: 41 bikes, 1,910 boxes |

**The main clip** is the Pixabay video, downsampled with ffmpeg to 1280×720 at 10 FPS (65 s). Over the whole clip
the tracker follows 19 moving bikes; 83 % of their boxes are under 40 px and the smallest is 13 px. Hard
conditions in it: **5 parked or waiting scooters that must get no ID** (they are detected, and filtered out),
bikes entering and leaving the frame, bikes riding away until they are 13 px, and headlight glare that hides bikes.

"Small" means the longest box side is under 40 px. "Moving" means the bike travelled at least ¾ of its own size
(and 12 px) in 2 s after camera motion is removed; once moving, it keeps its ID even when it stops at a light.

## Model and training

**Why fine-tune:** the stock COCO model is trained mostly on large, eye-level objects. On drone traffic it found
only 22 % of the moving two-wheelers. VisDrone is top-down traffic full of tiny motorbikes, which is what this task
needs.

**Why YOLO11s:** an off-the-shelf, well-supported detector whose small size still runs faster than real time at
1280 px on a 4 GB laptop GPU (detection 16–21 ms per frame), leaving time for the tracker.

**Training** (`python scripts/train_detector.py`, about 2 h on the laptop GPU):

| Setting | Value |
|---|---|
| Start from | `yolo11s.pt` (COCO-pretrained) |
| Data | VisDrone2019-DET train, 10 classes (2 = bicycle, 9 = motor) |
| Epochs / image size / batch | 20 / 1024 px / 4 |
| Schedule | Cosine learning rate; mosaic augmentation off for the last 5 epochs |
| Result | `weights/yolo11s_visdrone.pt` (18 MB, in the repository) |

**Detector accuracy** on VisDrone2019-DET val (548 images):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Motorbike | 0.63 | 0.55 | 0.56 | 0.26 |
| Bicycle | 0.43 | 0.25 | 0.25 | 0.12 |
| All 10 classes | 0.59 | 0.47 | 0.48 | 0.29 |

Fine-tuning was the biggest single gain: two-wheelers found in drone video went from **22 % to 60 %**.

**What I did about small objects:** fine-tuned on tiny top-down bikes (above); ran the full 720p frame at 1280 px
instead of the usual 640, so a 15 px bike is not shrunk further; kept detections down to 0.08 confidence for the
tracker's second matching stage. Cutting the frame into tiles found as many bikes at twice the cost, so it is not
used. FP16; only bicycle and motorbike detections are kept.

**Tried and not used:** further training on 8,000 street-level images
([IDD](https://idd.insaan.iiit.ac.in/)) helped street footage but dropped the night clip from MOTA 0.96 to 0.78.

## How the tracker works, and why (`tracker.py`)

**The data it is built for** (`scripts/analyze_data.py`, [figure](docs/data_analysis.png), VisDrone two-wheelers at 720p and 10 FPS): a bike moves a
median 0.24 of its own size per frame, 10 % move about a whole box size, and **13 % of consecutive boxes of the
same bike do not overlap at all**. Plain box-overlap matching would lose those bikes, so the tracker matches
where each bike is *predicted* to be, after removing camera motion.

| Part | Choice | Why |
|---|---|---|
| Camera motion | ORB features + RANSAC on the background (detected boxes masked out) | A drifting camera otherwise makes parked bikes look moving |
| Motion model | Kalman filter: constant velocity for the centre, random walk for the size; noise scaled to box size, 2 px floor | At 0.1 s per frame bikes barely change speed; a 15 px box cannot use the same pixel noise as a 60 px one |
| Association cost | IoU between each detection and the predicted, camera-compensated box; Hungarian assignment; size change over 2× refused | Measured against centre distance with a Mahalanobis gate: 98 vs 165 ID switches on VisDrone (the wide gate let parked tracks grab passing bikes) |
| Matching order | Strong detections (≥ 0.30) first; weak ones (0.08–0.30) may only extend an existing track; then a recovery pass within 1 box size | Weak detections keep a bike through glare, but never create an ID |
| Birth | A strong unmatched detection starts a tentative track; it gets an ID after **3 hits in a row** and dies at its first miss | One-frame false boxes (headlight reflections) never get an ID; costs 0.2 s |
| Death | A confirmed track coasts on its prediction for **1.5 s** unseen; a track lost inside the frame waits **3 s** and gives its old ID to a new track that starts within 2 box sizes of where it was heading | Bikes pass behind cars and glare; re-joining stops these from becoming new IDs |
| Output | Only tracks that pass the moving test; gaps up to 0.3 s are filled in (output is delayed 0.3 s) | The brief: parked or waiting bikes must not produce tracks |

## Tracking accuracy and speed

| Test set | MOTA | IDF1 | ID switches | Recall | Speed |
|---|---|---|---|---|---|
| Night street clip, hand-labelled 10 s | **0.96** | **0.98** | **0** | **100 %** | **25–35 FPS** |
| VisDrone drone video, 6 sequences | 0.22 | 0.56 | 98 | 61 % | 25–35 FPS |
| Street-level clip, hand-labelled 10 s, 41 bikes (`--street --hidden`) | 0.50 | 0.64 | 4 | 51 % | 16–19 FPS |

- **MOTA** (0 to 1) counts misses, false boxes and ID switches together. **IDF1** (0 to 1) measures how well each
  bike keeps one ID. Higher is better for both. The scorer (`evaluate.py`) is my own.
- **The night clip is an easy test** (4 moving bikes in the labelled 10 s), so the street-level clip is the harder,
  more honest number. The scorer also reports one "stationary leak" there: a bike riding away that is in the labelled
  window for only its last 6 frames, too short to look moving; over its whole track it moves 363 px.
- **VisDrone scores are lower bounds:** about 60 % of 48 sampled "false positives" were real bikes nobody labelled.
- **Speed per frame** (RTX 3050 Laptop GPU, i7-12700H): decode about 2 ms, detection 16–21 ms, camera motion
  8–16 ms, tracking 1–8 ms, plus a fixed 0.3 s output delay.

Ablations, every option and rejected ideas, with scores: [`docs/RESULTS.md`](docs/RESULTS.md).

## How to run

Tested with Python 3.12.10 on Windows 11 (GPU and CPU only). Linux and macOS were not tested.

First download the scored clip, `bangkok_night_720p10.mp4`, from
[Google Drive](https://drive.google.com/file/d/1KwIAD2TdsuxaMQnRu1x4SAG7_7bfQIXx/view?usp=sharing) into `data/`.

```bash
# 1. Install (Windows PowerShell; on Linux/macOS use python3.12 -m venv .venv and source .venv/bin/activate)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124   # no NVIDIA GPU: cu124 -> cpu
pip install -r requirements.txt

# 2. Track (about 30 s on the GPU, 3.5 min on CPU) -> outputs/bangkok_night_720p10_iou.mp4
python run.py --video data/bangkok_night_720p10.mp4

# 3. Check the score: expect MOTA 0.961, IDF1 0.981, 0 ID switches
python scripts/prepare_cvat_gt.py data/cvat/bangkok_10s_gt_cvat_mot.zip --tags iou
python evaluate.py --data data/bangkok --tag iou

# 4. Tests (5 s, no GPU or video needed)
pytest -q tests

# Optional: retrain the detector (downloads VisDrone, about 2 GB; about 2 h)
python scripts/train_detector.py
```

Any other video works (any size or frame rate; it is resized to 720p at 10 FPS). For a street-level or handheld
camera use `python run.py --video <clip> --street --hidden`. (`--all-bikes` also boxes parked bikes, which the
brief excludes; it is only for looking at what the detector sees.)

```
run.py        video in -> annotated video, tracks (MOT text format) and timing, in outputs/
tracker.py    the tracker: Kalman filter, matching, track birth and death, moving test
detector.py   YOLO11s wrapper: bike classes only, street ensemble, options
cmc.py        camera-motion compensation
evaluate.py   MOTA, IDF1 and ID switches, written from scratch
scripts/      data preparation, CVAT labelling helpers, data analysis, detector training
weights/      the fine-tuned detector     data/  labels (clips are downloaded)     docs/  RESULTS.md, GIF, data figure
tests/        15 tests of the tracker and the scorer
```

## Where it fails, and what I would fix first

**Fix first, with another week: the detector's recall on bikes under 24 px.** On the street-level clip 73 % of the
missed boxes had no detection at all, so the tracker cannot help there. I would label a few hundred street-level
and night frames, add glare and motion-blur augmentation, and train longer than the 20 epochs a 4 GB GPU allowed.

| Failure | Example | Why | Fix next |
|---|---|---|---|
| Glare dropouts longer than 0.3 s | Night clip, 15.3–16.8 s | Headlights hide the bike | Glare augmentation in training |
| Far bikes under ~24 px | Street-level clip: 10–12 % found | No detection at all for 73 % of them | Train on street-level data |
| Dense clusters | VisDrone seq. 137: 70 of the 98 ID swaps | ~30 bikes of 20 px side by side | A small appearance model |
| Fast, motion-blurred bikes | [Curb-level clip](https://commons.wikimedia.org/wiki/File:Ground_Level_View_of_Jalan_Teknika_Selatan.webm), 0:08 and 0:14 | Detector sees almost nothing (0.2 detections per frame) | Motion-blur augmentation |
| Camera moving with the traffic | Overpass clip, from 0:20 | Bikes moving with the camera look parked | Fit camera motion to the road surface only, not to the traffic |

## Credits

Night clip: Pixabay video 113768 (Pixabay Content License). VisDrone2019 (academic use, not redistributed).
Daytime footage in the GIF: Karel Bilek,
[CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Saigon_traffic-oVbn3HeLDA0.webm); the GIF is shared under the
same licence. Other test clips are credited in [`docs/RESULTS.md`](docs/RESULTS.md).
