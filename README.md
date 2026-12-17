# Small Vehicle Tracker

[![tests](https://github.com/SooryaSankar05/small-vehicle-tracker/actions/workflows/tests.yml/badge.svg)](https://github.com/SooryaSankar05/small-vehicle-tracker/actions/workflows/tests.yml)

Finds **small, moving two-wheelers** (motorbikes, scooters, bicycles) in traffic video, gives each one an ID and
follows it, and ignores parked ones. The detector is YOLO11s; the **tracker is my own code in numpy and scipy**
(no ByteTrack, SORT, DeepSORT, Norfair, OpenCV trackers or ultralytics tracking).

![Tracked two-wheelers in Saigon traffic, then at a level crossing in Taiwan](docs/street_demo.gif)

*Footage it never saw (`--street --all-bikes --hidden`): Saigon traffic from an overpass, up to 32 bikes at once,
then scooters crossing a railway line in Taiwan as the gate opens. Saigon clip by Karel Bilek,
[CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Saigon_traffic-oVbn3HeLDA0.webm) (this GIF is shared under
the same licence); Taiwan clip by Saimmx,
[CC0](https://commons.wikimedia.org/wiki/File:20260720_183051_Xuetian_Road_Level_Crossing.webm). The scored clip is
Bangkok at night (720p, 10 FPS, 65 s, far bikes down to 13 px): [full video](outputs/bangkok_night_720p10_final.mp4).*

## Results

| Tested on | MOTA | IDF1 | ID switches | Recall | Speed (RTX 3050 Laptop) |
|---|---|---|---|---|---|
| Bangkok night clip, hand-labelled 10 s | **0.96** | **0.98** | **0** | **100 %** | **25–35 FPS** |
| VisDrone drone footage, 6 sequences | 0.22 | 0.56 | 98 | 61 % | 25–35 FPS |
| Indian street clip, hand-labelled 10 s (`--street --all-bikes`) | 0.46 | 0.62 | 6 | 53 % | 17–19 FPS |

MOTA and IDF1 run from 0 to 1 (higher is better). Ablations, every option and rejected ideas:
[`docs/RESULTS.md`](docs/RESULTS.md).

## How to run

Tested with Python 3.12.10 on Windows 11 (GPU and CPU only). Linux and macOS were not tested.

First download the scored clip, `bangkok_night_720p10.mp4`, from
[Google Drive](https://drive.google.com/file/d/1KwIAD2TdsuxaMQnRu1x4SAG7_7bfQIXx/view?usp=sharing) into `data/`
(it is [Pixabay video 113768](https://pixabay.com/videos/id-113768/), converted to 720p at 10 FPS). Then:

```bash
# 1. Install (Windows PowerShell; on Linux/macOS use python3.12 -m venv .venv and source .venv/bin/activate)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124   # no NVIDIA GPU: cu124 -> cpu
pip install -r requirements.txt

# 2. Run (about 30 s on the GPU, 3.5 min on CPU) -> outputs/bangkok_night_720p10_iou.mp4
python run.py --video data/bangkok_night_720p10.mp4

# 3. Check the score: expect MOTA 0.961, IDF1 0.981, 0 ID switches
python prepare_cvat_gt.py data/cvat/bangkok_10s_gt_cvat_mot.zip --tags iou
python evaluate.py --data data/bangkok --tag iou

# 4. Tests (5 s, no GPU or video needed)
pytest -q tests
```

Any other video works too. For a street-level or handheld camera use
`python run.py --video <clip> --street --all-bikes --hidden`.

## How it works

**What counts:** "small" means the longest box side is under 40 px. "Moving" means the bike travelled at least ¾
of its own size (and 12 px) in 2 s after removing camera motion. Once moving, a bike keeps its ID even when it stops at a light.

**Detector:** YOLO11s, fine-tuned on VisDrone drone images (recall 0.22 → 0.60, the largest single gain), run on the
whole frame at 1280 px. Cutting the frame into tiles found as many bikes at twice the cost.

**Tracker** (`tracker.py`), each frame:
1. **Remove camera motion** (ORB features + RANSAC), so a drifting camera doesn't make parked bikes look moving.
2. **Predict** where each bike will be (Kalman filter, constant velocity).
3. **Match** predictions to detections by box overlap (Hungarian algorithm). Weak detections may only extend an
   existing track, so flicker never creates a new ID.
4. **Keep IDs through gaps:** a track survives 1.5 s unseen; short dropouts (up to 0.3 s) are filled in; a bike
   that reappears near where it was heading gets its old ID back.

**Speed per frame:** decode about 2 ms, detection 16–21 ms (GPU), camera motion 8–16 ms, tracking 1–8 ms:
**25–35 FPS** on an RTX 3050 Laptop GPU with an i7-12700H, plus a fixed 0.3 s output delay.

## Where it fails, and what I would fix next

| Failure | Example | Why | Fix next |
|---|---|---|---|
| Glare dropouts longer than 0.3 s | Bangkok, 15.3–16.8 s | Headlights hide the bike | Glare augmentation in training |
| Far bikes under ~24 px | Indian clip: 10–12 % found | No detection at all for 73 % of them | Fine-tune on street-level data |
| Dense clusters | VisDrone seq. 137: 70 of the 98 ID swaps | ~30 bikes of 20 px side by side | A small appearance model |
| Fast, motion-blurred bikes | [Yogyakarta clip](https://commons.wikimedia.org/wiki/File:Ground_Level_View_of_Jalan_Teknika_Selatan.webm), 0:08 and 0:14 | Detector sees almost nothing (0.2 detections per frame) | Motion-blur augmentation |
| Camera riding along with traffic | Saigon clip, from 0:20 | Bikes moving with the camera look parked | Use `--all-bikes` there (2.3 → 10.1 bikes boxed per frame) |

VisDrone scores are lower bounds: about 60 % of 48 sampled "false positives" were real bikes nobody had labelled.

Data: Pixabay video 113768 (Pixabay Content License); VisDrone2019 (academic use, not redistributed); test clips
from Wikimedia Commons, credited in [`docs/RESULTS.md`](docs/RESULTS.md).
