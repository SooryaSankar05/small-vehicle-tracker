# Detailed results

All numbers come from `evaluate.py` (own MOTA / IDF1, IoU ≥ 0.3, parked ground-truth bikes are "don't care").
Variants are re-run from the same saved detections, so only the tracker changes.

## What each component adds

Each row removes one component from the final system:

| Variant | VisDrone IDF1 / ID switches / MOTA / recall | Bangkok IDF1 / ID switches / MOTA / recall |
|---|---|---|
| **Final system** | **0.557 / 98 / 0.224 / 61 %** | **0.981 / 0 / 0.961 / 100 %** |
| without re-joining lost tracks | 0.555 / 97 / 0.212 / 60 % | unchanged |
| without recovery matching | 0.557 / 100 / 0.223 / 61 % | unchanged |
| without gap filling | 0.559 / 107 / 0.246 / 60 % | 0.958 / 0 / 0.916 / 96 % |
| without the sustained-motion test | 0.548 / 113 / 0.142 / 66 % | unchanged |
| without camera compensation | 0.446 / 190 / 0.052 / 57 % | unchanged (fixed camera) |
| Mahalanobis instead of IoU matching | 0.532 / 165 / 0.072 / 64 % | 0.858 / 0 / 0.670 / 100 % |
| COCO detector instead of fine-tuned | 0.303 / 30 / 0.175 / 22 % | 0.793 / 0 / 0.645 / 68 % |

- **Gap filling** lowers VisDrone MOTA because it also fills gaps on real bikes VisDrone left unlabelled. On the
  fully labelled Bangkok clip it is a clear gain (recall 96 → 100 %).
- **The sustained-motion test** trades a little recall for far fewer parked bikes counted as moving.
- **Re-joining** keeps the ID of a bike lost for up to 3 s when a new track starts near its predicted position with a
  similar size. It helps VisDrone (+1.2 MOTA points) but costs the Indian clip a little (IDF1 0.688 → 0.665), so the
  gain is small and data-dependent.
- **VisDrone scores are lower bounds.** In 48 random "false positives", about 60 % were real bikes without a label and
  8 % were true errors. On the fully labelled Bangkok clip, precision is 0.96.

## Indian street clip (`--street --all-bikes`)

A 30 s 1080p street-level clip with dense two-wheeler traffic, downscaled to 720p. 100 frames (10 s) are
hand-labelled in CVAT: 41 tracks, 1910 boxes. The clip is used for testing only, never for training.

| Setting | MOTA | IDF1 | ID switches | Recall | Precision | Speed |
|---|---|---|---|---|---|---|
| `--street`, tracks start only from detections ≥ 0.30 | 0.436 | 0.611 | 0 | 48 % | 92 % | 17–19 FPS |
| **`--street` (tracks start from detections ≥ 0.20)** | **0.455** | **0.623** | 6 | **53 %** | 88 % | 17–19 FPS |
| `--street --zoom` (2× second pass on the far half) | 0.476 | 0.643 | 6 | 56 % | 88 % | 10–11 FPS |
| `--street --hidden` (bikes behind cars stay boxed) | 0.503 | 0.665 | 6 | 58 % | 88 % | 17–19 FPS |
| `--street --hidden --zoom` | 0.524 | 0.683 | 6 | 61 % | 88 % | 10–11 FPS |
| **`--street --hidden`, moving bikes only (no `--all-bikes`, as the brief requires; used in the README)** | **0.497** | **0.641** | **4** | 51 % | **97 %** | 16–19 FPS |

The rows above were run with `--all-bikes`; the last row is the default, which outputs moving bikes only.

`--hidden` is opt-in: on the labelled clip about 90 % of its guessed boxes are real hidden bikes, but on the two
motorway test clips the constant-velocity guess drifted onto a lorry or onto cars. Limiting the guess to 0.5 s
(MOTA 0.483), slowing it while unseen (0.42–0.46) or requiring the car to be in front did not remove the drift
without losing accuracy.

Recall by box size: 10 % under 16 px, 12 % at 16–24 px, 55 % at 24–40 px, 93 % above 40 px. 632 of the 870 missed
boxes had no detection at all, so the detector, not the tracker, limits this clip.

## Tried and rejected

Each was scored on the Indian clip (MOTA, baseline 0.503 with `--hidden`) or VisDrone, and removed because it did not help:

| Idea | Result |
|---|---|
| Weighted box fusion of the two detectors instead of NMS | MOTA 0.478 |
| Test-time augmentation (flip + scale) | MOTA 0.375, and 8.8 FPS (not real time) |
| Larger detector (YOLO11m, COCO) as second model | MOTA 0.401 |
| Colour-histogram check when re-joining lost tracks | no gain on VisDrone at 2 box-lengths, worse at 4 |
| Moving-blob proposals from background subtraction (fixed cameras) | MOTA 0.436: recall +0.1 point, precision 88 → 80 % |
| Fine-tuning further on 8000 India Driving Dataset images (IDD, Varma et al., WACV 2019) | India MOTA 0.498, Bangkok 0.961 → 0.778, VisDrone 0.224 → 0.232. Better on India (0.519) only after re-tuning the track-start threshold on the test clip itself, so not adopted |
| Weak detections keep new tracks alive (kept as opt-in `--early-start`) | bikes boxed ~0.4 s sooner, but Bangkok MOTA 0.961 → 0.911 (false boxes 8 → 18), India 0.455 → 0.435 |
| Starting tracks from detections ≥ 0.20 in the default mode | Bangkok 0.768, VisDrone 0.029 |
| Mahalanobis-distance matching | see the table above: 1.7× more ID switches |

### Detector retraining (tried, not adopted)

Two attempts to fix the main failure (missed small bikes). Each model was scored the same way: VisDrone-DET val at
1280 px (the inference size), then tracking on the three labelled sets, the street clip with `--street --hidden`.

| Detector | VisDrone-DET mAP50 (all / motor / bicycle) | Bangkok MOTA / IDF1 | Street clip MOTA / IDF1 | VisDrone-MOT MOTA / IDF1 |
|---|---|---|---|---|
| **Current** (`weights/yolo11s_visdrone.pt`) | 0.510 / 0.601 / 0.300 | **0.961 / 0.981** | **0.497 / 0.641** | 0.224 / 0.557 |
| + 30 more epochs on VisDrone at 1280 px | **0.534 / 0.630 / 0.335** | 0.882 / 0.944 | 0.438 / 0.611 | **0.268** / 0.563 |
| + 120 hand-corrected street frames (×10) for 5 epochs | 0.508 / 0.597 / 0.288 | 0.941 / 0.971 | 0.384 / 0.556 | 0.228 / **0.572** |

- **Longer training** makes a better drone-view detector, but it is more confident everywhere: at the same
  thresholds it adds false boxes on the night clip (8 → 24) and the street clip (23 → 72). Raising its threshold
  would mean choosing it on the test clips, so it was not done.
- **Street frames** (Taiwan, Sweden, Indonesia clips from Commons; pre-labelled by `scripts/make_street_prelabels.py`,
  corrected in CVAT, trained with `scripts/train_detector.py --street-labels`): 119 boxes are too few. False boxes on
  the unseen street clip rose 23 → 161. The 80 dense-traffic frames were left out because their crowds were not
  fully boxed, and unboxed bikes teach the detector to ignore crowds.
- The README's detector table (mAP50 0.48) was measured at 1024 px; at the 1280 px used for tracking the same
  model scores 0.51.

## Fixed failure modes

| Failure | Where | Fix |
|---|---|---|
| Red tail-light bloom drops detector confidence for 1–3 frames | Bangkok 15.3–16.8 s | Gap filling: recall 96 → 100 % |
| Parked bikes counted as moving when a box hops to a neighbour | VisDrone bike racks | Sustained-motion test: ID switches −13 %, MOTA +0.08 |
| Track lost on a panning camera after one bad camera-motion estimate | user test clip | Recovery matching and re-joining |
| Car headlights detected as motorbikes | dusk motorway clip | `--street` drops bikes ≥ 60 % inside a car: 6 false tracks removed, 5 real bikes kept |
| Bike hidden behind a car loses its box | Indian clip | `--street --hidden` keeps the predicted box while it overlaps a detected car (dashed) |

## Options, data and design details (moved from the README)

### Options

Any resolution and frame rate works (downscaled to 720p, sampled to 10 FPS). `run.py` writes an annotated video,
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

### Data and assumptions

- **Bangkok at night:** headlight glare, tail-light bloom on a wet road, parked scooters, far bikes down to 13 px.
- **VisDrone2019-MOT val:** drone, moving camera (3–7 px/frame drift, jumps of 60–300 px), up to 33 bikes per frame.
- **Indian street clip:** 1080p, dense mixed traffic; used only for testing, never for training.
- **"Small":** longest box side under 40 px (60 % of VisDrone bikes; Bangkok bikes shrink from ~90 to 13 px).
- **"Moving":** net displacement over 2 s above max(0.75 × box size, 12 px) after removing camera motion, seen in
  *both halves* of the 2 s in the same direction (so a box hopping once onto a parked neighbour doesn't count).
  Once moving, always moving, so a bike waiting at a light keeps its ID.

### Tracker, step by step (`tracker.py`)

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

### Reproducing

- Expected: MOTA 0.961, IDF1 0.981, 0 ID switches, on GPU and on CPU. (The GPU runs the detector in FP16, so a few
boxes differ slightly from a CPU run; the scores are the same.)
- The clip on Google Drive is the exact one that was scored. Alternatively, download
[Pixabay video 113768](https://pixabay.com/videos/id-113768/) and convert it with
`ffmpeg -i <downloaded file> -vf "scale=1280:720,fps=10" -an data/bangkok_night_720p10.mp4`; re-encoding is not
bit-exact, and a clip converted this way scored MOTA 0.926 instead of 0.961.
- For VisDrone, put VisDrone2019-MOT val in `data/`, run `scripts/prepare_visdrone.py`, `run.py` on each
`data/visdrone/*.mp4` and `evaluate.py --tag iou`.
- CPU only: about 3.5 min for the Bangkok clip (3.7 FPS). Windows: if PowerShell refuses to run `Activate.ps1`, run
  `Set-ExecutionPolicy -Scope Process Bypass` first.

## Tests on footage it never saw (Wikimedia Commons)

Four free clips, run with `--street --all-bikes --hidden` (and `--one-box` on the bicycle clip). No labels exist, so
these are observations, not scores.

| Clip | What happened |
|---|---|
| [Saigon traffic](https://commons.wikimedia.org/wiki/File:Saigon_traffic-oVbn3HeLDA0.webm) (Karel Bilek, CC BY-SA 4.0) | From the overpass, up to 32 bikes tracked at once. Riding in the traffic (from 0:20), the bikes move with the camera and look parked: 2.3 bikes boxed per frame without `--all-bikes`, 10.1 with it. |
| [Xuetian Road level crossing](https://commons.wikimedia.org/wiki/File:20260720_183051_Xuetian_Road_Level_Crossing.webm) (Saimmx, CC0) | The waiting scooter keeps one box and one ID while the train passes. Scooters waiting far behind the barrier are detected in only 34 of the first 200 frames, too rarely to track. |
| [Norrköping roundabout](https://commons.wikimedia.org/wiki/File:Soundscapes_of_Norrk%C3%B6ping_(2)_-_Roundabout.webm) (Erik Pålsson, CC BY 3.0) | Handheld camera. The two `--street` detectors box a bicycle differently (whole bike and half bike); `--one-box` cuts nested boxes from 74 to 2. |
| [Jalan Teknika Selatan](https://commons.wikimedia.org/wiki/File:Ground_Level_View_of_Jalan_Teknika_Selatan.webm) (Joaquim Baeta, CC BY 4.0) | Fast, motion-blurred bikes at curb height: 0.2 detections per frame, so almost nothing is tracked. Best "motorcycle" score on blurred frames: 0.25 (YOLO11m). |
