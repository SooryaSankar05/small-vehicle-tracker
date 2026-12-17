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

## Fixed failure modes

| Failure | Where | Fix |
|---|---|---|
| Red tail-light bloom drops detector confidence for 1–3 frames | Bangkok 15.3–16.8 s | Gap filling: recall 96 → 100 % |
| Parked bikes counted as moving when a box hops to a neighbour | VisDrone bike racks | Sustained-motion test: ID switches −13 %, MOTA +0.08 |
| Track lost on a panning camera after one bad camera-motion estimate | user test clip | Recovery matching and re-joining |
| Car headlights detected as motorbikes | dusk motorway clip | `--street` drops bikes ≥ 60 % inside a car: 6 false tracks removed, 5 real bikes kept |
| Bike hidden behind a car loses its box | Indian clip | `--street --hidden` keeps the predicted box while it overlaps a detected car (dashed) |
