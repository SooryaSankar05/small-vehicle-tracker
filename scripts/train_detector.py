"""Fine-tune YOLO11s (COCO) on VisDrone2019-DET train - top-down, small-object imagery like our target domain.

COCO-pretrained YOLO recalls only ~22% of moving two-wheelers on VisDrone-MOT val (evaluate.py), mostly because
COCO has few top-down, <40 px motorbikes. VisDrone-DET is a separate split from the MOT val sequences we evaluate on.
ultralytics downloads and converts the dataset on first use (~2 GB).
Classes after fine-tuning: 2 = bicycle, 9 = motor.

  python scripts/train_detector.py            # ~2 h on an RTX 3050 Laptop (4 GB)
  python scripts/train_detector.py --idd      # then: continue on VisDrone + IDD street views (run scripts/prepare_idd.py first)
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--idd", action="store_true", help="fine-tune the VisDrone model further on VisDrone + IDD")
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    if not a.idd:
        YOLO("yolo11s.pt").train(data="VisDrone.yaml", imgsz=1024, epochs=20, batch=4, workers=2,
                                 project="runs", name="visdrone_yolo11s", exist_ok=True, cos_lr=True,
                                 close_mosaic=5, patience=0, plots=True)
    else:
        # VisDrone stays in the mix so the model keeps its drone-view (top-down, tiny object) skill
        d = (Path(__file__).resolve().parents[1] / "datasets")
        cfg = d / "visdrone_idd.yaml"
        cfg.write_text(f"path: {d.as_posix()}\ntrain: [VisDrone/images/train, idd_yolo/images/train]\n"
                       f"val: [VisDrone/images/val, idd_yolo/images/val]\nnames: {dict(enumerate(NAMES))}\n")
        YOLO("weights/yolo11s_visdrone.pt").train(data=str(cfg), imgsz=1024, epochs=a.epochs, batch=4, workers=2,
                                                  project="runs", name="visdrone_idd_yolo11s", exist_ok=True,
                                                  cos_lr=True, close_mosaic=3, patience=0, plots=True)
