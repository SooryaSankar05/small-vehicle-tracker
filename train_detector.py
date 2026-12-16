"""Fine-tune YOLO11s (COCO) on VisDrone2019-DET train - top-down, small-object imagery like our target domain.

COCO-pretrained YOLO recalls only ~27% of moving two-wheelers on VisDrone-MOT val (evaluate.py), mostly because
COCO has few top-down, <40 px motorbikes. VisDrone-DET is a separate split from the MOT val sequences we evaluate on.
ultralytics downloads and converts the dataset on first use (~2 GB).
Classes after fine-tuning: 2 = bicycle, 9 = motor.

  python train_detector.py            # ~2 h on an RTX 3050 Laptop (4 GB)
"""
from ultralytics import YOLO

if __name__ == "__main__":
    YOLO("yolo11s.pt").train(data="VisDrone.yaml", imgsz=1024, epochs=20, batch=4, workers=2,
                             project="runs", name="visdrone_yolo11s", exist_ok=True, cos_lr=True,
                             close_mosaic=5, patience=0, plots=True)
