"""Fine-tune YOLO11s (COCO) on VisDrone2019-DET train - top-down, small-object imagery like our target domain.

COCO-pretrained YOLO recalls only ~22% of moving two-wheelers on VisDrone-MOT val (evaluate.py), mostly because
COCO has few top-down, <40 px motorbikes. VisDrone-DET is a separate split from the MOT val sequences we evaluate on.
ultralytics downloads and converts the dataset on first use (~2 GB).
Classes after fine-tuning: 2 = bicycle, 9 = motor.

  python scripts/train_detector.py            # ~2 h on an RTX 3050 Laptop (4 GB)
  python scripts/train_detector.py --idd      # then: continue on VisDrone + IDD street views (run scripts/prepare_idd.py first)
  python scripts/train_detector.py --street-labels data/street_labels/corrected_yolo.zip --skip saigon --epochs 5
                                              # then: VisDrone + hand-corrected street frames (scripts/make_street_prelabels.py)
"""
import argparse
import zipfile
from pathlib import Path

from ultralytics import YOLO

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
STREET_TO_VISDRONE = {"0": "2", "1": "9"}   # CVAT export: 0 bicycle, 1 motorbike


def street_dataset(labels_zip, images_zip, skip, repeat, d):
    """Unpack the CVAT "YOLO 1.1" export into datasets/street (VisDrone class ids) and write a train list in which
    each street frame appears `repeat` times, so ~100 frames are not drowned by 6,471 VisDrone images."""
    img_dir, lbl_dir = d / "street/images/train", d / "street/labels/train"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    zl, zi, kept = zipfile.ZipFile(labels_zip), zipfile.ZipFile(images_zip), []
    for n in zl.namelist():
        stem = Path(n).stem
        if not (n.startswith("obj_train_data/") and n.endswith(".txt")) or any(stem.startswith(s) for s in skip):
            continue
        rows = [l.split() for l in zl.read(n).decode().splitlines() if l.strip()]
        (lbl_dir / f"{stem}.txt").write_text("".join(f"{STREET_TO_VISDRONE[r[0]]} {' '.join(r[1:])}\n" for r in rows))
        (img_dir / f"{stem}.jpg").write_bytes(zi.read(f"{stem}.jpg"))
        kept.append((img_dir / f"{stem}.jpg").as_posix())
    visdrone = sorted(p.as_posix() for p in (d / "VisDrone/images/train").glob("*.jpg"))
    (d / "street_train.txt").write_text("\n".join(visdrone + kept * repeat) + "\n")
    print(f"street frames: {len(kept)} (x{repeat}), VisDrone: {len(visdrone)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--idd", action="store_true", help="fine-tune the VisDrone model further on VisDrone + IDD")
    ap.add_argument("--street-labels", help="CVAT YOLO 1.1 export of hand-corrected street frames")
    ap.add_argument("--street-images", default="data/street_labels/images.zip")
    ap.add_argument("--skip", nargs="*", default=[], help="drop street frames whose name starts with these (unfinished)")
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--weights", default="weights/yolo11s_visdrone.pt", help="start point for --idd / --street-labels")
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    if a.street_labels:
        d = Path(__file__).resolve().parents[1] / "datasets"
        street_dataset(a.street_labels, a.street_images, a.skip, a.repeat, d)
        cfg = d / "visdrone_street.yaml"
        cfg.write_text(f"path: {d.as_posix()}\ntrain: street_train.txt\nval: VisDrone/images/val\n"
                       f"names: {dict(enumerate(NAMES))}\n")
        YOLO(a.weights).train(data=str(cfg), imgsz=1280, epochs=a.epochs, batch=2, workers=2, optimizer="AdamW",
                              lr0=0.0002, warmup_epochs=0.5, cos_lr=True, close_mosaic=2, patience=0, plots=True,
                              project="runs", name="visdrone_street_yolo11s", exist_ok=True)
    elif not a.idd:
        YOLO("yolo11s.pt").train(data="VisDrone.yaml", imgsz=1024, epochs=20, batch=4, workers=2,
                                 project="runs", name="visdrone_yolo11s", exist_ok=True, cos_lr=True,
                                 close_mosaic=5, patience=0, plots=True)
    else:
        # VisDrone stays in the mix so the model keeps its drone-view (top-down, tiny object) skill
        d = (Path(__file__).resolve().parents[1] / "datasets")
        cfg = d / "visdrone_idd.yaml"
        cfg.write_text(f"path: {d.as_posix()}\ntrain: [VisDrone/images/train, idd_yolo/images/train]\n"
                       f"val: [VisDrone/images/val, idd_yolo/images/val]\nnames: {dict(enumerate(NAMES))}\n")
        YOLO(a.weights).train(data=str(cfg), imgsz=1024, epochs=a.epochs, batch=4, workers=2,
                                                  project="runs", name="visdrone_idd_yolo11s", exist_ok=True,
                                                  cos_lr=True, close_mosaic=3, patience=0, plots=True)
