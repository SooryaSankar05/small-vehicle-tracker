"""Off-the-shelf YOLO (ultralytics `predict` only - its built-in trackers are never used) + our own tiling.

Small-object strategy: a 1280x720 frame fed at imgsz=640 shrinks a 30px bike to 15px, below what COCO-trained
detectors see reliably. Tiling the frame 2x2 (with overlap) feeds each tile at ~native resolution, i.e. ~2x
magnification, while a full-frame pass keeps large/border-straddling objects. Results merged with class-agnostic NMS.
"""
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

COCO_TWO_WHEELERS = (1, 3)  # bicycle, motorcycle


class Detector:
    def __init__(self, weights="yolo11s.pt", classes=COCO_TWO_WHEELERS, conf=0.05, mode="tiled",
                 grid=(2, 2), overlap=0.15, imgsz=640, nms_iou=0.5, device=None):
        assert mode in ("full640", "full1280", "tiled")
        self.model = YOLO(weights)
        self.classes, self.conf, self.mode = list(classes), conf, mode
        self.grid, self.overlap, self.imgsz, self.nms_iou = grid, overlap, imgsz, nms_iou
        self.device = device or (0 if torch.cuda.is_available() else "cpu")
        self.half = self.device != "cpu"

    def _tiles(self, h, w):
        rows, cols = self.grid
        th, tw = int(np.ceil(h / rows * (1 + self.overlap))), int(np.ceil(w / cols * (1 + self.overlap)))
        ys = np.linspace(0, h - th, rows).astype(int)
        xs = np.linspace(0, w - tw, cols).astype(int)
        return [(x, y, tw, th) for y in ys for x in xs]

    def _predict(self, images, imgsz):
        res = self.model.predict(images, imgsz=imgsz, conf=self.conf, classes=self.classes, device=self.device,
                                 half=self.half, verbose=False)
        return [torch.cat([r.boxes.xyxy, r.boxes.conf[:, None], r.boxes.cls[:, None]], 1).float() for r in res]

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """BGR frame -> (N, 6) array [x1, y1, x2, y2, score, cls]."""
        if self.mode != "tiled":
            return self._predict([frame], 640 if self.mode == "full640" else 1280)[0].cpu().numpy()
        h, w = frame.shape[:2]
        tiles = self._tiles(h, w)
        crops = [frame] + [frame[y:y + th, x:x + tw] for x, y, tw, th in tiles]
        outs = self._predict(crops, self.imgsz)
        for o, (x, y, _, _) in zip(outs[1:], tiles):
            o[:, [0, 2]] += x
            o[:, [1, 3]] += y
        det = torch.cat(outs)
        if len(det):
            det = det[nms(det[:, :4], det[:, 4], self.nms_iou)]
        return det.cpu().numpy()
