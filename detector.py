"""Off-the-shelf YOLO (ultralytics `predict` only - its built-in trackers are never used) + our own tiling.

Small-object strategy: a 1280x720 frame fed at imgsz=640 shrinks a 30px bike to 15px, below what COCO-trained
detectors see reliably. Tiling the frame 2x2 (with overlap) feeds each tile at ~native resolution, i.e. ~2x
magnification, while a full-frame pass keeps large/border-straddling objects. Results merged with class-agnostic NMS.
"""
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

TWO_WHEELER_NAMES = {"bicycle", "motorcycle", "motor"}   # COCO and VisDrone spellings


class Detector:
    def __init__(self, weights="yolo11s.pt", classes=None, conf=0.05, mode="tiled",
                 grid=(2, 2), overlap=0.15, imgsz=640, nms_iou=0.5, device=None):
        assert mode in ("full640", "full1280", "tiled")
        self.models = []   # "a.pt,b.pt" = ensemble: e.g. drone-view + street-view weights, merged with NMS
        for w in weights.split(","):
            m = YOLO(w)
            # pick the two-wheeler classes by name, so any YOLO weights work without class ids
            cls = classes or [i for i, n in m.names.items() if n in TWO_WHEELER_NAMES]
            assert cls, f"{w} has no bicycle/motorcycle class"
            self.models.append((m, list(cls)))
        self.conf, self.mode = conf, mode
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
        outs = [[] for _ in images]
        for model, cls in self.models:
            res = model.predict(images, imgsz=imgsz, conf=self.conf, classes=cls, device=self.device,
                                half=self.half, verbose=False)
            for o, r in zip(outs, res):
                o.append(torch.cat([r.boxes.xyxy, r.boxes.conf[:, None], r.boxes.cls[:, None]], 1).float())
        return [torch.cat(o) for o in outs]

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """BGR frame -> (N, 6) array [x1, y1, x2, y2, score, cls]. With an ensemble, cls is each model's own id."""
        if self.mode != "tiled":
            det = self._predict([frame], 640 if self.mode == "full640" else 1280)[0]
            if len(self.models) > 1 and len(det):
                det = det[nms(det[:, :4], det[:, 4], self.nms_iou)]
            return det.cpu().numpy()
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
