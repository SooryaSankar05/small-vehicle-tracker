"""YOLO detector (ultralytics `predict` only - its built-in trackers are never used).

Small-object strategy: a 1280x720 frame fed at imgsz=640 shrinks a 30px bike to 15px, below what the detector sees
reliably. run.py therefore feeds the whole frame at imgsz=1280 ("full1280", the default there). The tested alternative
is "tiled": a 640 full-frame pass plus 2x2 overlapping tiles at ~native resolution, merged with class-agnostic NMS;
on 20-40 px bikes it gave about the same recall at twice the cost (README).
"""
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

TWO_WHEELER_NAMES = {"bicycle", "motorcycle", "motor"}   # COCO and VisDrone spellings
VEHICLE_NAMES = {"car", "van", "truck", "bus"}


class Detector:
    def __init__(self, weights="yolo11s.pt", classes=None, conf=0.05, mode="tiled",
                 grid=(2, 2), overlap=0.15, imgsz=640, nms_iou=0.5, device=None,
                 vehicle_conf=0.3, max_inside=None, zoom=False, one_box=False):
        assert mode in ("full640", "full1280", "tiled")
        self.models = []   # "a.pt,b.pt" = ensemble: e.g. drone-view + street-view weights, merged with NMS
        for w in weights.split(","):
            m = YOLO(w)
            # pick the two-wheeler classes by name, so any YOLO weights work without class ids
            cls = classes or [i for i, n in m.names.items() if n in TWO_WHEELER_NAMES]
            assert cls, f"{w} has no bicycle/motorcycle class"
            veh = [i for i, n in m.names.items() if n in VEHICLE_NAMES] if max_inside else []
            self.models.append((m, list(cls), veh))
        self.conf, self.mode, self.zoom, self.one_box = conf, mode, zoom, one_box
        self.grid, self.overlap, self.imgsz, self.nms_iou = grid, overlap, imgsz, nms_iou
        # max_inside: drop a "two-wheeler" lying this much inside a detected car: it is part of that car (a
        # headlight seen head-on). Off (None) by default: in dense top-down traffic it also drops real bikes
        self.vehicle_conf, self.max_inside = vehicle_conf, max_inside
        self.device = device or (0 if torch.cuda.is_available() else "cpu")
        self.half = self.device != "cpu"

    def _tiles(self, h, w):
        rows, cols = self.grid
        th, tw = int(np.ceil(h / rows * (1 + self.overlap))), int(np.ceil(w / cols * (1 + self.overlap)))
        ys = np.linspace(0, h - th, rows).astype(int)
        xs = np.linspace(0, w - tw, cols).astype(int)
        return [(x, y, tw, th) for y in ys for x in xs]

    def _predict(self, images, imgsz):
        """Per image: (N, 7) [x1, y1, x2, y2, score, cls, is_vehicle]."""
        outs = [[] for _ in images]
        for model, cls, veh in self.models:
            res = model.predict(images, imgsz=imgsz, conf=self.conf, classes=cls + veh, device=self.device,
                                quantize=16 if self.half else None, verbose=False)
            for o, r in zip(outs, res):
                is_veh = torch.isin(r.boxes.cls, torch.tensor(veh, device=r.boxes.cls.device)).float()
                o.append(torch.cat([r.boxes.xyxy, r.boxes.conf[:, None], r.boxes.cls[:, None], is_veh[:, None]], 1).float())
        return [torch.cat(o) for o in outs]

    def _zoom(self, frame):
        """Far bikes are small: rerun the first (small-object) model on two overlapping tiles of the top half of the
        frame at 2x magnification. Returns (N, 7) like _predict, in full-frame coordinates."""
        h, w = frame.shape[:2]
        th, tw = h // 2, int(w * 0.55)
        xs = (0, w - tw)
        model, cls, _ = self.models[0]
        res = model.predict([frame[:th, x:x + tw] for x in xs], imgsz=2 * max(tw, th), conf=self.conf, classes=cls,
                            device=self.device, quantize=16 if self.half else None, verbose=False)
        out = []
        for r, x in zip(res, xs):
            b = torch.cat([r.boxes.xyxy, r.boxes.conf[:, None], r.boxes.cls[:, None],
                           torch.zeros_like(r.boxes.conf[:, None])], 1).float()
            b[:, [0, 2]] += x
            out.append(b)
        return torch.cat(out)

    def _drop_inside_vehicles(self, bikes, cars):
        cars = cars[cars[:, 4] >= self.vehicle_conf]
        if self.max_inside is None or not len(bikes) or not len(cars):
            return bikes
        lt = torch.max(bikes[:, None, :2], cars[None, :, :2])
        rb = torch.min(bikes[:, None, 2:4], cars[None, :, 2:4])
        inside = (rb - lt).clamp(min=0).prod(2) / (bikes[:, 2:4] - bikes[:, :2]).prod(1).clamp(min=1)[:, None]
        return bikes[inside.max(1).values < self.max_inside]

    @staticmethod
    def _drop_nested(bikes, max_inside=0.8, min_ratio=0.2):
        """One box per bike (--one-box): a bike box lying >= max_inside inside a bigger one, and not much smaller
        (>= min_ratio of its area, e.g. half a bicycle), is dropped; NMS keeps such pairs, their IoU being low.
        Off by default: in crowds it also drops real bikes behind a nearer one (India clip MOTA 0.503 -> 0.479)."""
        if len(bikes) < 2:
            return bikes
        lt = torch.max(bikes[:, None, :2], bikes[None, :, :2])
        rb = torch.min(bikes[:, None, 2:4], bikes[None, :, 2:4])
        area = (bikes[:, 2:4] - bikes[:, :2]).prod(1).clamp(min=1)
        inside = (rb - lt).clamp(min=0).prod(2) / area[:, None]   # [i, j]: share of box i inside box j
        nested = (inside >= max_inside) & (area[None, :] > area[:, None]) & (area[:, None] >= min_ratio * area[None, :])
        return bikes[~nested.any(1)]

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """BGR frame -> (N, 6) array [x1, y1, x2, y2, score, cls]. With an ensemble, cls is each model's own id.
        With max_inside set, detected vehicles are appended with cls -1."""
        if self.mode != "tiled":
            det, merge = self._predict([frame], 640 if self.mode == "full640" else 1280)[0], len(self.models) > 1
        else:
            h, w = frame.shape[:2]
            tiles = self._tiles(h, w)
            crops = [frame] + [frame[y:y + th, x:x + tw] for x, y, tw, th in tiles]
            outs = self._predict(crops, self.imgsz)
            for o, (x, y, _, _) in zip(outs[1:], tiles):
                o[:, [0, 2]] += x
                o[:, [1, 3]] += y
            det, merge = torch.cat(outs), True
        if self.zoom:
            det, merge = torch.cat([det, self._zoom(frame)]), True
        bikes, cars = det[det[:, 6] == 0, :6], det[det[:, 6] == 1, :6]
        if merge and len(bikes):
            bikes = bikes[nms(bikes[:, :4], bikes[:, 4], self.nms_iou)]
        if self.one_box:
            bikes = self._drop_nested(bikes)
        bikes = self._drop_inside_vehicles(bikes, cars)
        if self.max_inside is not None:   # street mode: also return the vehicles, cls -1, as occluders for the tracker
            cars = cars[cars[:, 4] >= self.vehicle_conf].clone()
            cars[:, 5] = -1
            bikes = torch.cat([bikes, cars])
        return bikes.cpu().numpy()

