"""Multi-object tracker for small, fast two-wheelers at 10 FPS. numpy + scipy only.

Association is IoU between the detection and the Kalman-predicted box *after camera-motion compensation*.
I designed for a Mahalanobis position gate first (raw boxes often do not overlap at 10 FPS), but measured on
VisDrone and on hand-labelled Bangkok, IoU on CMC-warped predictions wins: 98 vs 165 ID switches on VisDrone, and
fewer parked vehicles turn "moving" (3 vs 4 on VisDrone; 1 on Bangkok either way). The wide Mahalanobis gate let
parked tracks grab passing bikes' detections. "mahalanobis"
is kept for the ablation; it still wins on targets moving > 1 box-size per frame (tests/test_tracker.py).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import linear_sum_assignment

CHI2_2DOF_99 = 9.21


@dataclass
class Params:
    high_conf: float = 0.30      # births and stage-1 matching
    low_conf: float = 0.08       # stage-2: rescue confirmed tracks with weak detections
    n_init: int = 3              # hits to confirm
    max_coast: int = 15          # frames a confirmed track survives without detections (1.5 s)
    weak_tentative: bool = False # weak detections keep a new (tentative) track alive, without counting as hits
    tentative_misses: int = 1    # a tentative track dies after this many consecutive misses
    gate: float = CHI2_2DOF_99   # Mahalanobis gate on the centre
    size_weight: float = 2.0     # cost weight of |log size ratio|
    max_size_ratio: float = 2.0  # hard gate on size change
    # noise, as fractions of box size, with pixel floors (small boxes still jitter by ~2 px)
    meas_std: float = 0.10
    meas_floor: float = 2.0
    pos_q: float = 0.05
    vel_q: float = 0.10
    init_vel_std: float = 1.0    # unknown initial velocity: up to ~1 box size per frame
    # "moving": net camera-compensated displacement over the last `move_window` frames
    move_window: int = 20
    move_frac: float = 0.75
    move_min_px: float = 12.0
    min_age_moving: int = 5
    sustain_frac: float = 0.35   # each half of the window must move >= this x threshold, same direction (0 = off)
    recover_dist: float = 1.0    # stage-3 recovery radius, in box sizes (0 = off)
    rejoin_frames: int = 30      # a confirmed track lost inside the frame waits this long (3 s) for a new track to
    rejoin_dist: float = 2.0     # appear within this many box sizes of where it was (or was heading): same ID again
    occl_frac: float = 0.3       # a lost track whose prediction is >= this much behind an occluder (a detected car)
                                 # is shown at its predicted position while it coasts
    all_tracks: bool = False    # True: output every confirmed two-wheeler, parked ones included (run.py --all-bikes)
    max_gap: int = 3             # detection gaps up to this long are filled by interpolation; output is delayed by
                                 # this many frames (0.3 s) so the detection that closes the gap has been seen


class KalmanTrack:
    """State [cx, cy, w, h, vx, vy]; constant velocity for the centre, random walk for the size."""
    F = np.eye(6)
    F[0, 4] = F[1, 5] = 1.0
    H = np.eye(4, 6)

    def __init__(self, box, score, cls, tid, p: Params, frame):
        cx, cy, w, h = box
        self.p, self.id = p, tid
        self.x = np.array([cx, cy, w, h, 0.0, 0.0])
        s = max(w, h)
        self.P = np.diag([self._r(s), self._r(s), self._r(s), self._r(s),
                          (p.init_vel_std * s) ** 2, (p.init_vel_std * s) ** 2])
        self.hits, self.misses, self.age = 1, 0, 1
        self.confirmed = False
        self.moving = False
        self.score = score
        self.cls_votes = {int(cls): score}
        self.history = [(frame, cx, cy)]     # centre in reference (camera-compensated) coordinates
        self.log = {}                        # frame -> (xyxy, score, cls, detected) for delayed output
        self.since = None                    # first frame at which the track was confirmed and moving
        self.ref_pos = None

    def _r(self, s):
        return max(self.p.meas_std * s, self.p.meas_floor) ** 2

    @property
    def size(self):
        return max(self.x[2], self.x[3], 1.0)

    def R(self):
        return np.eye(4) * self._r(self.size)

    def Q(self):
        s = self.size
        pos = (self.p.pos_q * s) ** 2
        return block_diag(np.eye(4) * pos, np.eye(2) * (self.p.vel_q * s) ** 2)

    def warp(self, M):
        """Apply camera motion M (3x3 similarity, prev -> current frame) to state and covariance."""
        A, t = M[:2, :2], M[:2, 2]
        scale = np.sqrt(abs(np.linalg.det(A)))
        T = block_diag(A, np.eye(2) * scale, A)
        self.x = T @ self.x
        self.x[:2] += t
        self.P = T @ self.P @ T.T

    def predict(self):
        self.x = self.F @ self.x
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)
        self.P = self.F @ self.P @ self.F.T + self.Q()
        self.age += 1

    def gating_distance(self, centres):
        """Squared Mahalanobis distance of detection centres (N,2) to the predicted centre."""
        S = self.P[:2, :2] + self.R()[:2, :2]
        d = centres - self.x[:2]
        return np.einsum("ni,ij,nj->n", d, np.linalg.inv(S), d)

    def update(self, box, score, cls):
        S = self.H @ self.P @ self.H.T + self.R()
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(box) - self.H @ self.x)
        self.P = (np.eye(6) - K @ self.H) @ self.P
        self.hits += 1
        self.misses = 0
        self.score = score
        self.cls_votes[int(cls)] = self.cls_votes.get(int(cls), 0) + score

    @property
    def cls(self):
        return max(self.cls_votes, key=self.cls_votes.get)

    def xyxy(self):
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def to_cxcywh(xyxy):
    xyxy = np.asarray(xyxy, float).reshape(-1, 4)
    return np.c_[(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2,
                 xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]]


class Tracker:
    def __init__(self, params: Params = None, frame_size=(1280, 720), association="iou"):
        assert association in ("mahalanobis", "iou")   # "mahalanobis" kept for the ablation
        self.p = params or Params()
        self.W, self.H = frame_size
        self.association = association
        self.tracks: list[KalmanTrack] = []
        self.next_id = 1
        self.frame = 0
        self.to_ref = np.eye(3)    # current-frame coords -> first-frame coords (for the "moving" test)
        self.dead = []             # (track, frame it died): kept `max_gap` frames so its last boxes are still output
        self.dormant = []          # confirmed tracks lost inside the frame, waiting `rejoin_frames` to be re-joined

    # ---------- association ----------
    def _cost(self, tracks, boxes):
        """(T, D) cost matrix; np.inf where gated out."""
        if not tracks or not len(boxes):
            return np.zeros((len(tracks), len(boxes)))
        if self.association == "iou":
            iou = box_iou(np.array([t.xyxy() for t in tracks]), cxcywh_to_xyxy(boxes))
            return np.where(iou >= 0.1, 1 - iou, np.inf)
        cost = np.empty((len(tracks), len(boxes)))
        dsize = np.maximum(boxes[:, 2], boxes[:, 3])
        for i, t in enumerate(tracks):
            d2 = t.gating_distance(boxes[:, :2])
            ratio = np.abs(np.log(dsize / t.size))
            # + ln|S| makes this the Gaussian negative log-likelihood: without it an uncertain (coasting) track
            # sees every nearby detection as "close" and steals neighbours' detections in dense clusters
            logdet = np.linalg.slogdet(t.P[:2, :2] + t.R()[:2, :2])[1]
            cost[i] = d2 + logdet + self.p.size_weight * ratio
            cost[i][(d2 > self.p.gate) | (ratio > np.log(self.p.max_size_ratio))] = np.inf
        return cost

    @staticmethod
    def _match(cost):
        if cost.size == 0:
            return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
        big = 1e6
        r, c = linear_sum_assignment(np.where(np.isfinite(cost), cost, big))
        pairs = [(i, j) for i, j in zip(r, c) if np.isfinite(cost[i, j])]
        mr, mc = {i for i, _ in pairs}, {j for _, j in pairs}
        return pairs, [i for i in range(cost.shape[0]) if i not in mr], [j for j in range(cost.shape[1]) if j not in mc]

    def _rejoin(self, t):
        """A newly confirmed track near a recently lost one, of similar size, is that bike again: give it the old ID."""
        if self.p.rejoin_frames <= 0:
            return
        coasting = [c for c in self.tracks if c is not t and c.confirmed and c.misses > 0]
        best, best_d = None, np.inf
        for d in self.dormant + coasting:
            if abs(np.log(t.size / d.size)) > np.log(1.5):
                continue
            anchor = getattr(d, "anchor", d.x[:2])
            dist = min(np.linalg.norm(t.x[:2] - d.x[:2]), np.linalg.norm(t.x[:2] - anchor)) / max(t.size, d.size)
            if dist < self.p.rejoin_dist and dist < best_d:
                best, best_d = d, dist
        if best is None:
            return
        t.id, t.moving = best.id, best.moving
        if best in self.dormant:
            self.dormant.remove(best)
        else:                              # still coasting: retire it now; it keeps only its boxes from before t was born
            born = t.history[0][0]
            best.log = {f: v for f, v in best.log.items() if f < born}
            self.tracks.remove(best)
            self.dead.append((best, self.frame))

    # ---------- main step ----------
    def step(self, dets: np.ndarray, camera_motion: np.ndarray = None, occluders: np.ndarray = None):
        """dets: (N, 6) [x1, y1, x2, y2, score, cls]. occluders: optional (K, 4) xyxy boxes of vehicles that can hide a
        bike (run.py --street); a bike lost behind one keeps being shown at its prediction until it reappears.
        Returns (frame, [(id, xyxy, score, cls), ...]) for frame `current - max_gap` (< 1 means nothing yet)."""
        self.frame += 1
        M = np.eye(3) if camera_motion is None else camera_motion
        self.to_ref = self.to_ref @ np.linalg.inv(M)
        for t in self.tracks:
            t.warp(M)
            t.predict()
        for t in self.dormant:
            t.warp(M)
            t.predict()
            t.anchor = M[:2, :2] @ t.anchor + M[:2, 2]     # where it was last, in today's camera coordinates
        self.dormant = [t for t in self.dormant if self.frame - t.died <= self.p.rejoin_frames]

        dets = dets.reshape(-1, 6)
        boxes, scores, classes = to_cxcywh(dets[:, :4]), dets[:, 4], dets[:, 5]
        hi, lo = scores >= self.p.high_conf, (scores >= self.p.low_conf) & (scores < self.p.high_conf)
        hi_idx, lo_idx = np.flatnonzero(hi), np.flatnonzero(lo)

        # stage 1: high-confidence detections vs every track
        pairs, un_t, un_d = self._match(self._cost(self.tracks, boxes[hi_idx]))
        matched = [(self.tracks[i], hi_idx[j]) for i, j in pairs]
        leftover = [self.tracks[i] for i in un_t]
        new_det = hi_idx[un_d]

        # stage 2: low-confidence detections may only extend confirmed tracks (never create or confirm noise)
        conf_left = [t for t in leftover if t.confirmed]
        pairs2, un_t2, _ = self._match(self._cost(conf_left, boxes[lo_idx]))
        matched += [(conf_left[i], lo_idx[j]) for i, j in pairs2]
        weak = set()
        if self.p.weak_tentative:   # a weak detection keeps a tentative track alive (flicker), without counting a hit
            tent = [t for t in leftover if not t.confirmed]
            used = {j for _, j in matched}
            free = np.array([j for j in lo_idx if j not in used], dtype=int)
            pairs2b, _, _ = self._match(self._cost(tent, boxes[free]))
            matched += [(tent[i], free[j]) for i, j in pairs2b]
            weak = {id(tent[i]) for i, _ in pairs2b}

        # stage 3 (recovery): a confirmed track whose prediction lost all overlap (a camera-motion glitch on a panning
        # camera, a sudden brake) may take a leftover high-confidence detection that is near and of similar size,
        # instead of that detection starting a new ID
        lost = [conf_left[i] for i in un_t2]
        if self.p.recover_dist > 0 and lost and len(new_det):
            ps = np.array([t.size for t in lost])
            ds = np.maximum(boxes[new_det, 2], boxes[new_det, 3])
            dist = np.linalg.norm(np.array([t.x[:2] for t in lost])[:, None] - boxes[new_det, :2][None], axis=2)
            dist /= np.maximum(ps[:, None], ds[None])
            ok = (dist < self.p.recover_dist) & (np.abs(np.log(ps[:, None] / ds[None])) < np.log(1.5))
            pairs3, _, un_d3 = self._match(np.where(ok, dist, np.inf))
            matched += [(lost[i], new_det[j]) for i, j in pairs3]
            new_det = new_det[un_d3]
        matched_ids = {id(t) for t, _ in matched}

        for t, j in matched:
            t.update(boxes[j], scores[j], classes[j])
            if id(t) in weak:
                t.hits -= 1
            if not t.confirmed and t.hits >= self.p.n_init:
                t.confirmed = True
                self._rejoin(t)
        for t in self.tracks:
            if id(t) not in matched_ids:
                t.misses += 1

        # births
        for j in new_det:
            self.tracks.append(KalmanTrack(boxes[j], scores[j], classes[j], self.next_id, self.p, self.frame))
            self.next_id += 1

        # deaths: tentative tracks die fast, confirmed ones coast; anything predicted out of frame dies
        def in_frame(t):
            cx, cy = t.x[:2]
            return -t.x[2] < cx < self.W + t.x[2] and -t.x[3] < cy < self.H + t.x[3]

        def alive(t):
            if not in_frame(t):
                return False
            return t.misses <= (self.p.max_coast if t.confirmed else self.p.tentative_misses)
        for t in self.tracks:
            if not alive(t) and t.confirmed and self.p.rejoin_frames > 0 and in_frame(t):
                t.died, t.anchor = self.frame, t.x[:2].copy()
                self.dormant.append(t)
        self.dead += [(t, self.frame) for t in self.tracks if not alive(t)]
        self.dead = [(t, d) for t, d in self.dead if self.frame - d <= self.p.max_gap]
        self.tracks = [t for t in self.tracks if alive(t)]

        # moving test in camera-compensated (first-frame) coordinates
        out = []
        for t in self.tracks:
            ref = self.to_ref @ np.array([t.x[0], t.x[1], 1.0])
            t.history.append((self.frame, ref[0], ref[1]))
            t.history = t.history[-(self.p.move_window + 1):]
            if not t.moving and t.age >= self.p.min_age_moving:
                pts = np.array([h[1:] for h in t.history])
                thr = max(self.p.move_frac * t.size, self.p.move_min_px)
                # real riding shows up in both halves of the window, in the same direction; a box hopping onto a
                # neighbouring parked bike, or a one-frame camera-motion glitch, shows up in only one half
                d1, d2 = pts[len(pts) // 2] - pts[0], pts[-1] - pts[len(pts) // 2]
                sustained = min(np.linalg.norm(d1), np.linalg.norm(d2)) >= self.p.sustain_frac * thr and d1 @ d2 >= 0
                t.moving = np.linalg.norm(pts[-1] - pts[0]) > thr and (self.p.sustain_frac == 0 or sustained)
            if t.since is None and t.confirmed and (t.moving or self.p.all_tracks):
                t.since = self.frame
            hidden = (occluders is not None and len(occluders) > 0 and t.confirmed and t.misses > 0
                      and inside_frac(t.xyxy(), occluders) >= self.p.occl_frac)
            t.log[self.frame] = (t.xyxy(), t.score, t.cls, t.misses == 0, hidden)
            t.log.pop(self.frame - 2 * self.p.max_gap - 2, None)
        f = self.frame - self.p.max_gap
        return f, self._emit(f) if f >= 1 else []

    def _emit(self, f):
        """Boxes for frame f of every track that is (by now) confirmed and moving. A frame without a detection is
        output only if real detections on both sides close the gap within max_gap: interpolated, never extrapolated -
        or if the bike is hidden behind an occluder, at its predicted position."""
        out = []
        for t in self.tracks + [t for t, _ in self.dead]:
            if t.since is None or f < t.since or f not in t.log:
                continue
            box, score, cls, detected, hidden = t.log[f]
            if not detected:
                seen = lambda g: g in t.log and t.log[g][3]
                a = next((g for g in range(f - 1, f - self.p.max_gap - 1, -1) if seen(g)), None)
                b = next((g for g in range(f + 1, f + self.p.max_gap + 1) if seen(g)), None)
                if a is not None and b is not None and b - a - 1 <= self.p.max_gap:
                    box = t.log[a][0] + (f - a) / (b - a) * (t.log[b][0] - t.log[a][0])
                elif not hidden:
                    continue
                score = 0.0                      # no detection this frame: interpolated or hidden (drawn dashed)
            out.append((t.id, box, score, cls))
        return out

    def flush(self):
        """At the end of the video: [(frame, outputs)] for the last `max_gap` frames."""
        return [(f, self._emit(f)) for f in range(max(self.frame - self.p.max_gap + 1, 1), self.frame + 1)]


def cxcywh_to_xyxy(b):
    return np.c_[b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2]


def inside_frac(box, others):
    """Largest fraction of xyxy `box` covered by any of the (K, 4) xyxy `others`."""
    wh = np.clip(np.minimum(box[2:], others[:, 2:4]) - np.maximum(box[:2], others[:, :2]), 0, None)
    return float(wh.prod(1).max() / max(np.prod(box[2:] - box[:2]), 1.0))


def box_iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)
