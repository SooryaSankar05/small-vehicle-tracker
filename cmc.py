"""Camera-motion compensation: global similarity transform between consecutive frames.

VisDrone's drone drifts 3-7 px per 10 FPS step (spikes > 60 px) - as large as the bikes' own motion -
so without this every parked bike looks like it moves and predictions drift off target.
ORB keypoints on background only (detections masked out), RANSAC similarity fit.
"""
import cv2
import numpy as np


class CameraMotion:
    def __init__(self, scale=0.5, n_features=500):   # 0.25 scale loses the estimate; 1500 feats: same M, +50% time
        self.scale = scale
        self.orb = cv2.ORB_create(n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.prev = None

    def __call__(self, frame, dets=None) -> np.ndarray:
        """Returns 3x3 matrix mapping previous-frame pixel coords -> current-frame pixel coords."""
        g = cv2.cvtColor(cv2.resize(frame, None, fx=self.scale, fy=self.scale), cv2.COLOR_BGR2GRAY)
        mask = np.full(g.shape, 255, np.uint8)
        if dets is not None:
            for x1, y1, x2, y2 in (dets[:, :4] * self.scale).astype(int):
                mask[max(y1, 0):y2, max(x1, 0):x2] = 0
        kp, des = self.orb.detectAndCompute(g, mask)
        prev, self.prev = self.prev, (kp, des)
        eye = np.eye(3)
        if prev is None or des is None or prev[1] is None or len(kp) < 10:
            return eye
        m = self.bf.match(prev[1], des)
        if len(m) < 10:
            return eye
        pa = np.float32([prev[0][x.queryIdx].pt for x in m]) / self.scale
        pb = np.float32([kp[x.trainIdx].pt for x in m]) / self.scale
        A, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=3.0)
        if A is None or inl.sum() < 10:
            return eye
        return np.vstack([A, [0, 0, 1]])
