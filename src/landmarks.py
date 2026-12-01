"""Turn raw MediaPipe hand landmarks into model-ready features.

MediaPipe gives 21 (x, y, z) points per hand. Raw coordinates depend on where
the hand is in the frame and how close it is to the camera, so we normalize:
  1. translate so the wrist (point 0) is the origin
  2. mirror left hands so both hands look like right hands
  3. scale so the farthest point from the wrist has distance 1
This makes the model care about hand *shape*, not position or size.
"""

import numpy as np

NUM_LANDMARKS = 21
NUM_FEATURES = NUM_LANDMARKS * 3
FEATURE_NAMES = [f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in "xyz"]

# J and Z require motion, so v1 covers the 24 static letters.
LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")


def normalize_landmarks(points, handedness="Right"):
    """points: array-like of shape (21, 3). Returns flat array of 63 floats."""
    pts = np.asarray(points, dtype=np.float64).reshape(NUM_LANDMARKS, 3)
    pts = pts - pts[0]                      # wrist at origin
    if handedness == "Left":
        pts[:, 0] = -pts[:, 0]              # mirror to a right hand
    scale = np.linalg.norm(pts, axis=1).max()
    if scale > 0:
        pts = pts / scale
    return pts.flatten()
