"""Feature building and data augmentation for the ablation experiments.

All functions work on arrays of normalized hand landmarks, shape (n, 21, 3),
as produced by landmarks.normalize_landmarks (wrist at origin, unit scale).

A "config" dict switches each idea on or off:
    mirror    add a left/right-flipped copy of every training sample
    rotate    add copies rotated by a small random in-plane angle
    drop_z    ignore the depth coordinate
    shape     append hand-shape features (fingertip distances, joint angles, ...)
mirror/rotate only affect TRAINING data; drop_z/shape change the features
for both training and prediction (app.py applies the same config).
"""

import numpy as np

TIPS = [4, 8, 12, 16, 20]                  # thumb, index, middle, ring, pinky tips
PIPS = [6, 10, 14, 18]                     # middle knuckles of the four fingers
# (a, b, c) triples: the bend angle at joint b
JOINTS = [(1, 2, 3), (2, 3, 4), (5, 6, 7), (6, 7, 8), (9, 10, 11),
          (10, 11, 12), (13, 14, 15), (14, 15, 16), (17, 18, 19), (18, 19, 20)]
MAX_ROTATION_DEG = 10                      # small: G/H/P/Q depend on orientation
EPS = 1e-8


def to_points(flat):
    return np.asarray(flat, dtype=np.float64).reshape(-1, 21, 3)


def mirror(points):
    out = points.copy()
    out[:, :, 0] *= -1
    return out


def rotate(points, rng, max_deg=MAX_ROTATION_DEG):
    """Rotate each hand in the image plane (around the wrist) by a random small angle."""
    theta = np.deg2rad(rng.uniform(-max_deg, max_deg, size=len(points)))
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    out = points.copy()
    x, y = points[:, :, 0], points[:, :, 1]
    out[:, :, 0] = c * x - s * y
    out[:, :, 1] = s * x + c * y
    return out


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + EPS)


def shape_features(points):
    """Hand-shape measurements that don't depend on where the hand is in the frame."""
    feats = []
    # distances between every pair of fingertips (10) -> finger spacing, e.g. U vs V
    for i in range(len(TIPS)):
        for j in range(i + 1, len(TIPS)):
            feats.append(np.linalg.norm(points[:, TIPS[i]] - points[:, TIPS[j]], axis=1))
    # thumb tip to each finger's middle knuckle (4) -> where the thumb is tucked (M, N, T, S, A, E)
    for p in PIPS:
        feats.append(np.linalg.norm(points[:, 4] - points[:, p], axis=1))
    # bend angle at each finger joint, as a cosine (10) -> curled vs straight fingers
    for a, b, c in JOINTS:
        v1, v2 = _unit(points[:, a] - points[:, b]), _unit(points[:, c] - points[:, b])
        feats.append((v1 * v2).sum(axis=1))
    feats = [np.column_stack(feats)]
    # palm facing direction (3) and index finger pointing direction (3) -> orientation letters
    feats.append(_unit(np.cross(points[:, 5], points[:, 17])))
    feats.append(_unit(points[:, 8] - points[:, 5]))
    return np.hstack(feats)


def build_features(points, cfg):
    """points: (n, 21, 3) -> feature matrix (n, d) according to cfg."""
    pts = points.copy()
    if cfg.get("drop_z"):
        pts[:, :, 2] = 0.0
        parts = [pts[:, :, :2].reshape(len(pts), -1)]
    else:
        parts = [pts.reshape(len(pts), -1)]
    if cfg.get("shape"):
        parts.append(shape_features(pts))
    return np.hstack(parts)


def augment(points, labels, cfg, rng):
    """Return training points/labels with augmented copies appended."""
    pts, ys = [points], [labels]
    if cfg.get("mirror"):
        pts.append(mirror(points))
        ys.append(labels)
    if cfg.get("rotate"):
        pts.append(rotate(points, rng))
        ys.append(labels)
    return np.concatenate(pts), np.concatenate(ys)
