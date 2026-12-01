import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from landmarks import NUM_FEATURES, normalize_landmarks  # noqa: E402


def random_hand(seed=0):
    return np.random.default_rng(seed).random((21, 3))


def test_output_shape():
    assert normalize_landmarks(random_hand()).shape == (NUM_FEATURES,)


def test_wrist_is_origin_and_scaled():
    out = normalize_landmarks(random_hand()).reshape(21, 3)
    assert np.allclose(out[0], 0)
    assert np.isclose(np.linalg.norm(out, axis=1).max(), 1.0)


def test_invariant_to_position_and_size():
    hand = random_hand()
    moved = hand * 2.5 + np.array([0.3, -0.1, 0.05])
    assert np.allclose(normalize_landmarks(hand), normalize_landmarks(moved))


def test_left_hand_is_mirrored():
    hand = random_hand()
    right = normalize_landmarks(hand, "Right").reshape(21, 3)
    left = normalize_landmarks(hand, "Left").reshape(21, 3)
    assert np.allclose(left[:, 0], -right[:, 0])
    assert np.allclose(left[:, 1:], right[:, 1:])


# ---- features.py ----
from features import augment, build_features, mirror, rotate, shape_features, to_points  # noqa: E402


def normalized_batch(n=5):
    return to_points([normalize_landmarks(random_hand(i)) for i in range(n)])


def test_feature_sizes():
    pts = normalized_batch()
    assert build_features(pts, {}).shape == (5, 63)
    assert build_features(pts, {"drop_z": True}).shape == (5, 42)
    assert build_features(pts, {"shape": True}).shape == (5, 63 + shape_features(pts).shape[1])


def test_rotation_keeps_hand_shape():
    pts = normalized_batch()
    rot = rotate(pts, np.random.default_rng(0))
    d = lambda p: np.linalg.norm(p[:, 4] - p[:, 8], axis=1)  # thumb-index distance
    assert np.allclose(d(pts), d(rot))


def test_mirror_and_augment_counts():
    pts, y = normalized_batch(), np.array(list("ABCDE"))
    assert np.allclose(mirror(mirror(pts)), pts)
    aug_pts, aug_y = augment(pts, y, {"mirror": True, "rotate": True}, np.random.default_rng(0))
    assert len(aug_pts) == 15 and list(aug_y[:5]) == list("ABCDE")
