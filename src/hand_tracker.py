"""Hand detection with the MediaPipe Tasks API (works on Python 3.13).

Wraps MediaPipe's HandLandmarker so the other scripts only need:
    tracker = HandTracker()
    points, handedness = tracker.detect(frame_bgr)   # points: (21, 3) array or None
    tracker.draw(frame_bgr, points)

The hand landmark model (~8 MB) is downloaded automatically the first time.
"""

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

# Pairs of landmark indices to draw as the hand "skeleton" (MediaPipe's official list).
HAND_CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]


def ensure_model():
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading hand landmark model (one time, ~8 MB)...")
        tmp = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(MODEL_PATH)  # only keep the file if the download finished
    return MODEL_PATH


class HandTracker:
    def __init__(self, min_confidence=0.6, mode="video"):
        """mode="video" for webcam streams, mode="image" for unrelated still photos."""
        self.mode = mode
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def _timestamp_ms(self):
        # VIDEO mode requires strictly increasing timestamps.
        ts = int(time.monotonic() * 1000)
        self._last_ts = max(ts, self._last_ts + 1)
        return self._last_ts

    def detect(self, frame_bgr):
        """Returns (points, handedness). points is a (21, 3) array, or None if no hand."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.mode == "video":
            result = self.landmarker.detect_for_video(image, self._timestamp_ms())
        else:
            result = self.landmarker.detect(image)
        if not result.hand_landmarks:
            return None, None
        points = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[0]])
        handedness = result.handedness[0][0].category_name  # "Left" or "Right"
        return points, handedness

    @staticmethod
    def draw(frame_bgr, points):
        h, w = frame_bgr.shape[:2]
        px = [(int(x * w), int(y * h)) for x, y, _ in points]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame_bgr, px[a], px[b], (255, 255, 255), 2)
        for p in px:
            cv2.circle(frame_bgr, p, 4, (0, 128, 255), -1)

    def close(self):
        self.landmarker.close()
