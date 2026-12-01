"""Live webcam demo.

Usage:
    python src/app.py

Predictions are smoothed over the last N frames (majority vote) and only
shown above a confidence threshold, so the label doesn't flicker.
"""

from collections import Counter, deque
from pathlib import Path

import cv2
import joblib

from features import build_features, to_points
from hand_tracker import HandTracker
from landmarks import normalize_landmarks

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.joblib"
WINDOW = 10        # frames to vote over
MIN_CONF = 0.6     # hide predictions below this average confidence


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("No trained model yet. Run: python src/train.py")
    bundle = joblib.load(MODEL_PATH)
    model, cfg = bundle["model"], bundle["config"]  # cfg = feature settings used in training
    print(f"Loaded {bundle['model_name']} ({bundle['config_name']})")
    tracker = HandTracker()
    history = deque(maxlen=WINDOW)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Check camera permissions.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        points, handedness = tracker.detect(frame)
        text = "show a hand"

        if points is not None:
            tracker.draw(frame, points)
            feats = normalize_landmarks(points, handedness)
            probs = model.predict_proba(build_features(to_points(feats), cfg))[0]
            history.append((model.classes_[probs.argmax()], probs.max()))

            label, votes = Counter(l for l, _ in history).most_common(1)[0]
            conf = sum(c for l, c in history if l == label) / votes
            text = f"{label}  ({conf:.0%})" if conf >= MIN_CONF else "..."
        else:
            history.clear()

        cv2.putText(frame, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.imshow("ASL Recognizer (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
