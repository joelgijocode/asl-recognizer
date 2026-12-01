"""Record your own training data from the webcam.

Usage:
    python src/collect_data.py --letter A --samples 200 --signer yourname

Hold the sign, press SPACE to start/pause recording, Q to quit.
Each run is saved as its own "session". Record every letter in at least
3 separate sessions (different lighting, angle, distance) so the train/test
split can hold out whole sessions -- that's what keeps your accuracy honest.
"""

import argparse
import csv
import uuid
from pathlib import Path

import cv2

from hand_tracker import HandTracker
from landmarks import FEATURE_NAMES, LETTERS, normalize_landmarks

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "landmarks.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--letter", required=True, type=str.upper, choices=LETTERS)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--signer", default="me")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    session_id = uuid.uuid4().hex[:8]
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_file = not DATA_PATH.exists()

    tracker = HandTracker()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Check camera permissions or try --camera 1.")
    recording, count = False, 0

    with open(DATA_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["session", "signer", "label", *FEATURE_NAMES])

        while count < args.samples:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # selfie view
            points, handedness = tracker.detect(frame)

            if points is not None:
                tracker.draw(frame, points)
                if recording:
                    feats = normalize_landmarks(points, handedness)
                    writer.writerow([session_id, args.signer, args.letter, *feats.round(5)])
                    count += 1

            status = "REC" if recording else "paused (SPACE)"
            cv2.putText(frame, f"{args.letter}  {count}/{args.samples}  {status}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255) if recording else (255, 255, 255), 2)
            cv2.imshow("Collect", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                recording = not recording
            elif key == ord("q"):
                break

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    print(f"Saved {count} samples of '{args.letter}' (session {session_id}) to {DATA_PATH}")


if __name__ == "__main__":
    main()
