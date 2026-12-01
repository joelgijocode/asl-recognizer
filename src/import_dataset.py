"""Extract hand landmarks from a public image dataset into data/public_landmarks.csv.

Built for the Kaggle "ASL Alphabet" dataset (one folder per letter, files like A1.jpg, A2.jpg ...):
    https://www.kaggle.com/datasets/grassknoted/asl-alphabet

Usage:
    python src/import_dataset.py --images ~/Downloads/archive --per-letter 400

--images can point at the unzipped download; the script finds the folder that
contains the A, B, C ... subfolders. Folders for J, Z, "del", "space" and
"nothing" are skipped.

Kaggle's images are consecutive video frames, so neighbouring files are near-
duplicates. Images are grouped into pseudo-"sessions" of consecutive frame
numbers, so train.py can hold out whole chunks instead of leaking neighbours.
"""

import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np

from hand_tracker import HandTracker
from landmarks import FEATURE_NAMES, LETTERS, normalize_landmarks

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "public_landmarks.csv"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def find_letter_root(path):
    """Return the folder that directly contains the per-letter subfolders."""
    path = Path(path).expanduser()
    candidates = [path, *[p for p in path.rglob("*") if p.is_dir()]]
    for c in candidates:
        if (c / "A").is_dir() and (c / "B").is_dir():
            return c
    raise SystemExit(f"Couldn't find letter folders (A/, B/, ...) under {path}")


def frame_number(p):
    m = re.search(r"(\d+)", p.stem)
    return int(m.group(1)) if m else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="dataset folder")
    parser.add_argument("--per-letter", type=int, default=400, help="images to sample per letter")
    parser.add_argument("--chunk", type=int, default=100, help="consecutive frames per pseudo-session")
    parser.add_argument("--name", default="kaggle", help="value for the 'signer' column")
    args = parser.parse_args()

    root = find_letter_root(args.images)
    print(f"Using images in {root}")
    tracker = HandTracker(mode="image", min_confidence=0.3)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    total_seen = total_kept = 0

    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["session", "signer", "label", *FEATURE_NAMES])
        for letter in LETTERS:
            folder = root / letter
            if not folder.is_dir():
                print(f"  {letter}: folder missing, skipped")
                continue
            files = sorted((p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS),
                           key=frame_number)
            # Sample evenly across the whole sequence for variety.
            idx = np.linspace(0, len(files) - 1, min(args.per_letter, len(files))).astype(int)
            kept = 0
            for p in (files[i] for i in idx):
                img = cv2.imread(str(p))
                if img is None:
                    continue
                points, handedness = tracker.detect(img)
                if points is None:
                    continue
                session = f"{args.name}_{letter}_{frame_number(p) // args.chunk}"
                feats = normalize_landmarks(points, handedness)
                writer.writerow([session, args.name, letter, *feats.round(5)])
                kept += 1
            total_seen += len(idx)
            total_kept += kept
            print(f"  {letter}: hand found in {kept}/{len(idx)} images")

    tracker.close()
    rate = total_kept / max(total_seen, 1)
    print(f"\nSaved {total_kept} samples to {OUT_PATH} (hand detected in {rate:.0%} of images)")


if __name__ == "__main__":
    main()
