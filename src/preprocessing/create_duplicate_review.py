
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

CANDIDATES_FILE = (
    ROOT / "results" / "metrics"
    / "near_duplicate_candidates.csv"
)

ORIGINAL_DIR = (
    ROOT / "data" / "raw" / "ffpp"
    / "original_sequences" / "youtube" / "c23" / "videos"
)

FAKE_DIR = (
    ROOT / "data" / "raw" / "ffpp"
    / "manipulated_sequences" / "Deepfakes" / "c23" / "videos"
)

OUTPUT_DIR = (
    ROOT / "results" / "figures"
    / "near_duplicate_review"
)

FRAME_COUNT = 5
FRAME_WIDTH = 320
FRAME_HEIGHT = 180


def get_video_path(filename, label):

    if label in ["real", "original"]:
        return ORIGINAL_DIR / filename

    return FAKE_DIR / filename


def extract_frames(path):

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        return []

    indices = np.linspace(
        0, total - 1,
        min(FRAME_COUNT, total),
        dtype=int
    )

    frames = []

    for index in indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        success, frame = cap.read()

        if not success:
            continue

        frame = cv2.resize(
            frame,
            (FRAME_WIDTH, FRAME_HEIGHT)
        )

        frames.append((int(index), frame))

    cap.release()

    return frames


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    candidates = pd.read_csv(CANDIDATES_FILE)

    print("\nATTENTIQ - VISUAL DUPLICATE REVIEW")
    print("=" * 50)

    for i, row in candidates.iterrows():

        name_a = row["video_a"]
        name_b = row["video_b"]
        label = str(row["label"]).lower()

        path_a = get_video_path(name_a, label)
        path_b = get_video_path(name_b, label)

        print(f"\nCandidate {i + 1}: {name_a} vs {name_b}")

        if not path_a.exists() or not path_b.exists():
            print("WARNING: One or both videos are missing.")
            continue

        frames_a = extract_frames(path_a)
        frames_b = extract_frames(path_b)

        if not frames_a or not frames_b:
            print("WARNING: Could not extract comparison frames.")
            continue

        rows = []

        header = np.full(
            (45, FRAME_WIDTH * 2, 3),
            255,
            dtype=np.uint8
        )

        cv2.putText(
            header, name_a, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (0, 0, 0), 2
        )

        cv2.putText(
            header, name_b, (FRAME_WIDTH + 10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (0, 0, 0), 2
        )

        rows.append(header)

        for j in range(max(len(frames_a), len(frames_b))):

            if j < len(frames_a):
                index_a, frame_a = frames_a[j]
            else:
                index_a = -1
                frame_a = np.zeros(
                    (FRAME_HEIGHT, FRAME_WIDTH, 3),
                    dtype=np.uint8
                )

            if j < len(frames_b):
                index_b, frame_b = frames_b[j]
            else:
                index_b = -1
                frame_b = np.zeros(
                    (FRAME_HEIGHT, FRAME_WIDTH, 3),
                    dtype=np.uint8
                )

            cv2.putText(
                frame_a, f"Frame {index_a}",
                (8, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

            cv2.putText(
                frame_b, f"Frame {index_b}",
                (8, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

            rows.append(np.hstack((frame_a, frame_b)))

        sheet = np.vstack(rows)

        output_path = (
            OUTPUT_DIR / f"candidate_{i + 1:02d}.jpg"
        )

        cv2.imwrite(str(output_path), sheet)

        print(f"Saved: {output_path}")

    print("\nVISUAL COMPARISONS GENERATED")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
