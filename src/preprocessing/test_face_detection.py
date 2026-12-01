
from pathlib import Path
import re

import cv2
import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "src"
    / "models"
    / "face_detection"
    / "face_detection_yunet_2023mar.onnx"
)

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "splits" / "split_manifest.csv"
)

ORIGINAL_DIR = (
    PROJECT_ROOT
    / "data" / "raw" / "ffpp"
    / "original_sequences" / "youtube" / "c23" / "videos"
)

FAKE_DIR = (
    PROJECT_ROOT
    / "data" / "raw" / "ffpp"
    / "manipulated_sequences" / "Deepfakes" / "c23" / "videos"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "face_crops" / "sample"
)

SEED = 42
VIDEOS_PER_CLASS = 5
FRAMES_PER_VIDEO = 10
IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 0.70
FACE_MARGIN = 0.15


# --------------------------------------------------
# FACE CROP FUNCTION
# --------------------------------------------------

def crop_face(frame, face):
    x, y, width, height = face[:4].astype(int)

    center_x = x + width // 2
    center_y = y + height // 2

    side = int(max(width, height) * (1 + 2 * FACE_MARGIN))

    left = max(0, center_x - side // 2)
    top = max(0, center_y - side // 2)
    right = min(frame.shape[1], left + side)
    bottom = min(frame.shape[0], top + side)

    # Keep the crop square when possible.
    crop = frame[top:bottom, left:right]

    if crop.size == 0:
        return None

    return cv2.resize(
        crop,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nATTENTIQ - FACE DETECTION TEST")
    print("=" * 45)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"YuNet model not found: {MODEL_PATH}")

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Split manifest not found: {MANIFEST_PATH}")

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = {"filename", "label", "split"}
    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(
            f"Missing manifest columns: {missing}. "
            f"Found: {list(manifest.columns)}"
        )

    # Use training videos only for this detector test.
    train_data = manifest[
        manifest["split"].astype(str).str.lower() == "train"
    ].copy()

    rng = np.random.default_rng(SEED)

    real_videos = train_data[
        train_data["label"].astype(str).str.lower().isin(
            ["real", "original"]
        )
    ]

    fake_videos = train_data[
        train_data["label"].astype(str).str.lower().isin(
            ["fake", "manipulated"]
        )
    ]

    if len(real_videos) < VIDEOS_PER_CLASS:
        raise ValueError("Not enough real training videos.")

    if len(fake_videos) < VIDEOS_PER_CLASS:
        raise ValueError("Not enough fake training videos.")

    selected = pd.concat([
        real_videos.sample(
            n=VIDEOS_PER_CLASS,
            random_state=SEED
        ),
        fake_videos.sample(
            n=VIDEOS_PER_CLASS,
            random_state=SEED
        )
    ])

    selected = selected.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    detector = cv2.FaceDetectorYN_create(
        str(MODEL_PATH),
        "",
        (320, 320),
        CONFIDENCE_THRESHOLD,
        0.3,
        5000
    )

    results = []

    for _, video in selected.iterrows():

        filename = str(video["filename"])
        label = str(video["label"]).lower()

        if label in ["real", "original"]:
            video_path = ORIGINAL_DIR / filename
        else:
            video_path = FAKE_DIR / filename

        print(f"\nProcessing: {filename} ({label})")

        if not video_path.exists():
            print("  ERROR: Video file not found.")
            continue

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print("  ERROR: Could not open video.")
            continue

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if frame_count <= 0:
            print("  ERROR: Invalid frame count.")
            cap.release()
            continue

        frame_indices = np.linspace(
            0,
            frame_count - 1,
            num=min(FRAMES_PER_VIDEO, frame_count),
            dtype=int
        )

        video_id = Path(filename).stem
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", video_id)

        for frame_number in frame_indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
            success, frame = cap.read()

            row = {
                "filename": filename,
                "label": label,
                "split": "train",
                "frame_index": int(frame_number),
                "detected": False,
                "confidence": None,
                "crop_path": None
            }

            if not success:
                results.append(row)
                continue

            height, width = frame.shape[:2]
            detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            if faces is None or len(faces) == 0:
                results.append(row)
                continue

            # Select the largest detected face.
            face = max(
                faces,
                key=lambda item: item[2] * item[3]
            )

            confidence = float(face[-1])

            if confidence < CONFIDENCE_THRESHOLD:
                results.append(row)
                continue

            face_crop = crop_face(frame, face)

            if face_crop is None:
                results.append(row)
                continue

            image_name = (
                f"{safe_id}_frame_{int(frame_number):05d}.jpg"
            )

            image_path = OUTPUT_DIR / image_name

            saved = cv2.imwrite(str(image_path), face_crop)

            if saved:
                row["detected"] = True
                row["confidence"] = confidence
                row["crop_path"] = str(image_path.relative_to(PROJECT_ROOT))

            results.append(row)

        cap.release()

    # Save detection results.
    results_df = pd.DataFrame(results)

    results_path = OUTPUT_DIR / "detection_results.csv"
    results_df.to_csv(results_path, index=False)

    # Summary.
    total_frames = len(results_df)
    detected_frames = (
        int(results_df["detected"].sum())
        if total_frames else 0
    )

    detection_rate = (
        detected_frames / total_frames * 100
        if total_frames else 0
    )

    print("\n" + "=" * 45)
    print("FACE DETECTION SUMMARY")
    print("=" * 45)
    print(f"Videos selected: {len(selected)}")
    print(f"Frames attempted: {total_frames}")
    print(f"Faces detected: {detected_frames}")
    print(f"Detection rate: {detection_rate:.2f}%")
    print(f"Crops saved: {detected_frames}")
    print(f"Results: {results_path}")

    print("\nDetection by class:")

    if total_frames:
        print(
            results_df.groupby("label")["detected"]
            .agg(["sum", "count"])
        )


if __name__ == "__main__":
    main()
