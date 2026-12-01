
from pathlib import Path
import re

import cv2
import numpy as np
import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT / "src" / "models"
    / "face_detection" / "face_detection_yunet_2023mar.onnx"
)

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "splits" / "split_manifest.csv"
)

ORIGINAL_DIR = (
    PROJECT_ROOT / "data" / "raw" / "ffpp"
    / "original_sequences" / "youtube" / "c23" / "videos"
)

FAKE_DIR = (
    PROJECT_ROOT / "data" / "raw" / "ffpp"
    / "manipulated_sequences" / "Deepfakes" / "c23" / "videos"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "face_crops" / "all"
)

FRAMES_PER_VIDEO = 10
IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 0.70
FACE_MARGIN = 0.15


# --------------------------------------------------
# FACE CROPPING
# --------------------------------------------------

def crop_face(frame, face):

    x, y, width, height = face[:4].astype(int)

    center_x = x + width // 2
    center_y = y + height // 2

    side = int(max(width, height) * (1 + 2 * FACE_MARGIN))

    frame_height, frame_width = frame.shape[:2]

    # Keep the crop square and shift it inside the frame.
    side = min(side, frame_width, frame_height)

    left = max(0, min(center_x - side // 2, frame_width - side))
    top = max(0, min(center_y - side // 2, frame_height - side))

    crop = frame[top:top + side, left:left + side]

    if crop.size == 0:
        return None

    return cv2.resize(
        crop,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )


# --------------------------------------------------
# MAIN EXTRACTION
# --------------------------------------------------

def main():

    print("\nATTENTIQ - FULL FACE EXTRACTION")
    print("=" * 50)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = {"filename", "label", "split"}
    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(f"Missing manifest columns: {missing}")

    if manifest["filename"].duplicated().any():
        raise ValueError("Duplicate filenames found in split manifest.")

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

    videos_processed = 0
    videos_failed = 0
    frames_attempted = 0
    faces_detected = 0

    for _, video in manifest.iterrows():

        filename = str(video["filename"])
        label = str(video["label"]).lower()
        split = str(video["split"]).lower()

        if label in ["real", "original"]:
            video_path = ORIGINAL_DIR / filename
        elif label in ["fake", "manipulated"]:
            video_path = FAKE_DIR / filename
        else:
            print(f"Unknown label: {filename} ({label})")
            videos_failed += 1
            continue

        split_dir = OUTPUT_DIR / split
        split_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{videos_processed + videos_failed + 1}/{len(manifest)}] {filename}")

        if not video_path.exists():
            print("  ERROR: Video file not found.")
            videos_failed += 1
            continue

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print("  ERROR: Could not open video.")
            videos_failed += 1
            continue

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if frame_count <= 0:
            print("  ERROR: Invalid frame count.")
            cap.release()
            videos_failed += 1
            continue

        frame_indices = np.linspace(
            0,
            frame_count - 1,
            num=min(FRAMES_PER_VIDEO, frame_count),
            dtype=int
        )

        video_id = Path(filename).stem
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", video_id)

        video_detected = 0

        for frame_number in frame_indices:

            frames_attempted += 1

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
            success, frame = cap.read()

            row = {
                "filename": filename,
                "label": label,
                "split": split,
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

            image_path = split_dir / image_name

            if cv2.imwrite(str(image_path), face_crop):

                row["detected"] = True
                row["confidence"] = confidence
                row["crop_path"] = str(
                    image_path.relative_to(PROJECT_ROOT)
                )

                faces_detected += 1
                video_detected += 1

            results.append(row)

        cap.release()
        videos_processed += 1

        print(
            f"  Detected {video_detected}/{len(frame_indices)} faces"
        )

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    results_path = OUTPUT_DIR / "face_extraction_metadata.csv"
    results_df.to_csv(results_path, index=False)

    total_frames = len(results_df)

    detection_rate = (
        faces_detected / total_frames * 100
        if total_frames else 0
    )

    print("\n" + "=" * 50)
    print("EXTRACTION SUMMARY")
    print("=" * 50)

    print(f"Videos in manifest: {len(manifest)}")
    print(f"Videos processed: {videos_processed}")
    print(f"Videos failed: {videos_failed}")
    print(f"Frames attempted: {total_frames}")
    print(f"Faces detected: {faces_detected}")
    print(f"Detection rate: {detection_rate:.2f}%")
    print(f"Metadata saved: {results_path}")

    if total_frames:
        print("\nDetection by split and class:")
        print(
            results_df.groupby(["split", "label"])["detected"]
            .agg(["sum", "count"])
        )


if __name__ == "__main__":
    main()
