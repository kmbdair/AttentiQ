
from pathlib import Path
import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

METADATA = (
    ROOT / "data" / "processed" / "face_crops"
    / "all" / "face_extraction_metadata.csv"
)

df = pd.read_csv(METADATA)

print("\nATTENTIQ - FACE CROP DATASET AUDIT")
print("=" * 45)

# 1. Detection failures
failed = df[df["detected"] == False]

print(f"\nFailed detections: {len(failed)}")

if len(failed):
    print("\nFailed frames:")
    print(failed[["filename", "label", "split", "frame_index"]].to_string(index=False))

    failed.to_csv(
        ROOT / "data" / "processed" / "face_crops"
        / "all" / "failed_detections.csv",
        index=False
    )

# 2. Verify crop files and image dimensions
detected = df[df["detected"] == True]

missing_files = []
invalid_dimensions = []

for _, row in detected.iterrows():

    image_path = ROOT / row["crop_path"]

    if not image_path.exists():
        missing_files.append(str(image_path))
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        invalid_dimensions.append(str(image_path))
        continue

    if image.shape[:2] != (224, 224):
        invalid_dimensions.append(
            f"{image_path} - {image.shape[:2]}"
        )

print("\nFILE VERIFICATION")
print(f"Recorded crops: {len(detected)}")
print(f"Missing files: {len(missing_files)}")
print(f"Invalid images/dimensions: {len(invalid_dimensions)}")

# 3. Split and class counts
print("\nDETECTION COUNTS")
print(
    df.groupby(["split", "label"])["detected"]
    .agg(["sum", "count"])
)

print("\nAUDIT COMPLETE")
