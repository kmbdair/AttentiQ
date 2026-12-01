
from pathlib import Path
from collections import defaultdict

import cv2
import imagehash
import pandas as pd
from PIL import Image


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / "data" / "splits" / "split_manifest.csv"

ORIGINAL_DIR = (
    ROOT / "data" / "raw" / "ffpp"
    / "original_sequences" / "youtube" / "c23" / "videos"
)

FAKE_DIR = (
    ROOT / "data" / "raw" / "ffpp"
    / "manipulated_sequences" / "Deepfakes" / "c23" / "videos"
)

OUTPUT_DIR = ROOT / "results" / "metrics"

FRAMES_PER_VIDEO = 5
HASH_THRESHOLD = 8


# --------------------------------------------------
# EXTRACT PERCEPTUAL HASHES
# --------------------------------------------------

def extract_hashes(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return []

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_count <= 0:
        cap.release()
        return []

    indices = sorted(set(
        int(x) for x in
        __import__("numpy").linspace(
            0, frame_count - 1,
            min(FRAMES_PER_VIDEO, frame_count)
        )
    ))

    hashes = []

    for index in indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        success, frame = cap.read()

        if not success:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        hashes.append({
            "frame_index": index,
            "hash": imagehash.phash(image)
        })

    cap.release()

    return hashes


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nATTENTIQ - NEAR-DUPLICATE ANALYSIS")
    print("=" * 50)

    manifest = pd.read_csv(MANIFEST)

    video_hashes = {}

    for _, row in manifest.iterrows():

        filename = str(row["filename"])
        label = str(row["label"]).lower()

        if label in ["real", "original"]:
            path = ORIGINAL_DIR / filename
        else:
            path = FAKE_DIR / filename

        print(f"Analyzing: {filename}")

        if not path.exists():
            print("  WARNING: File missing")
            continue

        hashes = extract_hashes(path)

        video_hashes[filename] = {
            "label": label,
            "split": row["split"],
            "hashes": hashes
        }

    print("\nComparing video pairs...")

    filenames = list(video_hashes.keys())
    suspicious_pairs = []

    for i in range(len(filenames)):

        name_a = filenames[i]
        data_a = video_hashes[name_a]

        for j in range(i + 1, len(filenames)):

            name_b = filenames[j]
            data_b = video_hashes[name_b]

            # Compare only videos with the same class.
            if data_a["label"] != data_b["label"]:
                continue

            # Avoid treating expected original/fake relationships
            # as accidental duplicates.
            if data_a["split"] != data_b["split"]:
                continue

            minimum_distance = 64

            for frame_a in data_a["hashes"]:
                for frame_b in data_b["hashes"]:

                    distance = (
                        frame_a["hash"] - frame_b["hash"]
                    )

                    minimum_distance = min(
                        minimum_distance,
                        distance
                    )

            if minimum_distance <= HASH_THRESHOLD:

                suspicious_pairs.append({
                    "video_a": name_a,
                    "video_b": name_b,
                    "label": data_a["label"],
                    "split": data_a["split"],
                    "minimum_hash_distance": minimum_distance
                })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "near_duplicate_candidates.csv"

    results = pd.DataFrame(suspicious_pairs)

    results.to_csv(output_file, index=False)

    print("\n" + "=" * 50)
    print("NEAR-DUPLICATE ANALYSIS SUMMARY")
    print("=" * 50)

    print(f"Videos analyzed: {len(video_hashes)}")
    print(f"Candidate pairs: {len(results)}")
    print(f"Hash distance threshold: {HASH_THRESHOLD}")
    print(f"Results saved: {output_file}")

    print("\nIMPORTANT:")
    print("Candidates require manual visual verification.")
    print("A perceptual-hash match is not proof of duplication.")


if __name__ == "__main__":
    main()
