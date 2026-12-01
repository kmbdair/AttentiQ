from pathlib import Path
import csv
from collections import Counter

DATA_ROOT = Path("data/raw/ffpp")
OUTPUT_FILE = Path("results/metrics/dataset_statistics.csv")


def main():
    real_videos = list(
        (DATA_ROOT / "original_sequences" / "youtube").rglob("*.mp4")
    )

    fake_videos = list(
        (DATA_ROOT / "manipulated_sequences" / "Deepfakes").rglob("*.mp4")
    )

    rows = [
        {"class": "Real", "video_count": len(real_videos)},
        {"class": "Fake", "video_count": len(fake_videos)}
    ]

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["class", "video_count"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("DATASET STATISTICS")
    print("------------------")

    for row in rows:
        print(f"{row['class']}: {row['video_count']} videos")

    print(f"Total: {sum(row['video_count'] for row in rows)} videos")
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()