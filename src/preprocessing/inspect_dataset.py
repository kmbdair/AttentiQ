from pathlib import Path

DATA_ROOT = Path("data/raw/ffpp")


def inspect_dataset(root: Path):
    print("=" * 60)
    print("ATTENTIQ - DATASET INSPECTION")
    print("=" * 60)

    if not root.exists():
        print("Dataset directory does not exist.")
        return

    videos = list(root.rglob("*.mp4"))

    print(f"\nRoot directory: {root.resolve()}")
    print(f"Number of video files: {len(videos)}")

    print("\nVideo files found:")

    for video in sorted(videos):
        print(f" - {video.relative_to(root)}")

    print("\nInspection completed.")


if __name__ == "__main__":
    inspect_dataset(DATA_ROOT)