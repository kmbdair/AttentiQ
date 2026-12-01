from pathlib import Path
import hashlib
from collections import defaultdict

DATA_ROOT = Path("data/raw/ffpp")


def calculate_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def main():
    videos = sorted(DATA_ROOT.rglob("*.mp4"))
    hashes = defaultdict(list)

    for video in videos:
        file_hash = calculate_hash(video)
        hashes[file_hash].append(video)

    duplicates = {
        key: files
        for key, files in hashes.items()
        if len(files) > 1
    }

    print("EXACT DUPLICATE DETECTION")
    print("-------------------------")
    print(f"Videos checked: {len(videos)}")
    print(f"Duplicate groups: {len(duplicates)}")

    if duplicates:
        for files in duplicates.values():
            print("\nDuplicate files:")
            for file in files:
                print(f" - {file}")
    else:
        print("No exact duplicate videos found.")

    print("\nInspection completed.")


if __name__ == "__main__":
    main()