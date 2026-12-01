
from pathlib import Path
import csv
import random
from collections import defaultdict, Counter

# Configuration
ORIGINAL_DIR = Path(
    "data/raw/ffpp/original_sequences/youtube/c23/videos"
)
FAKE_DIR = Path(
    "data/raw/ffpp/manipulated_sequences/Deepfakes/c23/videos"
)
OUTPUT_FILE = Path("data/splits/split_manifest.csv")

SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10


def find_source_groups(fake_videos):
    """Group connected source identities using manipulated filenames."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for video in fake_videos:
        parts = video.stem.split("_")

        if len(parts) != 2:
            raise ValueError(
                f"Unexpected manipulated filename: {video.name}"
            )

        union(parts[0], parts[1])

    groups = defaultdict(list)

    for source_id in parent:
        groups[find(source_id)].append(source_id)

    source_to_group = {}

    for source_ids in groups.values():
        group_id = "group_" + "_".join(sorted(source_ids))

        for source_id in source_ids:
            source_to_group[source_id] = group_id

    return source_to_group, groups


def main():
    original_videos = sorted(ORIGINAL_DIR.glob("*.mp4"))
    fake_videos = sorted(FAKE_DIR.glob("*.mp4"))

    if not original_videos or not fake_videos:
        raise RuntimeError("Original or fake videos are missing.")

    original_ids = {video.stem for video in original_videos}

    if len(original_ids) != len(original_videos):
        raise ValueError("Duplicate original source IDs found.")

    source_to_group, groups = find_source_groups(fake_videos)
    fake_source_ids = set(source_to_group)

    # Verify source coverage
    if original_ids != fake_source_ids:
        raise ValueError(
            "Source coverage mismatch. "
            f"Missing from fake pairs: {sorted(original_ids - fake_source_ids)[:10]}; "
            f"Missing originals: {sorted(fake_source_ids - original_ids)[:10]}"
        )

    samples = []

    # Add original videos
    for video in original_videos:
        source_id = video.stem

        samples.append({
            "filename": video.name,
            "filepath": video.as_posix(),
            "label": "real",
            "group_id": source_to_group[source_id]
        })

    # Add manipulated videos
    for video in fake_videos:
        source_ids = video.stem.split("_")

        if len(source_ids) != 2:
            raise ValueError(f"Invalid fake filename: {video.name}")

        group_ids = {
            source_to_group[source_id]
            for source_id in source_ids
        }

        if len(group_ids) != 1:
            raise ValueError(
                f"Manipulated video crosses source groups: {video.name}"
            )

        samples.append({
            "filename": video.name,
            "filepath": video.as_posix(),
            "label": "fake",
            "group_id": group_ids.pop()
        })

    # Split complete source groups
    unique_groups = sorted(set(source_to_group.values()))
    rng = random.Random(SEED)
    rng.shuffle(unique_groups)

    total_groups = len(unique_groups)

    n_train = round(total_groups * TRAIN_RATIO)
    n_val = round(total_groups * VAL_RATIO)
    n_test = total_groups - n_train - n_val

    if min(n_train, n_val, n_test) < 1:
        raise ValueError("Not enough source groups for all splits.")

    train_groups = set(unique_groups[:n_train])
    val_groups = set(unique_groups[n_train:n_train + n_val])
    test_groups = set(unique_groups[n_train + n_val:])

    group_to_split = {}

    for group in train_groups:
        group_to_split[group] = "train"

    for group in val_groups:
        group_to_split[group] = "validation"

    for group in test_groups:
        group_to_split[group] = "test"

    for sample in samples:
        sample["split"] = group_to_split[sample["group_id"]]

    # Verify group separation
    group_splits = defaultdict(set)

    for sample in samples:
        group_splits[sample["group_id"]].add(sample["split"])

    leaked_groups = {
        group: splits
        for group, splits in group_splits.items()
        if len(splits) != 1
    }

    if leaked_groups:
        raise RuntimeError(f"Source leakage detected: {leaked_groups}")

    # Verify every group is assigned exactly once
    if set(group_to_split) != set(unique_groups):
        raise RuntimeError("Some source groups were not assigned.")

    # Save manifest
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "filename", "filepath", "label", "group_id", "split"
    ]

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            sorted(samples, key=lambda sample: sample["filename"])
        )

    # Report results
    print("=" * 55)
    print("ATTENTIQ - GROUP-AWARE DATASET SPLITTING")
    print("=" * 55)

    print(f"Random seed: {SEED}")
    print(f"Total videos: {len(samples)}")
    print(f"Original videos: {len(original_videos)}")
    print(f"Fake videos: {len(fake_videos)}")
    print(f"Source groups: {total_groups}")

    print("\nSPLIT RESULTS")

    for split in ["train", "validation", "test"]:
        subset = [s for s in samples if s["split"] == split]

        real_count = sum(s["label"] == "real" for s in subset)
        fake_count = sum(s["label"] == "fake" for s in subset)
        group_count = len({s["group_id"] for s in subset})

        print(f"\n{split.upper()}")
        print(f"  Groups: {group_count}")
        print(f"  Real: {real_count}")
        print(f"  Fake: {fake_count}")
        print(f"  Total: {len(subset)}")

    print("\nVALIDATION")
    print("Source coverage: PASSED")
    print("Group leakage check: PASSED")
    print("All groups assigned: PASSED")

    print(f"\nManifest saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
