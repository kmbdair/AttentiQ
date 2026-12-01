
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = ROOT / "results" / "metrics" / "near_duplicate_candidates.csv"

df = pd.read_csv(CSV_PATH)

print("\nATTENTIQ - NEAR-DUPLICATE CANDIDATES")
print("=" * 55)

if df.empty:
    print("No candidate pairs found.")
else:
    for index, row in df.iterrows():
        print(f"\nCandidate {index + 1}")
        print(f"Video A: {row['video_a']}")
        print(f"Video B: {row['video_b']}")
        print(f"Class: {row['label']}")
        print(f"Split: {row['split']}")
        print(f"Hash distance: {row['minimum_hash_distance']}")

print("\nTotal candidate pairs:", len(df))
