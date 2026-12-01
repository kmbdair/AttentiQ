from pathlib import Path
import cv2
import csv

DATA_ROOT = Path("data/raw/ffpp")
OUTPUT_FILE = Path("results/metrics/video_metadata.csv")


def analyze_videos(root: Path):
    videos = sorted(root.rglob("*.mp4"))

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    results = []

    for video_path in videos:
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print(f"FAILED: {video_path}")
            results.append({
                "filename": video_path.name,
                "frames": 0,
                "fps": 0,
                "duration_seconds": 0,
                "width": 0,
                "height": 0,
                "status": "FAILED"
            })
            continue

        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        duration = frames / fps if fps > 0 else 0

        results.append({
            "filename": video_path.name,
            "frames": frames,
            "fps": fps,
            "duration_seconds": duration,
            "width": width,
            "height": height,
            "status": "OK"
        })

        cap.release()

        print(f"Analyzed: {video_path.name}")

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 50)
    print(f"Videos analyzed: {len(results)}")
    print(f"Metadata saved to: {OUTPUT_FILE}")
    print("=" * 50)


if __name__ == "__main__":
    analyze_videos(DATA_ROOT)