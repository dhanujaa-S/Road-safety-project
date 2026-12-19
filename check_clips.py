"""Sample ~30 frames per clip with YOLOv8n and report detection counts & metadata."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BASE_DIR, VIDEO_DIR
from src.detector import VehicleDetector

CLIP_FILES = {
    "North": VIDEO_DIR / "north.mp4",
    "South": VIDEO_DIR / "south.mp4",
    "East": VIDEO_DIR / "east.mp4",
    "West": VIDEO_DIR / "west.mp4",
}

TARGET_CLASSES = ("person", "motorcycle", "car", "bus", "truck")


def main() -> None:
    detector = VehicleDetector()
    sample_dir = BASE_DIR / "outputs" / "sample_frames"
    sample_dir.mkdir(parents=True, exist_ok=True)

    for road, path in CLIP_FILES.items():
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print(f"{road} ({path.name}): FAILED TO OPEN")
            continue

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0.0

        indices = np.linspace(0, max(0, total_frames - 1), num=min(30, max(1, total_frames)), dtype=int)
        counts: Counter[str] = Counter()
        saved_sample = False

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            if not saved_sample:
                cv2.imwrite(str(sample_dir / f"{road.lower()}.jpg"), frame)
                saved_sample = True
            vehicles, persons = detector.detect_batch_with_persons({road: frame})
            for det in persons.get(road, []):
                counts[det.class_name] += 1
            for det in vehicles.get(road, []):
                counts[det.class_name] += 1

        cap.release()
        summary = ", ".join(f"{cls}={counts[cls]}" for cls in TARGET_CLASSES)
        print(
            f"{road} ({path.name}): {width}x{height}, {fps:.1f} fps, "
            f"{duration:.1f}s ({total_frames} frames) | {summary}"
        )


if __name__ == "__main__":
    main()
