"""Run the exported model on images, folders or a dashcam video.

    python -m potholes.predict road.jpg photos/ --out report.csv --overlay out/
    python -m potholes.predict drive.mp4 --fps 5 --out drive.csv

Needs only onnxruntime, numpy and Pillow (plus OpenCV for video).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


class Detector:
    def __init__(self, model_dir: Path = MODEL_DIR, band: tuple[float, float] | None = None):
        import onnxruntime as ort

        self.card = json.loads((model_dir / "pothole.json").read_text())
        self.threshold: float = self.card["threshold"]
        road = self.card["road_band"]
        self.band = band or (road["top"], road["bottom"])
        if not 0 <= self.band[0] < self.band[1] <= 1:
            raise ValueError("road band must satisfy 0 <= top < bottom <= 1")
        _, _, self.height, self.width = self.card["input"]["shape"]
        self.session = ort.InferenceSession(str(model_dir / "pothole.onnx"), providers=["CPUExecutionProvider"])

    def __call__(self, image: Image.Image) -> tuple[float, np.ndarray]:
        """Return (pothole probability, patch logits over the road band)."""
        box = (0, self.band[0] * image.height, image.width, self.band[1] * image.height)
        strip = image.convert("RGB").resize((self.width, self.height), Image.Resampling.BILINEAR, box=box)
        x = np.asarray(strip, np.float32).transpose(2, 0, 1)[None] / 255
        probability, patches = self.session.run(None, {"image": x})
        return float(probability[0]), patches[0]

    def overlay(self, image: Image.Image, probability: float, patches: np.ndarray) -> Image.Image:
        """Tint patches by their share of the decision; fainter below the threshold.

        exp(logit) is each patch's weight in the log-mean-exp pool.
        """
        top, bottom = (round(b * image.height) for b in self.band)
        strength = np.sqrt(np.exp(patches - patches.max())) * min(1.0, probability / self.threshold)
        mask = Image.fromarray(np.uint8(255 * 0.65 * strength)).resize((image.width, bottom - top), Image.Resampling.BICUBIC)
        result = image.convert("RGB")
        result.paste(Image.new("RGB", mask.size, (255, 60, 0)), (0, top), mask)
        return result


def video_frames(path: Path, fps: float) -> Iterator[tuple[float, Image.Image]]:
    try:
        import cv2
    except ImportError:
        raise SystemExit("Video input needs OpenCV: pip install opencv-python-headless") from None
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"Cannot open video {path}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(source_fps / fps))
    index = 0
    while capture.grab():
        if index % step == 0:
            ok, frame = capture.retrieve()
            if ok:
                yield index / source_fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        index += 1
    capture.release()


def collect(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in inputs:
        if path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_TYPES)
        elif path.is_file() and path.suffix.lower() in IMAGE_TYPES | VIDEO_TYPES:
            files.append(path)
        else:
            raise SystemExit(f"Not an image, video or folder: {path}")
    return files


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, help="CSV file (default: print to stdout)")
    p.add_argument("--overlay", type=Path, help="folder for images with the evidence map drawn on")
    p.add_argument("--threshold", type=float, help="override the validated decision threshold")
    p.add_argument("--fps", type=float, default=5, help="frames per second to sample from video")
    p.add_argument("--band", nargs=2, type=float, metavar=("TOP", "BOTTOM"), help="road band as fractions of frame height")
    args = p.parse_args()

    detector = Detector(band=tuple(args.band) if args.band else None)
    threshold = detector.threshold if args.threshold is None else args.threshold
    if args.overlay:
        args.overlay.mkdir(parents=True, exist_ok=True)
    files = collect(args.inputs)
    stream = open(args.out, "w", newline="") if args.out else sys.stdout
    try:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["source", "time_s", "probability", "pothole"])
        for path in files:
            is_video = path.suffix.lower() in VIDEO_TYPES
            for number, (time_s, image) in enumerate(video_frames(path, args.fps) if is_video else [(None, Image.open(path))]):
                probability, patches = detector(image)
                writer.writerow([path, "" if time_s is None else f"{time_s:.2f}", f"{probability:.4f}", int(probability >= threshold)])
                if args.overlay:
                    name = f"{path.stem}_{number:05d}.jpg" if is_video else f"{path.stem}.jpg"
                    detector.overlay(image, probability, patches).save(args.overlay / name, quality=90)
    finally:
        if args.out:
            stream.close()


if __name__ == "__main__":
    main()
